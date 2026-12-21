"""Tests for rawselect.worker_supervisor: process-isolated worker execution & idle reaping."""
from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rawselect.common import Settings
from rawselect.queue import InMemoryJobBroker, Job, JobStatus
from rawselect.worker import runner as runner_mod
from rawselect.worker.runner import SequentialRawPrefetcher
from rawselect.worker_supervisor import (
    WorkerChildManager,
    run_worker_supervisor,
)

# Lightweight IPC stub child matching rawselect.worker.child protocol without DB/cv2/rawpy.
_STUB_WORKER_CHILD = """\
import argparse
import json
import os
import socket
import sys
import time

from rawselect.worker_supervisor import IPC_TOKEN_ENV, recv_frame, send_frame

parser = argparse.ArgumentParser()
parser.add_argument("--ipc-port", type=int, required=True)
parser.add_argument("--bad-token", action="store_true")
parser.add_argument("--log-file", required=True)
parser.add_argument("--fail-first-marker")
args = parser.parse_args()

if args.fail_first_marker and not os.path.exists(args.fail_first_marker):
    open(args.fail_first_marker, "w", encoding="utf-8").close()
    sys.exit(3)    # first launch dies before connecting back

token = "wrong-token" if args.bad_token else os.environ.get(IPC_TOKEN_ENV, "")
sock = socket.create_connection(("127.0.0.1", args.ipc_port), timeout=10.0)
sock.settimeout(None)
send_frame(sock, {"type": "hello", "token": token})
send_frame(sock, {"type": "ready", "pid": os.getpid()})

while True:
    msg = recv_frame(sock)
    if msg is None or msg.get("type") == "shutdown":
        break
    if msg.get("type") == "run":
        job = msg["job"]
        params = job.get("params") or {}
        if params.get("crash"):
            os._exit(137)
        if params.get("sleep"):
            open(params["started_file"], "w", encoding="utf-8").close()
            time.sleep(params["sleep"])
        with open(args.log_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "pid": os.getpid(),
                "job_id": job["job_id"],
                "idle_env": os.environ.get("RAWSELECT_WORKER_IDLE_RELEASE_S"),
            }) + "\\n")
        send_frame(sock, {
            "type": "result",
            "summary": {"job_id": job["job_id"], "status": "done", "pid": os.getpid()},
        })
sock.close()
"""


@pytest.fixture
def stub_child(tmp_path: Path) -> tuple[Path, Path]:
    script = tmp_path / "stub_worker_child.py"
    script.write_text(_STUB_WORKER_CHILD, encoding="utf-8")
    log_file = tmp_path / "runs.jsonl"
    return script, log_file


def _cmd_factory(
    script: Path,
    log_file: Path,
    *,
    bad_token: bool = False,
    fail_first_marker: Path | None = None,
):
    def make(port: int) -> list[str]:
        cmd = [sys.executable, str(script), "--ipc-port", str(port), "--log-file", str(log_file)]
        if bad_token:
            cmd.append("--bad-token")
        if fail_first_marker is not None:
            cmd += ["--fail-first-marker", str(fail_first_marker)]
        return cmd
    return make


def _read_runs(log_file: Path) -> list[dict]:
    import json

    if not log_file.exists():
        return []
    return [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line]


def _drain_events(sub) -> list:
    events = []

    async def drain():
        while (ev := await sub.get(timeout=0.05)) is not None:
            events.append(ev)
        await sub.close()

    asyncio.run(drain())
    return events


def test_worker_supervisor_import_does_not_load_heavy_libraries():
    code = (
        "import sys, rawselect.worker_supervisor; "
        "bad = [m for m in ('cv2', 'rawpy', 'mediapipe', 'PIL', 'psycopg', 'torch', "
        "'rawselect.worker') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         encoding="utf-8", timeout=60)
    assert res.returncode == 0, res.stderr


def test_idle_supervisor_never_spawns_child(tmp_path: Path, stub_child: tuple[Path, Path]):
    script, log_file = stub_child
    settings = Settings(media_root=tmp_path, worker_idle_release_s=0.1)
    mgr = WorkerChildManager(settings, child_cmd_factory=_cmd_factory(script, log_file))
    broker = InMemoryJobBroker()
    handled = run_worker_supervisor(
        settings,
        broker,
        poll_timeout_s=0.05,
        idle_timeout_s=0.15,
        child_manager=mgr,
    )
    assert handled == 0
    assert mgr.spawn_count == 0 and mgr.stop_count == 0 and not mgr.is_alive


def test_burst_reuses_warm_child_then_idle_reaps_and_respawns(
    tmp_path: Path, stub_child: tuple[Path, Path]
):
    script, log_file = stub_child
    settings = Settings(media_root=tmp_path, worker_idle_release_s=0.2)
    mgr = WorkerChildManager(settings, child_cmd_factory=_cmd_factory(script, log_file))
    broker = InMemoryJobBroker()

    # Queue two consecutive jobs -> must reuse ONE warm child
    j1, j2 = Job("scan", {"n": 1}), Job("scan", {"n": 2})
    asyncio.run(broker.enqueue(j1))
    asyncio.run(broker.enqueue(j2))

    outcome: dict = {}

    def run():
        try:
            outcome["handled"] = run_worker_supervisor(
                settings,
                broker,
                max_jobs=3,
                poll_timeout_s=0.05,
                child_manager=mgr,
            )
        except Exception as e:
            outcome["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()

    # Wait for idle shutdown after first 2 jobs complete
    deadline = time.monotonic() + 15.0
    while (mgr.stop_count < 1 or mgr.is_alive) and time.monotonic() < deadline:
        time.sleep(0.03)
    assert mgr.spawn_count == 1 and mgr.stop_count == 1 and not mgr.is_alive

    # Enqueue 3rd job -> must spawn a fresh child with a new PID
    j3 = Job("scan", {"n": 3})
    asyncio.run(broker.enqueue(j3))
    t.join(timeout=15.0)
    assert not t.is_alive()
    assert "error" not in outcome, outcome.get("error")
    assert outcome["handled"] == 3
    assert mgr.spawn_count == 2
    assert not mgr.is_alive  # cleaned up on supervisor exit

    runs = _read_runs(log_file)
    assert [r["job_id"] for r in runs] == [j1.job_id, j2.job_id, j3.job_id]
    assert runs[0]["pid"] == runs[1]["pid"]            # burst reused warm child
    assert runs[2]["pid"] != runs[0]["pid"]            # respawned after idle reap
    assert all(r["idle_env"] == "0" for r in runs)     # child idle timer disabled


def test_child_crash_mid_job_publishes_failure_and_recovers(
    tmp_path: Path, stub_child: tuple[Path, Path]
):
    script, log_file = stub_child
    settings = Settings(media_root=tmp_path, worker_idle_release_s=30.0)
    mgr = WorkerChildManager(settings, child_cmd_factory=_cmd_factory(script, log_file))
    broker = InMemoryJobBroker()
    sub = asyncio.run(broker.subscribe())

    j_ok1 = Job("scan", {"n": 1})
    j_crash = Job("scan", {"crash": True})
    j_ok2 = Job("scan", {"n": 2})
    for j in (j_ok1, j_crash, j_ok2):
        asyncio.run(broker.enqueue(j))

    handled = run_worker_supervisor(
        settings,
        broker,
        max_jobs=3,
        poll_timeout_s=0.05,
        child_manager=mgr,
    )
    assert handled == 3
    assert mgr.spawn_count == 2
    assert not mgr.is_alive

    events = []

    async def drain():
        while (ev := await sub.get(timeout=0.05)) is not None:
            events.append(ev)
        await sub.close()

    asyncio.run(drain())
    assert any(ev.job_id == j_crash.job_id and ev.status is JobStatus.FAILED for ev in events)

    runs = _read_runs(log_file)
    assert [r["job_id"] for r in runs] == [j_ok1.job_id, j_ok2.job_id]
    assert runs[0]["pid"] != runs[1]["pid"]


def test_auth_token_mismatch_is_rejected_and_reaped(
    tmp_path: Path, stub_child: tuple[Path, Path]
):
    script, log_file = stub_child
    settings = Settings(media_root=tmp_path, worker_idle_release_s=30.0)
    mgr = WorkerChildManager(
        settings,
        child_cmd_factory=_cmd_factory(script, log_file, bad_token=True),
        startup_timeout_s=5.0,
    )
    with pytest.raises(RuntimeError, match="authentication"):
        mgr.ensure_started()
    assert not mgr.is_alive and mgr.spawn_count == 0


def test_child_startup_failure_fails_job_and_supervisor_survives(
    tmp_path: Path, stub_child: tuple[Path, Path]
):
    script, log_file = stub_child
    settings = Settings(media_root=tmp_path, worker_idle_release_s=30.0)
    mgr = WorkerChildManager(
        settings,
        child_cmd_factory=_cmd_factory(
            script, log_file, fail_first_marker=tmp_path / "failed-once"
        ),
        startup_timeout_s=10.0,
    )
    broker = InMemoryJobBroker()
    sub = asyncio.run(broker.subscribe())
    j_fail, j_ok = Job("scan", {"n": 1}), Job("scan", {"n": 2})
    asyncio.run(broker.enqueue(j_fail))
    asyncio.run(broker.enqueue(j_ok))

    handled = run_worker_supervisor(
        settings, broker, max_jobs=2, poll_timeout_s=0.05, child_manager=mgr
    )
    assert handled == 2
    assert mgr.spawn_count == 1 and not mgr.is_alive

    events = _drain_events(sub)
    failed = [ev for ev in events if ev.status is JobStatus.FAILED]
    assert [ev.job_id for ev in failed] == [j_fail.job_id]
    assert "exited during startup" in (failed[0].message or "")
    assert [r["job_id"] for r in _read_runs(log_file)] == [j_ok.job_id]


def test_stop_event_mid_job_terminates_child_and_fails_job(
    tmp_path: Path, stub_child: tuple[Path, Path]
):
    script, log_file = stub_child
    settings = Settings(media_root=tmp_path, worker_idle_release_s=30.0)
    mgr = WorkerChildManager(settings, child_cmd_factory=_cmd_factory(script, log_file))
    broker = InMemoryJobBroker()
    sub = asyncio.run(broker.subscribe())
    started = tmp_path / "slow-started"
    j_slow = Job("scan", {"sleep": 60, "started_file": str(started)})
    asyncio.run(broker.enqueue(j_slow))

    stop = threading.Event()
    outcome: dict = {}

    def run():
        try:
            outcome["handled"] = run_worker_supervisor(
                settings, broker, poll_timeout_s=0.05, child_manager=mgr, stop_event=stop
            )
        except Exception as e:
            outcome["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    deadline = time.monotonic() + 15.0
    while not started.exists() and time.monotonic() < deadline:
        time.sleep(0.03)
    assert started.exists(), "slow job never reached the child"
    pid = mgr.child_pid
    assert pid is not None

    t0 = time.monotonic()
    stop.set()
    t.join(timeout=10.0)
    elapsed = time.monotonic() - t0
    assert not t.is_alive()
    assert elapsed < 2.0, f"supervisor took {elapsed:.2f}s to stop"
    assert "error" not in outcome, outcome.get("error")
    assert outcome["handled"] == 1
    assert not mgr.is_alive and mgr.stop_count == 1
    assert _read_runs(log_file) == []    # the slow job never completed

    events = _drain_events(sub)
    assert any(
        ev.job_id == j_slow.job_id
        and ev.status is JobStatus.FAILED
        and ev.message == "interrupted by worker shutdown"
        for ev in events
    )


def test_stop_during_dequeue_reenqueues_job_without_dispatch(
    tmp_path: Path, stub_child: tuple[Path, Path]
):
    script, log_file = stub_child
    settings = Settings(media_root=tmp_path, worker_idle_release_s=30.0)
    mgr = WorkerChildManager(settings, child_cmd_factory=_cmd_factory(script, log_file))
    stop = threading.Event()

    class StopOnDequeueBroker(InMemoryJobBroker):
        async def dequeue(self, timeout: float | None = None) -> Job | None:
            job = await super().dequeue(timeout)
            if job is not None:
                stop.set()    # SIGTERM lands while the job is in flight from the queue
            return job

    broker = StopOnDequeueBroker()
    job = Job("scan", {"n": 1})
    asyncio.run(broker.enqueue(job))

    handled = run_worker_supervisor(
        settings, broker, poll_timeout_s=0.05, child_manager=mgr, stop_event=stop
    )
    assert handled == 0
    assert mgr.spawn_count == 0 and not mgr.is_alive
    assert _read_runs(log_file) == []
    assert asyncio.run(broker.queue_length()) == 1
    requeued = asyncio.run(InMemoryJobBroker.dequeue(broker, timeout=0.1))
    assert requeued is not None and requeued.job_id == job.job_id


def test_sequential_raw_prefetcher_advises_dontneed_on_read_files(tmp_path: Path, monkeypatch):
    advised: list[int] = []
    monkeypatch.setattr(runner_mod, "advise_dontneed_fd", lambda fd: advised.append(fd) or True)
    files = []
    for i in range(3):
        p = tmp_path / f"f{i}.ARW"
        p.write_bytes(f"raw-bytes-{i}".encode())
        files.append(p)
    with SequentialRawPrefetcher(files, lambda p: p, maxsize=2) as pre:
        got = list(pre)
    assert len(got) == 3
    assert len(advised) == 3
