"""Tests for rawselect.ml_service.supervisor: process-isolated ML inference & idle reaping."""
from __future__ import annotations

import concurrent.futures
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rawselect.common import Settings
from rawselect.ml_service import MlServiceClient, MlServiceError, create_ml_supervisor_app
from rawselect.ml_service import supervisor as supervisor_mod

# Minimal stdlib HTTP stub server simulating `rawselect ml-serve --in-process` without torch.
_STUB_ML_SERVER = """\
import http.server
import json
import os
import socketserver
import sys
import time

PORT = int(sys.argv[1])


class ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, payload):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "active_model": None, "device": "stub"})
        elif self.path == "/status":
            self._send(200, {
                "active_model": "dinov2_s",
                "device": "stub:0",
                "memory_fraction": 0.8,
                "vram_allocated_mib": 128.0,
                "vram_reserved_mib": 256.0,
                "load_count": 1,
                "unload_count": 0,
                "resident_models": ["dinov2_s"],
                "models": [],
                "builtin_models": ["crop_blur_iqa", "dinov2_s", "siglip2_b16"],
                "residency_tier": "all_resident",
                "vram_total_gib": 8.0,
                "child_idle_env": os.environ.get("RAWSELECT_ML_IDLE_UNLOAD_S"),
            })
        elif self.path == "/probe":
            self._send(200, {"stub": True, "pid": os.getpid()})
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/unload":
            self._send(200, {"unloaded": "dinov2_s", "pid": os.getpid()})
            return
        if self.path == "/v1/infer/crash":
            os._exit(1)
        if self.path == "/v1/infer/slow":
            delay = float((body.get("params") or {}).get("delay", 0.35))
            time.sleep(delay)
            self._send(200, {"model_key": "slow", "pid": os.getpid(), "result": {"ok": True}})
            return
        if self.path == "/v1/infer/missing":
            self._send(404, {"detail": "no inference handler for 'missing'"})
            return
        if self.path.startswith("/v1/infer/"):
            model_key = self.path.split("/")[-1]
            self._send(200, {
                "model_key": model_key,
                "device": "stub:0",
                "duration_ms": 1.0,
                "result": {"pid": os.getpid(), "keys": body.get("keys", []),
                           "params": body.get("params", {})},
            })
            return
        if self.path == "/v1/embed-text":
            queries = body.get("queries", [])
            self._send(200, {
                "model": body.get("model", "siglip2_b16"),
                "version": "1",
                "dim": 2,
                "vectors": [[1.0, 0.0] for _ in queries],
            })
            return
        if self.path == "/v1/decode-check":
            self._send(200, {"backend": "stub", "count": len(body.get("keys", [])),
                             "pid": os.getpid()})
            return
        self._send(404, {"detail": "unknown path"})


with ReusableTCPServer(("127.0.0.1", PORT), Handler) as srv:
    srv.serve_forever()
"""


@pytest.fixture
def stub_script(tmp_path: Path) -> Path:
    script = tmp_path / "stub_ml_child.py"
    script.write_text(_STUB_ML_SERVER, encoding="utf-8")
    return script


def _factory(script: Path):
    return lambda port: [sys.executable, str(script), str(port)]


def test_supervisor_import_does_not_load_heavy_ml_libraries():
    code = (
        "import sys, rawselect.ml_service.supervisor; "
        "bad = [m for m in ('torch', 'timm', 'transformers', 'pyiqa', 'cv2') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         encoding="utf-8", timeout=60)
    assert res.returncode == 0, res.stderr


def test_health_and_status_do_not_wake_sleeping_child(tmp_path: Path, stub_script: Path):
    settings = Settings(previews_dir=tmp_path, models_dir=tmp_path / "models",
                        ml_idle_unload_s=30.0)
    app = create_ml_supervisor_app(settings, child_cmd_factory=_factory(stub_script))
    with TestClient(app) as tc:
        client = MlServiceClient(http=tc)
        h = client.health()
        assert h == {
            "status": "ok",
            "active_model": None,
            "device": "sleeping",
            "child_alive": False,
            "child_pid": None,
        }
        st = client.status()
        assert st["subprocess_isolation"] is True
        assert st["child_alive"] is False and st["child_pid"] is None
        assert st["device"] == "sleeping" and st["vram_allocated_mib"] == 0.0
        assert st["spawn_count"] == 0 and st["idle_seconds"] is None
        assert app.state.supervisor.spawn_count == 0
        # /unload while asleep is a clean no-op and never spawns
        u = client.unload()
        assert u["unloaded"] is None and u["child_alive"] is False
        assert app.state.supervisor.spawn_count == 0


def test_compute_requests_spawn_once_reuse_child_and_forward_errors(
    tmp_path: Path, stub_script: Path
):
    settings = Settings(previews_dir=tmp_path, models_dir=tmp_path / "models",
                        ml_idle_unload_s=30.0)
    app = create_ml_supervisor_app(settings, child_cmd_factory=_factory(stub_script))
    with TestClient(app) as tc:
        client = MlServiceClient(http=tc)
        # Concurrent first requests must spawn only ONE child
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(client.infer, "dinov2_s", [f"k{i}.jpg"]) for i in range(4)]
            results = [f.result() for f in futs]
        pids = {r["result"]["pid"] for r in results}
        assert len(pids) == 1
        pid = next(iter(pids))
        assert app.state.supervisor.spawn_count == 1

        # All other compute endpoints share the same warm child
        assert client.probe()["pid"] == pid
        assert client.decode_check(["a.jpg"])["pid"] == pid
        assert client.embed_text(["日落", "海边"]) == [[1.0, 0.0], [1.0, 0.0]]
        assert app.state.supervisor.spawn_count == 1

        # Status proxies child info while alive & child got RAWSELECT_ML_IDLE_UNLOAD_S=0
        st = client.status()
        assert st["child_alive"] is True and isinstance(st["child_pid"], int)
        if sys.platform != "win32":
            assert st["child_pid"] == pid
        assert st["device"] == "stub:0" and st["vram_allocated_mib"] == 128.0
        assert st["child_idle_env"] == "0"
        assert st["spawn_count"] == 1 and st["stop_count"] == 0

        # HTTP 404 from child is forwarded verbatim
        with pytest.raises(MlServiceError) as ei:
            client.infer("missing", ["a.jpg"])
        assert ei.value.status_code == 404


def test_idle_watchdog_reaps_child_evicts_cache_and_respawns_on_next_request(
    tmp_path: Path, stub_script: Path, monkeypatch
):
    evict_calls: list[list] = []
    trim_calls: list[int] = []
    monkeypatch.setattr(
        supervisor_mod, "evict_path_page_cache",
        lambda paths: evict_calls.append(list(paths)) or 3,
    )
    monkeypatch.setattr(
        supervisor_mod, "trim_process_memory",
        lambda: trim_calls.append(1) or True,
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    settings = Settings(previews_dir=tmp_path, models_dir=models_dir, ml_idle_unload_s=0.2)
    app = create_ml_supervisor_app(settings, child_cmd_factory=_factory(stub_script))
    with TestClient(app) as tc:
        client = MlServiceClient(http=tc)
        first = client.infer("dinov2_s", ["a.jpg"])
        pid1 = first["result"]["pid"]
        assert app.state.supervisor.is_alive

        # A request longer than ml_idle_unload_s must NOT be killed mid-flight
        slow = client.infer("slow", params={"delay": 0.4})
        assert slow["pid"] == pid1 and slow["result"] == {"ok": True}
        assert app.state.supervisor.spawn_count == 1 and app.state.supervisor.stop_count == 0

        # Once idle for > 0.2s, watchdog stops & reaps the child and evicts model page cache
        deadline = time.monotonic() + 3.0
        while app.state.supervisor.is_alive and time.monotonic() < deadline:
            time.sleep(0.03)
        assert not app.state.supervisor.is_alive
        assert app.state.supervisor.stop_count == 1
        assert len(evict_calls) == 1 and models_dir in evict_calls[0]
        assert len(trim_calls) == 1
        assert client.status()["device"] == "sleeping"

        # Next request transparently spawns a fresh child with a new PID
        second = client.infer("dinov2_s", ["b.jpg"])
        pid2 = second["result"]["pid"]
        assert pid2 != pid1
        assert app.state.supervisor.spawn_count == 2

        # Explicit POST /unload stops the child immediately
        u = client.unload()
        assert u["unloaded"] == "subprocess" and u["child_alive"] is False
        assert not app.state.supervisor.is_alive
        assert app.state.supervisor.stop_count == 2


def test_unexpected_child_crash_recovers_on_next_request(tmp_path: Path, stub_script: Path):
    settings = Settings(previews_dir=tmp_path, models_dir=tmp_path / "models",
                        ml_idle_unload_s=30.0)
    app = create_ml_supervisor_app(settings, child_cmd_factory=_factory(stub_script))
    with TestClient(app) as tc:
        client = MlServiceClient(http=tc)
        pid1 = client.infer("dinov2_s", ["a.jpg"])["result"]["pid"]

        # Force the child to crash mid-request -> supervisor returns 503
        with pytest.raises(MlServiceError) as ei:
            client.infer("crash", ["a.jpg"])
        assert ei.value.status_code == 503

        # Next request automatically detects dead child and spawns a fresh one
        pid2 = client.infer("dinov2_s", ["b.jpg"])["result"]["pid"]
        assert pid2 != pid1
        assert app.state.supervisor.spawn_count == 2
