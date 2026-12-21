"""Child process entrypoint for process-isolated `rawselect-worker`.

Spawned on demand by `rawselect.worker_supervisor`: connects back to the supervisor's
authenticated loopback TCP socket, keeps PostgreSQL / Valkey / ML client / decode & ExifTool
pools / thread-local YuNet & MediaPipe detectors warm across consecutive jobs in a burst, and
exits cleanly on `{"type": "shutdown"}` so the OS immediately reclaims 100% of native memory.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import sys

from rawselect.common import configure_console_utf8, get_settings, setup_logging
from rawselect.db import create_pool
from rawselect.ml_service.client import MlServiceClient
from rawselect.queue import Job, ValkeyJobBroker
from rawselect.worker.runner import IngestAndCacheJobRunner
from rawselect.worker.store import PostgresM0Store
from rawselect.worker_supervisor import IPC_TOKEN_ENV, recv_frame, send_frame

log = logging.getLogger(__name__)


def _raise_system_exit(_signum: int, _frame: object) -> None:
    raise SystemExit(0)


def run_worker_child(ipc_port: int) -> int:
    configure_console_utf8()
    settings = get_settings()
    setup_logging(settings.log_level, service="worker")
    # The supervisor terminates a busy child with SIGTERM (to its process group on POSIX):
    # unwind through `finally` so pools, ExifTool and connections shut down cleanly.
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _raise_system_exit)

    token = os.environ.get(IPC_TOKEN_ENV, "")
    if not token:
        log.error("worker child: %s is missing", IPC_TOKEN_ENV)
        return 2

    sock = socket.create_connection(("127.0.0.1", ipc_port), timeout=15.0)
    sock.settimeout(None)
    store: PostgresM0Store | None = None
    broker: ValkeyJobBroker | None = None
    ml_client: MlServiceClient | None = None
    runner: IngestAndCacheJobRunner | None = None
    try:
        send_frame(sock, {"type": "hello", "token": token})

        store = PostgresM0Store(create_pool(settings.db_url), owns_pool=True)
        broker = ValkeyJobBroker(settings.valkey_url)
        if settings.ml_service_url:
            ml_client = MlServiceClient(settings.ml_service_url)
        runner = IngestAndCacheJobRunner(settings, store, broker, ml_client=ml_client)

        hw = runner.hw_profile
        log.info(
            "worker: hardware profile: %d effective CPUs, %s RAM -> %d decode workers, "
            "%d ExifTool processes, prefetch %d",
            hw.effective_cpus,
            "unknown" if hw.memory_gib is None else f"{hw.memory_gib:.1f} GiB",
            hw.raw_decode_workers,
            hw.exiftool_pool_size,
            hw.prefetch_queue,
        )
        runner.log_face_model_status()

        send_frame(sock, {"type": "ready", "pid": os.getpid()})

        while True:
            msg = recv_frame(sock)
            if msg is None or msg.get("type") == "shutdown":
                break
            if msg.get("type") != "run":
                log.warning("worker child: ignoring unknown IPC message %r", msg.get("type"))
                continue
            job = Job.from_json(json.dumps(msg["job"], ensure_ascii=False))
            log.info("worker: job %s (%s) %s", job.job_id, job.job_type, job.params)
            summary = runner.run_job(job)
            send_frame(sock, {"type": "result", "summary": summary})
    except KeyboardInterrupt:
        log.info("worker child: interrupted")
    finally:
        if runner is not None and broker is not None:
            try:
                runner.run_async(broker.close(), timeout=10)
            except Exception as e:
                log.warning("worker child: broker close failed: %s", e)
        if runner is not None:
            runner.close()
        if ml_client is not None:
            ml_client.close()
        if store is not None:
            store.close()
        try:
            sock.close()
        except OSError:
            pass
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="rawselect-worker isolated child process")
    parser.add_argument("--ipc-port", type=int, required=True)
    args = parser.parse_args(argv)
    return run_worker_child(args.ipc_port)


if __name__ == "__main__":
    sys.exit(main())
