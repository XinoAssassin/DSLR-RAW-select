"""Process-isolated supervisor for rawselect-worker.

Heavy worker jobs decode 42 MP RAWs through LibRaw, OpenCV, MediaPipe/LiteRT and OpenMP
(`libgomp`). On Linux, their C++ thread pools and fragmented glibc arenas keep ~800-900 MiB
of process anon RAM resident even after Python thread pools shut down and `malloc_trim(0)` runs.

This module deliberately lives outside `rawselect.worker` so importing it never executes
`rawselect/worker/__init__.py` and never pulls `cv2`, `rawpy`, `mediapipe`, `PIL`, `psycopg`
or `torch` into the long-lived supervisor (~45-55 MiB RSS):
- While no jobs are queued, no child process exists.
- On the first job, the supervisor spawns a single `python -m rawselect.worker.child` process
  and talks to it over an authenticated loopback TCP JSON-framed socket (immune to any C/C++
  stdout/stderr noise from MediaPipe/OpenCV; child logs inherit container stdout/stderr).
- Consecutive jobs in a burst reuse the same warm child (pools, ExifTool, YuNet, MediaPipe
  stay warm with zero per-job cold-start penalty).
- Once idle for `settings.worker_idle_release_s`, the supervisor asks the child to exit cleanly
  and reaps it, returning 100% of native memory and threads to the OS.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from rawselect.common import Settings, trim_process_memory
from rawselect.queue import Job, JobBroker, JobEvent, JobStatus

log = logging.getLogger(__name__)

T = TypeVar("T")

IPC_TOKEN_ENV = "RAWSELECT_WORKER_IPC_TOKEN"
_FRAME_HEADER = struct.Struct("!I")
_MAX_FRAME_BYTES = 32 * 1024 * 1024


class WorkerChildCrashedError(RuntimeError):
    """Raised when the worker child exits unexpectedly while executing a job."""

    def __init__(self, returncode: int | None, message: str) -> None:
        super().__init__(message)
        self.returncode = returncode


class WorkerChildStartError(WorkerChildCrashedError):
    """Raised when the worker child cannot be spawned, connect back, or authenticate."""


class WorkerShutdownInterruptedError(RuntimeError):
    """Raised when a supervisor shutdown is requested while waiting for a job result."""


# ---------------------------------------------------------------------------
# length-prefixed UTF-8 JSON framing over loopback TCP
# ---------------------------------------------------------------------------

_STOP_POLL_S = 0.25


def send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(raw) > _MAX_FRAME_BYTES:
        raise ValueError(f"IPC frame too large: {len(raw)} bytes")
    sock.sendall(_FRAME_HEADER.pack(len(raw)) + raw)


def _recv_exact(
    sock: socket.socket,
    n: int,
    *,
    allow_clean_eof: bool = False,
    stop_event: threading.Event | None = None,
) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        if stop_event is not None and stop_event.is_set():
            raise WorkerShutdownInterruptedError("shutdown requested while awaiting IPC frame")
        try:
            chunk = sock.recv(n - len(buf))
        except TimeoutError:
            if stop_event is None:
                raise
            continue    # poll tick: re-check stop_event, keep the partial buffer
        if not chunk:
            if allow_clean_eof and not buf:
                return None
            raise EOFError(f"unexpected EOF after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(
    sock: socket.socket,
    *,
    max_bytes: int = _MAX_FRAME_BYTES,
    stop_event: threading.Event | None = None,
) -> dict[str, Any] | None:
    """Read one frame. With `stop_event`, the socket is polled so that setting the event
    interrupts a blocking wait with `WorkerShutdownInterruptedError`."""
    prev_timeout = sock.gettimeout()
    if stop_event is not None:
        sock.settimeout(_STOP_POLL_S)
    try:
        header = _recv_exact(
            sock, _FRAME_HEADER.size, allow_clean_eof=True, stop_event=stop_event
        )
        if header is None:
            return None
        (size,) = _FRAME_HEADER.unpack(header)
        if size > max_bytes:
            raise ValueError(f"IPC frame size {size} exceeds limit {max_bytes}")
        body = _recv_exact(sock, size, stop_event=stop_event)
    finally:
        if stop_event is not None:
            with contextlib.suppress(OSError):
                sock.settimeout(prev_timeout)
    assert body is not None
    obj = json.loads(body.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object frame, got {type(obj).__name__}")
    return obj


# ---------------------------------------------------------------------------
# child process manager
# ---------------------------------------------------------------------------

def _default_child_cmd(port: int) -> list[str]:
    return [sys.executable, "-m", "rawselect.worker.child", "--ipc-port", str(port)]


class WorkerChildManager:
    """Spawns, reuses, and reaps the single worker child process."""

    def __init__(
        self,
        settings: Settings,
        *,
        child_cmd_factory: Callable[[int], list[str]] | None = None,
        startup_timeout_s: float = 30.0,
        stop_timeout_s: float = 10.0,
    ) -> None:
        self.settings = settings
        self._child_cmd_factory = child_cmd_factory or _default_child_cmd
        self.startup_timeout_s = startup_timeout_s
        self.stop_timeout_s = stop_timeout_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._conn: socket.socket | None = None
        self.spawn_count: int = 0
        self.stop_count: int = 0

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def child_pid(self) -> int | None:
        return self._proc.pid if self.is_alive and self._proc is not None else None

    def _child_env(self, token: str) -> dict[str, str]:
        env = dict(os.environ)
        env["RAWSELECT_DB_URL"] = self.settings.db_url
        env["RAWSELECT_VALKEY_URL"] = self.settings.valkey_url
        env["RAWSELECT_ML_SERVICE_URL"] = self.settings.ml_service_url
        env["RAWSELECT_MEDIA_ROOT"] = str(self.settings.media_root)
        env["RAWSELECT_THUMBS_DIR"] = str(self.settings.thumbs_dir)
        env["RAWSELECT_PREVIEWS_DIR"] = str(self.settings.previews_dir)
        env["RAWSELECT_MODELS_DIR"] = str(self.settings.models_dir)
        env["RAWSELECT_TRASH_DIRNAME"] = self.settings.trash_dirname
        env["RAWSELECT_HDR_EXPORT_DIR"] = (
            str(self.settings.hdr_export_dir) if self.settings.hdr_export_dir is not None else ""
        )
        env["RAWSELECT_EXIFTOOL_POOL_SIZE"] = str(self.settings.exiftool_pool_size)
        env["RAWSELECT_RAW_DECODE_WORKERS"] = str(self.settings.raw_decode_workers)
        env["RAWSELECT_PREFETCH_QUEUE"] = str(self.settings.prefetch_queue)
        env["RAWSELECT_LOG_LEVEL"] = self.settings.log_level
        env["RAWSELECT_WORKER_IDLE_RELEASE_S"] = "0"
        env[IPC_TOKEN_ENV] = token
        return env

    @staticmethod
    def _signal_child(proc: subprocess.Popen[bytes], *, kill: bool) -> None:
        """On POSIX, signal the child's whole process group (it is a session leader, see
        `ensure_started`) so ExifTool `-stay_open` grandchildren do not outlive it."""
        if os.name == "posix":
            sig = signal.SIGKILL if kill else signal.SIGTERM
            try:
                os.killpg(proc.pid, sig)
                return
            except OSError:    # includes ProcessLookupError; fall back to the child alone
                pass
        with contextlib.suppress(OSError):
            if kill:
                proc.kill()
            else:
                proc.terminate()

    def _terminate_and_reap(self, proc: subprocess.Popen[bytes], *, graceful_wait_s: float) -> int:
        if proc.poll() is None:
            if graceful_wait_s > 0:
                try:
                    return proc.wait(timeout=graceful_wait_s)
                except subprocess.TimeoutExpired:
                    pass
            self._signal_child(proc, kill=False)
            try:
                return proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._signal_child(proc, kill=True)
                return proc.wait()
        return proc.wait()

    def _cleanup_dead(self) -> int | None:
        proc, conn = self._proc, self._conn
        self._proc = None
        self._conn = None
        if conn is not None:
            with contextlib.suppress(OSError):
                conn.close()
        if proc is not None:
            return self._terminate_and_reap(proc, graceful_wait_s=0.5)
        return None

    def ensure_started(self) -> None:
        if self.is_alive and self._conn is not None:
            return
        if self._proc is not None or self._conn is not None:
            rc = self._cleanup_dead()
            log.warning("worker: previous child exited unexpectedly (rc=%s); respawning", rc)

        token = secrets.token_hex(16)
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        proc: subprocess.Popen[bytes] | None = None
        conn: socket.socket | None = None
        try:
            server.bind(("127.0.0.1", 0))
            port = int(server.getsockname()[1])
            server.listen(1)
            server.settimeout(0.2)

            cmd = self._child_cmd_factory(port)
            proc = subprocess.Popen(
                cmd, env=self._child_env(token), start_new_session=os.name == "posix"
            )

            deadline = time.monotonic() + self.startup_timeout_s
            while conn is None:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"worker child (pid={proc.pid}) exited during startup "
                        f"with code {proc.returncode}"
                    )
                try:
                    conn, _addr = server.accept()
                except TimeoutError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"worker child (pid={proc.pid}) did not connect within "
                            f"{self.startup_timeout_s:.1f}s"
                        ) from None
            server.close()

            remaining = max(0.5, deadline - time.monotonic())
            conn.settimeout(remaining)
            hello = recv_frame(conn)
            if (
                hello is None
                or hello.get("type") != "hello"
                or not isinstance(hello.get("token"), str)
                or not secrets.compare_digest(hello["token"], token)
            ):
                raise RuntimeError("worker child failed IPC authentication handshake")

            remaining = max(0.5, deadline - time.monotonic())
            conn.settimeout(remaining)
            ready = recv_frame(conn)
            if ready is None or ready.get("type") != "ready":
                raise RuntimeError(f"worker child did not become ready (got {ready!r})")
            conn.settimeout(None)
        except BaseException as e:
            with contextlib.suppress(OSError):
                server.close()
            if conn is not None:
                with contextlib.suppress(OSError):
                    conn.close()
            rc: int | None = None
            if proc is not None:
                with contextlib.suppress(Exception):
                    rc = self._terminate_and_reap(proc, graceful_wait_s=0.0)
            if isinstance(e, Exception) and not isinstance(e, WorkerChildStartError):
                raise WorkerChildStartError(rc, f"worker child failed to start: {e}") from e
            raise

        self._proc = proc
        self._conn = conn
        self.spawn_count += 1
        log.info("worker: started worker child (pid=%s)", proc.pid)

    def run_job(
        self, job: Job, *, stop_event: threading.Event | None = None
    ) -> dict[str, Any]:
        """Run `job` in the child. Raises `WorkerChildStartError` if the child cannot start,
        `WorkerChildCrashedError` if it dies mid-job, and `WorkerShutdownInterruptedError`
        (after terminating the child) if `stop_event` is set while awaiting the result."""
        self.ensure_started()
        assert self._conn is not None and self._proc is not None
        pid = self._proc.pid
        try:
            send_frame(self._conn, {"type": "run", "job": json.loads(job.to_json())})
            reply = recv_frame(self._conn, stop_event=stop_event)
        except WorkerShutdownInterruptedError:
            # The child is busy and will not read a shutdown frame; terminate it right away
            # so the supervisor exits inside the container stop grace period.
            self.stop(reason="shutdown", graceful_wait_s=0.0)
            raise WorkerShutdownInterruptedError(
                f"worker child (pid={pid}) terminated: shutdown requested while running job "
                f"{job.job_id}"
            ) from None
        except (EOFError, OSError, ValueError) as e:
            rc = self._cleanup_dead()
            raise WorkerChildCrashedError(
                rc, f"worker child (pid={pid}) crashed while running job {job.job_id} "
                    f"(rc={rc}): {e}"
            ) from None
        if reply is None:
            rc = self._cleanup_dead()
            raise WorkerChildCrashedError(
                rc, f"worker child (pid={pid}) exited unexpectedly while running job "
                    f"{job.job_id} (rc={rc})"
            )
        if reply.get("type") != "result" or not isinstance(reply.get("summary"), dict):
            rc = self._cleanup_dead()
            raise WorkerChildCrashedError(
                rc, f"worker child (pid={pid}) returned invalid IPC reply: {reply!r}"
            )
        return dict(reply["summary"])

    def stop(self, *, reason: str = "idle", graceful_wait_s: float | None = None) -> bool:
        if self._proc is None and self._conn is None:
            return False
        proc, conn = self._proc, self._conn
        self._proc = None
        self._conn = None
        pid = proc.pid if proc is not None else None
        if conn is not None:
            with contextlib.suppress(OSError):
                conn.settimeout(2.0)
                send_frame(conn, {"type": "shutdown"})
            with contextlib.suppress(OSError):
                conn.close()
        if proc is not None:
            self._terminate_and_reap(
                proc,
                graceful_wait_s=self.stop_timeout_s if graceful_wait_s is None else graceful_wait_s,
            )
        self.stop_count += 1
        trim_process_memory()
        log.info("worker: stopped worker child (pid=%s, reason=%s)", pid, reason)
        return True


# ---------------------------------------------------------------------------
# supervisor loop
# ---------------------------------------------------------------------------

class _LoopThread:
    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def run(self, coro: Coroutine[Any, Any, T], timeout: float | None = None) -> T:
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(
                    target=self._loop.run_forever,
                    name="rawselect-supervisor-loop",
                    daemon=True,
                )
                self._thread.start()
            loop = self._loop
        return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout)

    def close(self) -> None:
        with self._lock:
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
        if loop is None:
            return
        loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=10)
        loop.close()


def _run_startup_migrations(settings: Settings) -> None:
    """Apply pending SQL migrations in a short-lived subprocess so psycopg stays out of parent."""
    env = dict(os.environ)
    env["RAWSELECT_DB_URL"] = settings.db_url
    env["RAWSELECT_LOG_LEVEL"] = settings.log_level
    res = subprocess.run(
        [sys.executable, "-m", "rawselect.cli", "db", "migrate"],
        env=env,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"startup db migrate failed with exit code {res.returncode}")


def _mark_job_failed_db(db_url: str, job_id: str, error: str) -> None:
    """Best-effort crash recovery: lazily import psycopg only if a child actually crashes."""
    try:
        import psycopg

        with psycopg.connect(db_url, autocommit=True) as conn:
            conn.execute(
                "UPDATE jobs SET status = 'failed', error = %s, finished_at = NOW() "
                "WHERE id = %s::uuid AND status NOT IN ('done', 'failed', 'cancelled')",
                (error, job_id),
            )
    except Exception as e:
        log.warning("worker: failed to record crash for job %s in DB: %s", job_id, e)


def run_worker_supervisor(
    settings: Settings,
    broker: JobBroker | None = None,
    max_jobs: int | None = None,
    *,
    poll_timeout_s: float = 5.0,
    idle_timeout_s: float | None = None,
    child_cmd_factory: Callable[[int], list[str]] | None = None,
    run_migrations: bool | None = None,
    startup_timeout_s: float = 30.0,
    stop_timeout_s: float = 10.0,
    child_manager: WorkerChildManager | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Supervise `rawselect-worker`: dequeue jobs in a tiny parent process and execute them in
    a reusable child process that exits cleanly once idle for `settings.worker_idle_release_s`.

    Setting `stop_event` (or SIGTERM, when called from the main thread) stops the loop: a job
    popped during the stop is re-enqueued, and a running job's child is terminated and the job
    is marked failed."""
    owns_broker = broker is None
    should_migrate = (
        run_migrations
        if run_migrations is not None
        else (owns_broker and child_cmd_factory is None and child_manager is None)
    )
    if should_migrate:
        _run_startup_migrations(settings)

    if broker is None:
        from rawselect.queue import ValkeyJobBroker

        broker = ValkeyJobBroker(settings.valkey_url)

    manager = child_manager or WorkerChildManager(
        settings,
        child_cmd_factory=child_cmd_factory,
        startup_timeout_s=startup_timeout_s,
        stop_timeout_s=stop_timeout_s,
    )
    loop = _LoopThread()
    stop_requested = stop_event if stop_event is not None else threading.Event()

    def _fail_job(job_id: str, message: str) -> None:
        with contextlib.suppress(Exception):
            loop.run(broker.publish(JobEvent(job_id, JobStatus.FAILED, message=message)),
                     timeout=10)
        if owns_broker:
            _mark_job_failed_db(settings.db_url, job_id, message)

    prev_sigterm = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda _signum, _frame: stop_requested.set())
        installed_sigterm = True

    handled = 0
    idle_since = time.monotonic()
    log.info(
        "worker: supervisor waiting for jobs (media_root=%s, idle_release_s=%.0f)",
        settings.media_root,
        settings.worker_idle_release_s,
    )
    try:
        while not stop_requested.is_set() and (max_jobs is None or handled < max_jobs):
            try:
                job = loop.run(broker.dequeue(timeout=poll_timeout_s))
            except Exception as e:
                log.warning("worker: dequeue failed (%s); retrying in 2s", e)
                if idle_timeout_s is not None and time.monotonic() - idle_since >= idle_timeout_s:
                    break
                time.sleep(2.0)
                continue
            if job is None:
                idle_for = time.monotonic() - idle_since
                if (
                    manager.is_alive
                    and settings.worker_idle_release_s > 0
                    and idle_for >= settings.worker_idle_release_s
                ):
                    manager.stop(reason=f"idle {idle_for:.0f}s")
                if idle_timeout_s is not None and idle_for >= idle_timeout_s:
                    break
                continue
            if stop_requested.is_set():
                # Shutdown arrived while dequeue was blocking: hand the job back untouched.
                try:
                    loop.run(broker.enqueue(job), timeout=5)
                    log.info("worker: shutdown requested; re-enqueued job %s", job.job_id)
                except Exception as e:
                    log.error("worker: failed to re-enqueue job %s on shutdown: %s",
                              job.job_id, e)
                break
            log.info("worker: dispatching job %s (%s) %s", job.job_id, job.job_type, job.params)
            try:
                summary = manager.run_job(job, stop_event=stop_requested)
                log.info("worker: job %s %s", job.job_id, summary.get("status"))
            except WorkerShutdownInterruptedError as e:
                log.warning("%s", e)
                _fail_job(job.job_id, "interrupted by worker shutdown")
                handled += 1
                break
            except WorkerChildCrashedError as e:    # includes WorkerChildStartError
                log.error("%s", e)
                _fail_job(job.job_id, str(e))
            handled += 1
            idle_since = time.monotonic()
    except KeyboardInterrupt:
        log.info("worker: supervisor interrupted")
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)
        manager.stop(reason="shutdown")
        if owns_broker:
            try:
                loop.run(broker.close(), timeout=10)
            except Exception as e:
                log.warning("worker: broker close failed: %s", e)
        loop.close()
    return handled
