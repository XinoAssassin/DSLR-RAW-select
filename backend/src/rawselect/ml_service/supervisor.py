"""Process-isolated HTTP supervisor for rawselect-ml.

Linux + PyTorch/CUDA retain ~1.5 GiB of process anon RAM and ~300 MiB of CUDA driver context
VRAM even after every model is deleted and `torch.cuda.empty_cache()` / `malloc_trim(0)` run,
plus ~1.9 GiB of `active_file` page cache from mmap'd weights under `/cache/models`.

This supervisor keeps a tiny FastAPI process (~50 MiB, zero torch/cv2 imports) listening on
the service port and spawns the real in-process `rawselect ml-serve --in-process` server as a
single local child on demand:
- `GET /health` and `GET /status` answer directly while the child is asleep so Docker
  healthchecks and UI polling never wake the GPU.
- Compute requests (`/v1/infer/*`, `/v1/embed-text`, `/v1/decode-check`, `/probe`) spawn the
  child once on first use and keep it warm across the entire scan burst (zero residency loss).
- After `settings.ml_idle_unload_s` without an active compute request (or on `POST /unload`),
  the supervisor terminates and reaps the child — returning 100% of PyTorch/CUDA RAM and GPU
  VRAM to the OS — and immediately advises `POSIX_FADV_DONTNEED` on the model cache files so
  their `active_file` page cache drops from the container's cgroup memory count as well.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
import sys
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from rawselect.common import (
    Settings,
    evict_path_page_cache,
    get_settings,
    trim_process_memory,
)

log = logging.getLogger(__name__)

_BUILTIN_MODEL_KEYS = ["crop_blur_iqa", "dinov2_s", "siglip2_b16"]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _default_child_cmd(port: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "rawselect.cli",
        "ml-serve",
        "--in-process",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]


class MlSubprocessManager:
    """Owns the lifecycle of the single local `rawselect ml-serve --in-process` child."""

    def __init__(
        self,
        settings: Settings,
        *,
        child_cmd_factory: Callable[[int], list[str]] | None = None,
        startup_timeout_s: float = 120.0,
        stop_timeout_s: float = 10.0,
        unhealthy_after_failures: int = 3,
    ) -> None:
        self.settings = settings
        self._child_cmd_factory = child_cmd_factory or _default_child_cmd
        self.startup_timeout_s = startup_timeout_s
        self.stop_timeout_s = stop_timeout_s
        # After this many back-to-back failed child startups (e.g. CUDA/torch permanently
        # broken) `GET /health` turns 503 so the Docker healthcheck surfaces it.
        self.unhealthy_after_failures = unhealthy_after_failures
        self.consecutive_spawn_failures: int = 0
        self.last_spawn_error: str | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._port: int | None = None
        self._client: httpx.AsyncClient | None = None
        self._active_requests: int = 0
        self._last_used: float | None = None
        self.spawn_count: int = 0
        self.stop_count: int = 0

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def child_pid(self) -> int | None:
        return self._proc.pid if self.is_alive and self._proc is not None else None

    @property
    def active_requests(self) -> int:
        return self._active_requests

    def _child_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["RAWSELECT_PREVIEWS_DIR"] = str(self.settings.previews_dir)
        env["RAWSELECT_MODELS_DIR"] = str(self.settings.models_dir)
        env["RAWSELECT_GPU_MEMORY_FRACTION"] = str(self.settings.gpu_memory_fraction)
        env["RAWSELECT_ML_RESIDENCY_MODE"] = self.settings.ml_residency_mode
        env["RAWSELECT_IQA_MAX_LONG_SIDE"] = str(self.settings.iqa_max_long_side)
        env["RAWSELECT_PREFER_NVJPEG"] = "true" if self.settings.prefer_nvjpeg else "false"
        env["RAWSELECT_LOG_LEVEL"] = self.settings.log_level
        # Parent supervisor owns idle termination; disable redundant in-child timer.
        env["RAWSELECT_ML_IDLE_UNLOAD_S"] = "0"
        return env

    def _cache_dirs(self) -> list[Path | str | None]:
        return [
            self.settings.models_dir,
            os.environ.get("HF_HOME"),
            os.environ.get("TORCH_HOME"),
        ]

    async def _reap_proc(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=self.stop_timeout_s)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
        else:
            await proc.wait()

    async def _ensure_started_locked(self) -> tuple[httpx.AsyncClient, int]:
        if self._proc is not None:
            if (
                self._proc.returncode is None
                and self._client is not None
                and self._port is not None
            ):
                return self._client, self._port
            log.warning(
                "rawselect-ml: inference child (pid=%s) exited unexpectedly (rc=%s); respawning",
                self._proc.pid,
                self._proc.returncode,
            )
            old_client, old_proc = self._client, self._proc
            self._proc = None
            self._port = None
            self._client = None
            self._last_used = None
            if old_client is not None:
                with contextlib.suppress(Exception):
                    await old_client.aclose()
            # A stop cancelled mid-reap can leave a still-running proc here; finish reaping it.
            with contextlib.suppress(Exception):
                await self._reap_proc(old_proc)

        port = _pick_free_port()
        cmd = self._child_cmd_factory(port)
        proc: asyncio.subprocess.Process | None = None
        client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            timeout=httpx.Timeout(600.0, connect=10.0),
            trust_env=False,
        )
        try:
            proc = await asyncio.create_subprocess_exec(*cmd, env=self._child_env())
            deadline = time.monotonic() + self.startup_timeout_s
            while True:
                if proc.returncode is not None:
                    raise RuntimeError(
                        f"rawselect-ml child (pid={proc.pid}) exited during startup "
                        f"with code {proc.returncode}"
                    )
                try:
                    resp = await client.get("/health", timeout=2.0)
                    if resp.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"rawselect-ml child (pid={proc.pid}) did not become healthy "
                        f"within {self.startup_timeout_s:.1f}s"
                    )
                await asyncio.sleep(0.05)
        except BaseException as e:
            # Cancellation is not evidence of a broken child; only real errors count.
            if isinstance(e, Exception):
                self.consecutive_spawn_failures += 1
                self.last_spawn_error = f"{type(e).__name__}: {e}"
            with contextlib.suppress(Exception):
                await client.aclose()
            if proc is not None:
                with contextlib.suppress(Exception):
                    await self._reap_proc(proc)
            raise

        self._proc = proc
        self._port = port
        self._client = client
        self._last_used = time.monotonic()
        self.spawn_count += 1
        self.consecutive_spawn_failures = 0
        self.last_spawn_error = None
        log.info("rawselect-ml: started inference child (pid=%s, port=%d)", proc.pid, port)
        return client, port

    @asynccontextmanager
    async def acquire_child(self) -> AsyncIterator[tuple[httpx.AsyncClient, int]]:
        """Ensure the inference child is running and pin it alive for the duration of the call."""
        async with self._lifecycle_lock:
            self._active_requests += 1
            try:
                client, port = await self._ensure_started_locked()
            except BaseException:
                self._active_requests -= 1
                raise
        try:
            yield client, port
        finally:
            self._active_requests -= 1
            if self.is_alive:
                self._last_used = time.monotonic()

    def idle_seconds(self) -> float | None:
        if not self.is_alive or self._last_used is None:
            return None
        if self._active_requests > 0:
            return 0.0
        return round(max(0.0, time.monotonic() - self._last_used), 1)

    async def _stop_locked(self, *, reason: str) -> bool:
        if self._proc is None and self._client is None:
            return False
        proc, client = self._proc, self._client
        self._port = None
        self._client = None
        self._last_used = None
        if client is not None:
            with contextlib.suppress(Exception):
                await client.aclose()
        pid = proc.pid if proc is not None else None
        if proc is not None:
            # Shielded, and `self._proc` stays set until the child has actually exited: if the
            # caller (e.g. the idle watchdog during lifespan shutdown) is cancelled mid-reap, the
            # SIGTERM -> SIGKILL escalation still runs and `shutdown()` can still find the proc.
            try:
                await asyncio.shield(self._reap_proc(proc))
            finally:
                if proc.returncode is not None and self._proc is proc:
                    self._proc = None
        self.stop_count += 1

        cache_dirs = self._cache_dirs()

        def _reclaim() -> int:
            evicted = evict_path_page_cache(cache_dirs)
            trim_process_memory()
            return evicted

        evicted = await run_in_threadpool(_reclaim)
        log.info(
            "rawselect-ml: stopped inference child (pid=%s, reason=%s), "
            "advised POSIX_FADV_DONTNEED on %d cached model file(s)",
            pid,
            reason,
            evicted,
        )
        return True

    async def stop_if_idle(self, idle_s: float) -> bool:
        async with self._lifecycle_lock:
            if (
                idle_s <= 0
                or not self.is_alive
                or self._active_requests > 0
                or self._last_used is None
            ):
                return False
            if time.monotonic() - self._last_used < idle_s:
                return False
            return await self._stop_locked(reason=f"idle {idle_s:.0f}s")

    async def force_stop(self) -> tuple[bool, bool]:
        """Stop the child immediately if idle. Returns `(stopped, busy)`."""
        async with self._lifecycle_lock:
            if not self.is_alive:
                if self._proc is not None or self._client is not None:
                    await self._stop_locked(reason="cleanup")
                return False, False
            if self._active_requests > 0:
                return False, True
            return await self._stop_locked(reason="unload"), False

    async def shutdown(self) -> None:
        async with self._lifecycle_lock:
            await self._stop_locked(reason="shutdown")

    async def forward_if_alive(
        self,
        method: str,
        path: str,
        *,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response | None:
        """Send a request to the running child; never spawns. `None` if the child is gone."""
        client = self._client
        if not self.is_alive or client is None:
            return None
        try:
            return await client.request(method, path, content=content, headers=headers)
        except httpx.HTTPError as e:
            log.warning("rawselect-ml: %s %s to live child failed: %s", method, path, e)
            return None

    async def probe_child_status(self) -> dict[str, Any] | None:
        """Best-effort `GET /status` against a running child; never spawns a sleeping child."""
        client = self._client
        if not self.is_alive or client is None:
            return None
        try:
            resp = await client.get("/status", timeout=5.0)
            if resp.status_code == 200:
                return dict(resp.json())
        except Exception:
            return None
        return None


def create_ml_supervisor_app(
    settings: Settings | None = None,
    *,
    child_cmd_factory: Callable[[int], list[str]] | None = None,
    startup_timeout_s: float = 120.0,
    stop_timeout_s: float = 10.0,
) -> FastAPI:
    """Build the lightweight HTTP supervisor FastAPI app for `rawselect-ml`."""
    settings = settings or get_settings()
    supervisor = MlSubprocessManager(
        settings,
        child_cmd_factory=child_cmd_factory,
        startup_timeout_s=startup_timeout_s,
        stop_timeout_s=stop_timeout_s,
    )
    idle_unload_s = settings.ml_idle_unload_s

    async def idle_watchdog() -> None:
        interval = min(15.0, max(0.05, idle_unload_s / 2.0))
        while True:
            await asyncio.sleep(interval)
            try:
                await supervisor.stop_if_idle(idle_unload_s)
            except Exception:
                log.exception("rawselect-ml: idle supervisor check failed")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(idle_watchdog()) if idle_unload_s > 0 else None
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await supervisor.shutdown()

    app = FastAPI(title="rawselect-ml-supervisor", version="0.1.0", lifespan=lifespan)
    app.state.supervisor = supervisor

    async def _forward(request: Request, method: str, path: str) -> Response:
        body = await request.body() if method != "GET" else None
        headers: dict[str, str] = {}
        content_type = request.headers.get("content-type")
        if content_type:
            headers["content-type"] = content_type
        query = request.url.query
        target = f"{path}?{query}" if query else path
        try:
            async with supervisor.acquire_child() as (client, _port):
                resp = await client.request(
                    method,
                    target,
                    content=body,
                    headers=headers,
                )
        except HTTPException:
            raise
        except Exception as e:
            log.warning("rawselect-ml: forwarding %s %s failed: %s", method, path, e)
            raise HTTPException(
                503,
                f"rawselect-ml inference subprocess unavailable: {type(e).__name__}: {e}",
            ) from None
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )

    @app.get("/health")
    async def health() -> Any:
        if supervisor.consecutive_spawn_failures >= supervisor.unhealthy_after_failures:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unhealthy",
                    "consecutive_spawn_failures": supervisor.consecutive_spawn_failures,
                    "last_spawn_error": supervisor.last_spawn_error,
                    "child_alive": False,
                    "child_pid": None,
                },
            )
        alive = supervisor.is_alive
        return {
            "status": "ok",
            "active_model": None,
            "device": "subprocess" if alive else "sleeping",
            "child_alive": alive,
            "child_pid": supervisor.child_pid,
        }

    @app.get("/status")
    async def status() -> dict[str, Any]:
        child_status = await supervisor.probe_child_status()
        alive = supervisor.is_alive
        meta = {
            "subprocess_isolation": True,
            "child_alive": alive,
            "child_pid": supervisor.child_pid,
            "spawn_count": supervisor.spawn_count,
            "stop_count": supervisor.stop_count,
            "consecutive_spawn_failures": supervisor.consecutive_spawn_failures,
            "last_spawn_error": supervisor.last_spawn_error,
            "idle_unload_s": settings.ml_idle_unload_s,
            "idle_seconds": supervisor.idle_seconds(),
        }
        if child_status is not None:
            return {**child_status, **meta}
        return {
            "active_model": None,
            "device": "subprocess" if alive else "sleeping",
            "memory_fraction": settings.gpu_memory_fraction,
            "vram_allocated_mib": 0.0,
            "vram_reserved_mib": 0.0,
            "load_count": 0,
            "unload_count": 0,
            "resident_models": [],
            "models": [],
            "builtin_models": list(_BUILTIN_MODEL_KEYS),
            "residency_tier": settings.ml_residency_mode,
            "vram_total_gib": None,
            **meta,
        }

    @app.post("/unload")
    async def unload(request: Request) -> Any:
        stopped, busy = await supervisor.force_stop()
        if busy:
            # The child is mid-request: ask it to drop models, but never respawn a dead child.
            headers: dict[str, str] = {}
            content_type = request.headers.get("content-type")
            if content_type:
                headers["content-type"] = content_type
            resp = await supervisor.forward_if_alive(
                "POST", "/unload", content=await request.body(), headers=headers
            )
            if resp is not None:
                return Response(
                    content=resp.content,
                    status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"),
                )
        return {
            "unloaded": "subprocess" if stopped else None,
            "active_model": None,
            "device": "sleeping",
            "vram_allocated_mib": 0.0,
            "vram_reserved_mib": 0.0,
            "child_alive": False,
            "subprocess_isolation": True,
        }

    @app.get("/probe")
    async def probe(request: Request) -> Response:
        return await _forward(request, "GET", "/probe")

    @app.post("/v1/decode-check")
    async def decode_check(request: Request) -> Response:
        return await _forward(request, "POST", "/v1/decode-check")

    @app.post("/v1/infer/{model_key}")
    async def infer(model_key: str, request: Request) -> Response:
        return await _forward(request, "POST", f"/v1/infer/{model_key}")

    @app.post("/v1/embed-text")
    async def embed_text(request: Request) -> Response:
        return await _forward(request, "POST", "/v1/embed-text")

    return app
