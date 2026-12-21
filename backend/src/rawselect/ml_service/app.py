"""rawselect-ml: the stateless GPU inference service (docs/architecture.md §4).

No database, no /media/dslr: inputs are preview keys relative to the shared, read-only
/cache/previews (settings.previews_dir), or inline base64 JPEGs when the app is created with
allow_inline_jpeg=True (tests). Model handlers plug in through register_inference_handler and
are served at POST /v1/infer/{model_key}, kept resident by GpuModelManager per VRAM tier;
text-capable ones (siglip2_b16) also at POST /v1/embed-text. The production handlers live in
models.py and are registered on app creation unless register_builtins=False.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from rawselect.common import Settings, advise_dontneed_fd, get_settings, normalize_rel_dir

from .gpu_manager import (
    ALL_RESIDENT_GROUP,
    WIDE_CO_RESIDENT_GROUP,
    GpuModelManager,
    JpegDecodeError,
    cap_long_side_for_iqa,
    decode_jpegs_gpu,
    detect_gpu_vram_gib,
    lanczos4_resize_gpu,
    probe_compute_environment,
    select_ml_residency_policy,
)

log = logging.getLogger(__name__)

MAX_BATCH = 256


class ImageBatch(BaseModel):
    keys: list[str] = Field(default_factory=list, description="paths relative to previews_dir")
    jpeg_b64: list[str] = Field(default_factory=list, description="inline JPEGs (test mode)")
    flips: list[int] | None = Field(default=None, description="LibRaw sizes.flip per image")


class DecodeCheckRequest(ImageBatch):
    resize_long_side: int = Field(default=518, ge=1, le=4096)


class InferRequest(ImageBatch):
    params: dict[str, Any] = Field(default_factory=dict)


@dataclass
class InferContext:
    """Handed to a handler's infer(): where to run and how to get the request's pixels."""
    device: str
    settings: Settings
    request: InferRequest
    _decode: Callable[[ImageBatch], tuple[list[Any], str]]

    def decode(self) -> tuple[list[Any], str]:
        """The request's images as oriented uint8 RGB CHW tensors on the device, plus the
        decode backend tag ("cuda_nvjpeg" | "cpu_cv2") to store alongside the results."""
        return self._decode(self.request)

    def cap_for_iqa(self, img: Any) -> Any:
        return cap_long_side_for_iqa(img, self.settings.iqa_max_long_side)


class EmbedTextRequest(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=MAX_BATCH)
    model: str = "siglip2_b16"


@dataclass(frozen=True)
class InferenceHandler:
    """load(device) -> model, run by GpuModelManager when model_key becomes resident.
    infer(model, ctx) -> JSON-able dict, run while the model is held.
    embed_text(model, queries) -> one vector per query, for models that also embed text."""
    load: Callable[[str], Any]
    infer: Callable[[Any, InferContext], dict[str, Any]]
    embed_text: Callable[[Any, list[str]], list[list[float]]] | None = None
    version: str | None = None


_GLOBAL_HANDLERS: dict[str, InferenceHandler] = {}
_GLOBAL_LOCK = threading.Lock()


def register_inference_handler(model_key: str, handler: InferenceHandler) -> None:
    """Process-wide registration, for stage modules that plug in at import time. Apps see
    handlers registered before or after they were created; app-local ones take precedence."""
    with _GLOBAL_LOCK:
        _GLOBAL_HANDLERS[model_key] = handler


def unregister_inference_handler(model_key: str) -> None:
    with _GLOBAL_LOCK:
        _GLOBAL_HANDLERS.pop(model_key, None)


@dataclass
class MlRuntime:
    settings: Settings
    manager: GpuModelManager
    allow_inline_jpeg: bool = False
    handlers: dict[str, InferenceHandler] = field(default_factory=dict)
    builtin_handlers: dict[str, InferenceHandler] = field(default_factory=dict)

    def register_inference_handler(self, model_key: str, handler: InferenceHandler) -> None:
        self.handlers[model_key] = handler

    def register_builtin_handler(self, model_key: str, handler: InferenceHandler) -> None:
        """The production models (models.py): served unless a handler of the same key is
        registered app-locally or process-wide, and listed apart as builtin_models."""
        self.builtin_handlers[model_key] = handler

    def handler_for(self, model_key: str) -> InferenceHandler | None:
        if model_key in self.handlers:
            return self.handlers[model_key]
        with _GLOBAL_LOCK:
            if model_key in _GLOBAL_HANDLERS:
                return _GLOBAL_HANDLERS[model_key]
        return self.builtin_handlers.get(model_key)

    def model_keys(self) -> list[str]:
        with _GLOBAL_LOCK:
            return sorted(set(self.handlers) | set(_GLOBAL_HANDLERS))

    def builtin_model_keys(self) -> list[str]:
        return sorted(self.builtin_handlers)

    # -- inputs --------------------------------------------------------------

    def _resolve_key(self, key: str) -> Path:
        try:
            rel = normalize_rel_dir(key)
        except ValueError as e:
            raise HTTPException(400, f"bad preview key {key!r}: {e}") from None
        if not rel or key.startswith(("/", "\\")):
            raise HTTPException(400, f"bad preview key {key!r}")
        root = Path(self.settings.previews_dir).resolve()
        path = (root / rel).resolve()
        if not path.is_relative_to(root):
            raise HTTPException(400, f"preview key escapes previews_dir: {key!r}")
        return path

    def read_blobs(self, batch: ImageBatch) -> list[bytes]:
        if batch.jpeg_b64 and not self.allow_inline_jpeg:
            raise HTTPException(400, "inline jpeg_b64 is disabled on this server")
        if batch.keys and batch.jpeg_b64:
            raise HTTPException(400, "send keys or jpeg_b64, not both")
        n = len(batch.keys) + len(batch.jpeg_b64)
        if n > MAX_BATCH:
            raise HTTPException(413, f"{n} images > batch limit {MAX_BATCH}")
        if batch.flips is not None and len(batch.flips) != n:
            raise HTTPException(400, f"{len(batch.flips)} flips for {n} images")
        blobs = []
        for key in batch.keys:
            path = self._resolve_key(key)
            try:
                with open(path, "rb") as fh:
                    blobs.append(fh.read())
                    advise_dontneed_fd(fh.fileno())
            except FileNotFoundError:
                raise HTTPException(404, f"preview not found: {key}") from None
            except OSError as e:
                raise HTTPException(500, f"cannot read {key}: {e}") from None
        for i, s in enumerate(batch.jpeg_b64):
            try:
                blobs.append(base64.b64decode(s, validate=True))
            except (binascii.Error, ValueError):
                raise HTTPException(400, f"jpeg_b64[{i}] is not valid base64") from None
        return blobs

    def decode(self, batch: ImageBatch) -> tuple[list[Any], str]:
        blobs = self.read_blobs(batch)
        try:
            return decode_jpegs_gpu(blobs, batch.flips, device=self.manager.device,
                                    prefer_nvjpeg=self.settings.prefer_nvjpeg)
        except JpegDecodeError as e:
            raise HTTPException(422, str(e)) from None


def _fit_long_side(h: int, w: int, long_side: int) -> tuple[int, int]:
    s = long_side / max(h, w)
    return max(1, round(h * s)), max(1, round(w * s))


WIDE_CO_RESIDENT_GROUPS = (WIDE_CO_RESIDENT_GROUP,)      # kept for older imports


def _infer_residency_tier(manager: GpuModelManager) -> str:
    """The tier a caller-built manager's co_resident_groups amount to, else "custom"."""
    groups = set(manager.co_resident_groups)
    if not groups:
        return "single"
    if groups == {WIDE_CO_RESIDENT_GROUP}:
        return "wide_co_resident"
    if groups == {ALL_RESIDENT_GROUP}:
        return "all_resident"
    return "custom"


def create_ml_app(settings: Settings | None = None, *, manager: GpuModelManager | None = None,
                  allow_inline_jpeg: bool = False,
                  handlers: dict[str, InferenceHandler] | None = None,
                  register_builtins: bool = True) -> FastAPI:
    """register_builtins adds dinov2_s, siglip2_b16 and crop_blur_iqa (models.py) as the
    lowest-precedence handlers; nothing is loaded until the first request for one.

    The default manager's residency follows settings.ml_residency_mode; "auto" picks by total
    VRAM (select_ml_residency_policy): under 6 GiB one model at a time; under 7.5 GiB dinov2_s
    (99 MiB) and siglip2_b16 (748 MiB) co-resident so wide-pass batches and live semantic
    search never thrash, both evicted before crop_blur_iqa (920 MiB weights) loads; from
    7.5 GiB (an 8 GB RTX 3060 Ti reports 7.65) all three stay loaded, ~4.8 GiB peak. A CUDA OOM
    with other models resident evicts them and retries once. A caller-built manager keeps its
    own groups; /status reports the tier they amount to.

    With settings.ml_idle_unload_s > 0 a watchdog, running for the app's lifespan, frees every
    resident model (VRAM, CUDA cache, host RAM) once none has been used for that long."""
    settings = settings or get_settings()
    if manager is None:
        vram_total_gib = detect_gpu_vram_gib()
        residency_tier, groups = select_ml_residency_policy(vram_total_gib,
                                                            settings.ml_residency_mode)
        manager = GpuModelManager(memory_fraction=settings.gpu_memory_fraction,
                                  co_resident_groups=groups)
        log.info("rawselect-ml: GPU VRAM %s, residency tier %s (ml_residency_mode=%s)",
                 "n/a" if vram_total_gib is None else f"{vram_total_gib:.2f} GiB",
                 residency_tier, settings.ml_residency_mode)
    else:
        requested = manager._requested_device
        vram_total_gib = detect_gpu_vram_gib(requested) if requested != "cpu" else None
        residency_tier = _infer_residency_tier(manager)
    rt = MlRuntime(settings=settings, manager=manager, allow_inline_jpeg=allow_inline_jpeg,
                   handlers=dict(handlers or {}))
    if register_builtins:
        from .models import register_builtin_models  # models.py imports this module
        register_builtin_models(rt.register_builtin_handler)
    idle_unload_s = settings.ml_idle_unload_s

    async def idle_watchdog() -> None:
        interval = min(30.0, max(0.05, idle_unload_s / 2.0))
        while True:
            await asyncio.sleep(interval)
            try:
                unloaded = await run_in_threadpool(manager.unload_if_idle, idle_unload_s)
            except Exception:
                log.exception("rawselect-ml: idle unload failed")
                continue
            if unloaded:
                log.info("rawselect-ml: idle for %.0fs, unloaded %s", idle_unload_s,
                         ", ".join(unloaded))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(idle_watchdog()) if idle_unload_s > 0 else None
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(title="rawselect-ml", version="0.1.0", lifespan=lifespan)
    app.state.runtime = rt

    def _is_oom(e: BaseException) -> bool:
        return type(e).__name__ == "OutOfMemoryError"            # torch.cuda.OutOfMemoryError

    def run_held(model_key: str, handler: InferenceHandler, fn: Callable[[Any], Any]) -> Any:
        """fn(model) with model_key resident and held; errors mapped to HTTP statuses. A CUDA
        OOM while other models are co-resident evicts them and retries once; otherwise (or if
        the retry runs out of memory too) everything is unloaded and the answer is 503."""
        try:
            with manager.use(model_key, handler.load) as model:
                return fn(model)
        except HTTPException:
            raise
        except Exception as e:
            if not _is_oom(e):
                raise HTTPException(500, f"{model_key} failed: {type(e).__name__}: {e}") from None
            if manager.evict_others(model_key) == 0:
                manager.unload_all()
                raise HTTPException(503, f"out of GPU memory in {model_key}: {e}") from None
            log.warning("rawselect-ml: OOM in %s while co-resident; evicted other models and "
                        "retrying once", model_key)
        # retry outside the except block: the first traceback (and the tensors its frames hold)
        # is released by now
        try:
            with manager.use(model_key, handler.load) as model:
                return fn(model)
        except HTTPException:
            raise
        except Exception as e2:
            if _is_oom(e2):
                manager.unload_all()
                raise HTTPException(503, f"out of GPU memory in {model_key}: {e2}") from None
            raise HTTPException(500, f"{model_key} failed: {type(e2).__name__}: {e2}") from None

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "active_model": manager.active_model, "device": manager.device}

    @app.get("/probe")
    def probe() -> dict[str, Any]:
        return {**probe_compute_environment(), "manager": manager.status(),
                "models": rt.model_keys(), "builtin_models": rt.builtin_model_keys()}

    @app.get("/status")
    def status() -> dict[str, Any]:
        return {**manager.status(), "resident_models": list(manager.resident_models),
                "models": rt.model_keys(), "builtin_models": rt.builtin_model_keys(),
                "residency_tier": residency_tier, "vram_total_gib": vram_total_gib,
                "idle_unload_s": settings.ml_idle_unload_s,
                "idle_seconds": manager.idle_seconds()}

    @app.post("/unload")
    def unload() -> dict[str, Any]:
        return {"unloaded": manager.unload_all(), **manager.status()}

    @app.post("/v1/decode-check")
    def decode_check(req: DecodeCheckRequest) -> dict[str, Any]:
        import torch
        t0 = time.perf_counter()
        imgs, backend = rt.decode(req)
        if imgs and imgs[0].is_cuda:
            torch.cuda.synchronize(imgs[0].device)
        t1 = time.perf_counter()
        luma = torch.tensor([0.299, 0.587, 0.114])
        items = []
        names = req.keys or [f"inline[{i}]" for i in range(len(req.jpeg_b64))]
        for name, im in zip(names, imgs, strict=True):
            h, w = int(im.shape[1]), int(im.shape[2])
            oh, ow = _fit_long_side(h, w, req.resize_long_side)
            small = lanczos4_resize_gpu(im, ow, oh)
            mean_rgb = small.mean(dim=(1, 2)).cpu()
            items.append({
                "key": name,
                "decoded_shape": [int(x) for x in im.shape],
                "resized_shape": [int(x) for x in small.shape],
                "mean_luminance": round(float((mean_rgb * luma).sum()) * 255.0, 3),
            })
        t2 = time.perf_counter()
        return {"backend": backend, "device": manager.device, "count": len(items),
                "decode_ms": round((t1 - t0) * 1000, 2), "resize_ms": round((t2 - t1) * 1000, 2),
                "items": items}

    @app.post("/v1/infer/{model_key}")
    def infer(model_key: str, req: InferRequest) -> dict[str, Any]:
        handler = rt.handler_for(model_key)
        if handler is None:
            raise HTTPException(404, f"no inference handler for {model_key!r}")
        t0 = time.perf_counter()

        def run(model: Any) -> dict[str, Any]:
            ctx = InferContext(device=manager.device, settings=settings, request=req,
                               _decode=rt.decode)
            return handler.infer(model, ctx)

        result = run_held(model_key, handler, run)
        return {"model_key": model_key, "device": manager.device,
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2), "result": result}

    @app.post("/v1/embed-text")
    def embed_text(req: EmbedTextRequest) -> dict[str, Any]:
        handler = rt.handler_for(req.model)
        if handler is None:
            raise HTTPException(404, f"no inference handler for {req.model!r}")
        if handler.embed_text is None:
            raise HTTPException(400, f"{req.model!r} does not embed text")
        embed = handler.embed_text
        vectors = run_held(req.model, handler, lambda model: embed(model, list(req.queries)))
        return {"model": req.model, "version": handler.version,
                "dim": len(vectors[0]) if vectors else 0, "vectors": vectors}

    return app
