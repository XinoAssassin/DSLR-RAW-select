"""GPU residency and imaging primitives for rawselect-ml (docs/architecture.md §4).

Guardrails carried over from tools/ and HANDOVER.md §1 / §8.12:
- models that cannot coexist are freed before the next loads; which ones may coexist is a
  residency tier picked from total VRAM (select_ml_residency_policy: one at a time under
  6 GiB, the wide pair from 6 GiB, everything from 7.5 GiB, which an 8 GB RTX 3060 Ti
  reports as 7.65 GiB);
- a per-process VRAM cap, so a mistake raises instead of spilling into system RAM;
- transformer IQA inputs capped at 1024 px long side (MUSIQ on 8K tried to allocate 39 GB);
- nvJPEG pixels differ from libjpeg-turbo (0.19 levels mean, max 41 at chroma edges), so every
  decode reports which path made it and callers must never mix the two in one index.

torch is imported lazily so `probe_compute_environment` still reports on a box without it.
"""
from __future__ import annotations

import gc
import math
import os
import platform
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from rawselect.common import rotate_chw_tensor

if TYPE_CHECKING:
    import torch

BACKEND_NVJPEG = "cuda_nvjpeg"
BACKEND_CPU = "cpu_cv2"
_ALLOC_CONF = "expandable_segments:True"


class JpegDecodeError(ValueError):
    def __init__(self, indices: list[int]) -> None:
        super().__init__(f"undecodable JPEG at index {indices}")
        self.indices = indices


# ---------------------------------------------------------------------------
# environment probe
# ---------------------------------------------------------------------------

def _nvjpeg_self_test() -> tuple[bool, str | None]:
    """Encode a 16x16 RGB image on the CPU and decode it with nvJPEG."""
    try:
        import cv2
        import torch
        from torchvision.io import ImageReadMode, decode_jpeg
        if not torch.cuda.is_available():
            return False, "cuda not available"
        img = np.zeros((16, 16, 3), np.uint8)
        img[:, :8] = (0, 0, 255)                     # BGR: red left half
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return False, "cv2.imencode failed"
        data = torch.frombuffer(bytearray(buf.tobytes()), dtype=torch.uint8)
        out = decode_jpeg(data, device="cuda", mode=ImageReadMode.RGB)
        if tuple(out.shape) != (3, 16, 16) or out.device.type != "cuda":
            return False, f"unexpected output {tuple(out.shape)} on {out.device}"
        if int(out[0, :, :4].float().mean()) < 200:
            return False, "decoded pixels are wrong"
        return True, None
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def probe_compute_environment() -> dict[str, Any]:
    """Everything worth knowing before trusting this box with inference. Never raises."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }
    try:
        import cv2
        build = cv2.getBuildInformation()
        info["opencv"] = {
            "version": cv2.__version__,
            "cpu_features": cv2.getCPUFeaturesLine(),
            "build_cpu": [ln.strip() for ln in build.splitlines()
                          if ln.strip().startswith(("Baseline", "Dispatched code generation",
                                                    "requested", "required"))],
        }
    except Exception as e:
        info["opencv"] = {"error": f"{type(e).__name__}: {e}"}

    info.update(torch=None, cuda_available=False, cuda_version=None, device_name=None,
                device_capability=None, vram_total_mib=None, arch_list=[],
                sm_86_supported=False, sm_120_supported=False, device_arch_supported=None)
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            arch = list(torch.cuda.get_arch_list())
            major, minor = torch.cuda.get_device_capability(0)
            sm = f"sm_{major}{minor}"
            info.update(
                device_name=torch.cuda.get_device_name(0),
                device_capability=sm,
                vram_total_mib=int(torch.cuda.get_device_properties(0).total_memory // 2**20),
                arch_list=arch,
                sm_86_supported="sm_86" in arch,        # RTX 3060 Ti (rawselect-ml on the NAS)
                sm_120_supported="sm_120" in arch,      # RTX 5080 (Blackwell workstation)
                device_arch_supported=sm in arch)
    except Exception as e:
        info["torch_error"] = f"{type(e).__name__}: {e}"

    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except Exception:
        info["torchvision"] = None
    info["nvjpeg_available"], info["nvjpeg_error"] = _nvjpeg_self_test()

    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
        info["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception as e:
        info["onnxruntime"] = None
        info["onnxruntime_providers"] = []
        info["onnxruntime_error"] = f"{type(e).__name__}: {e}"
    return info


# ---------------------------------------------------------------------------
# model residency
# ---------------------------------------------------------------------------

def _trim_process_memory() -> None:
    """Collect garbage and, on glibc, return freed heap pages to the OS so dropped CPU weights
    and host buffers leave the process RSS. Never raises."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _apply_alloc_conf() -> None:
    """Add expandable_segments to PYTORCH_CUDA_ALLOC_CONF. Only read when the CUDA caching
    allocator starts, so this must run before the first CUDA allocation in the process."""
    cur = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" not in cur:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = f"{cur},{_ALLOC_CONF}" if cur else _ALLOC_CONF


ML_RESIDENCY_MODES = ("auto", "single", "wide_co_resident", "all_resident")
# dinov2_s (~99 MiB) + siglip2_b16 (~748 MiB): ~838 MiB reserved together
WIDE_CO_RESIDENT_GROUP = frozenset({"dinov2_s", "siglip2_b16"})
# ... plus crop_blur_iqa (TOPIQ + ARNIQA + LIQE, peaks ~4.2 GiB)
ALL_RESIDENT_GROUP = frozenset({"dinov2_s", "siglip2_b16", "crop_blur_iqa"})
_SINGLE_BELOW_GIB = 6.0             # below this not even the wide pair stays beside crop IQA
# all three: ~1.77 GiB of weights, ~4.8 GiB peak with activations on an RTX 3060 Ti (7.65 GiB),
# inside its 0.80 cap of 6.12 GiB, so 8 GB cards and up keep everything loaded
_ALL_RESIDENT_FROM_GIB = 7.5


def detect_gpu_vram_gib(device: str | None = None) -> float | None:
    """Total VRAM of `device` (default: the first CUDA device) in GiB, or None on the CPU or
    when CUDA is unavailable."""
    if device is not None and device.strip().lower() == "cpu":
        return None
    try:
        _apply_alloc_conf()             # this may initialise CUDA: before any allocation
        import torch
        if not torch.cuda.is_available():
            return None
        dev = torch.device(device or "cuda")
        if dev.type != "cuda":
            return None
        idx = 0 if dev.index is None else dev.index
        vram_gib = torch.cuda.get_device_properties(idx).total_memory / (2**30)
        return round(vram_gib, 2)
    except Exception:
        return None


def select_ml_residency_policy(vram_gib: float | None, mode: str = "auto",
                               ) -> tuple[str, tuple[frozenset[str], ...]]:
    """(tier, co_resident_groups for GpuModelManager). "auto" picks by total VRAM: under 6 GiB
    one model at a time (single), 6 to under 7.5 GiB the wide pair co-resident
    (wide_co_resident), from 7.5 GiB all three (all_resident; an 8 GB card reports ~7.65 GiB);
    unknown VRAM (CPU) gets the wide pair, which costs nothing in system RAM worth saving."""
    mode = mode.strip().lower()
    if mode not in ML_RESIDENCY_MODES:
        raise ValueError(f"unknown ml_residency_mode {mode!r}; expected one of "
                         f"{', '.join(ML_RESIDENCY_MODES)}")
    if mode == "auto":
        if vram_gib is None:
            mode = "wide_co_resident"
        elif vram_gib < _SINGLE_BELOW_GIB:
            mode = "single"
        elif vram_gib < _ALL_RESIDENT_FROM_GIB:
            mode = "wide_co_resident"
        else:
            mode = "all_resident"
    if mode == "single":
        return "single", ()
    if mode == "wide_co_resident":
        return "wide_co_resident", (WIDE_CO_RESIDENT_GROUP,)
    return "all_resident", (ALL_RESIDENT_GROUP,)


class GpuModelManager:
    """Manages GPU model residency. By default keeps at most one model resident, freeing the
    current model before loading the next. Optional `co_resident_groups` lets small models that
    fit comfortably together (e.g. dinov2_s 99 MiB + siglip2_b16 748 MiB) stay resident side by
    side while still evicting them before a heavy model like crop_blur_iqa loads."""

    def __init__(self, memory_fraction: float = 0.80, device: str | None = None, *,
                 co_resident_groups: Sequence[Collection[str]] = ()) -> None:
        if not 0.0 < memory_fraction <= 1.0:
            raise ValueError(f"memory_fraction must be in (0, 1], got {memory_fraction}")
        _apply_alloc_conf()
        self.memory_fraction = memory_fraction
        self._requested_device = device
        self._device: str | None = None
        self._lock = threading.RLock()
        self._models: dict[str, Any] = {}
        self._model_key: str | None = None
        self._co_resident_groups: tuple[frozenset[str], ...] = tuple(
            frozenset(g) for g in co_resident_groups if g)
        self.load_count = 0
        self.unload_count = 0
        self._last_used: float | None = None      # monotonic time a model was last held
        self._active_uses: int = 0

    @property
    def device(self) -> str:
        """'cuda:N' or 'cpu'; initialising CUDA (and the VRAM cap) on first use."""
        if self._device is not None:
            return self._device
        with self._lock:
            if self._device is None:
                self._device = self._init_device()
            return self._device

    def _init_device(self) -> str:
        import torch
        want = self._requested_device
        if want is None:
            want = "cuda" if torch.cuda.is_available() else "cpu"
        dev = torch.device(want)
        if dev.type != "cuda":
            return "cpu"
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {want!r} requested but CUDA is not available")
        index = 0 if dev.index is None else dev.index
        torch.cuda.set_per_process_memory_fraction(self.memory_fraction, index)
        return f"cuda:{index}"

    @property
    def active_model(self) -> str | None:
        return self._model_key

    @property
    def resident_models(self) -> tuple[str, ...]:
        return tuple(self._models)

    @property
    def co_resident_groups(self) -> tuple[frozenset[str], ...]:
        return self._co_resident_groups

    def _can_coexist(self, a: str, b: str) -> bool:
        return a == b or any(a in g and b in g for g in self._co_resident_groups)

    def acquire(self, model_key: str, loader: Callable[[str], Any]) -> Any:
        """The model for model_key, loading it with loader(device) if not already resident.
        Any resident models that cannot coexist with model_key are freed first."""
        with self._lock:
            if model_key in self._models:
                self._model_key = model_key
                self._last_used = time.monotonic()
                return self._models[model_key]
            evict = [k for k in self._models if not self._can_coexist(k, model_key)]
            if evict:
                self._release_keys(evict)
            model = loader(self.device)
            self._models[model_key] = model
            self._model_key = model_key
            self.load_count += 1
            self._last_used = time.monotonic()
            return model

    @contextmanager
    def use(self, model_key: str, loader: Callable[[str], Any]) -> Iterator[Any]:
        """acquire() and hold the lock until the block ends, so a concurrent request for another
        model waits instead of evicting a model that is still running."""
        with self._lock:
            model = self.acquire(model_key, loader)
            self._active_uses += 1
            self._last_used = time.monotonic()
            try:
                yield model
            finally:
                self._active_uses -= 1
                self._last_used = time.monotonic() if self._models else None

    def idle_seconds(self) -> float | None:
        """Seconds since a resident model was last held: 0.0 while one is in use, None when
        nothing is resident."""
        with self._lock:
            if not self._models or self._last_used is None:
                return None
            if self._active_uses > 0:
                return 0.0
            return round(max(0.0, time.monotonic() - self._last_used), 1)

    def unload_if_idle(self, idle_s: float) -> tuple[str, ...]:
        """Free every resident model once none has been held for idle_s seconds; returns the
        keys freed (empty if idle_s <= 0, nothing is resident or a model is in use)."""
        with self._lock:
            if (idle_s <= 0 or not self._models or self._active_uses > 0
                    or self._last_used is None):
                return ()
            if time.monotonic() - self._last_used < idle_s:
                return ()
            keys = tuple(self._models)
            self._release()
            return keys

    def evict_others(self, keep_key: str) -> int:
        """Free every resident model except keep_key (CUDA OOM retry); returns how many."""
        with self._lock:
            others = [k for k in self._models if k != keep_key]
            if others:
                self._release_keys(others)
            return len(others)

    def _release_keys(self, keys: Sequence[str]) -> str | None:
        prev_active = self._model_key
        removed = 0
        for k in list(keys):
            if k in self._models:
                del self._models[k]
                removed += 1
                self.unload_count += 1
        if not removed:
            return None
        if self._model_key not in self._models:
            self._model_key = next(reversed(self._models), None)
        if not self._models:
            self._last_used = None
        gc.collect()                    # collect freed tensors before CUDA releases their blocks
        if self._device is not None and self._device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
        _trim_process_memory()
        return prev_active

    def _release(self) -> str | None:
        return self._release_keys(list(self._models))

    def unload_all(self) -> str | None:
        """Free all resident models; returns the last active key (None if nothing was loaded)."""
        with self._lock:
            return self._release()

    def status(self) -> dict[str, Any]:
        alloc = reserved = None
        dev = self._device
        if dev is not None and dev.startswith("cuda"):
            import torch
            alloc = round(torch.cuda.memory_allocated(dev) / 2**20, 1)
            reserved = round(torch.cuda.memory_reserved(dev) / 2**20, 1)
        return {
            "active_model": self._model_key,
            "device": dev or "uninitialised",
            "memory_fraction": self.memory_fraction,
            "vram_allocated_mib": alloc,
            "vram_reserved_mib": reserved,
            "load_count": self.load_count,
            "unload_count": self.unload_count,
        }


# ---------------------------------------------------------------------------
# imaging primitives
# ---------------------------------------------------------------------------

def _cv2_decode_rgb(blob: bytes) -> np.ndarray | None:
    import cv2
    # nvJPEG ignores EXIF orientation; so must the CPU path, or the two disagree on rotation
    flags = cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION
    return cv2.imdecode(np.frombuffer(blob, np.uint8), flags)


def _decode_cpu(blobs: list[bytes], device: str) -> list[torch.Tensor]:
    import torch
    out, bad = [], []
    for i, b in enumerate(blobs):
        im = _cv2_decode_rgb(b)
        if im is None:
            bad.append(i)
            continue
        out.append(torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).contiguous())
    if bad:
        raise JpegDecodeError(bad)
    return [t.to(device) for t in out] if device != "cpu" else out


def _decode_nvjpeg(blobs: list[bytes], device: str) -> list[torch.Tensor] | None:
    """All blobs on nvJPEG, or None if it rejected any (the caller then redoes the batch on the
    CPU so one call never returns a mix of decoders)."""
    import torch
    from torchvision.io import ImageReadMode, decode_jpeg
    datas = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in blobs]
    try:
        return list(decode_jpeg(datas, device=device, mode=ImageReadMode.RGB))
    except Exception:
        pass
    out = []
    for d in datas:                                   # find out whether one file is the problem
        try:
            out.append(decode_jpeg(d, device=device, mode=ImageReadMode.RGB))
        except Exception:
            return None
    return out


def decode_jpegs_gpu(jpeg_blobs: list[bytes], flips: list[int] | None = None,
                     device: str = "cuda", prefer_nvjpeg: bool = True,
                     ) -> tuple[list[torch.Tensor], str]:
    """JPEG bytes -> (oriented uint8 RGB CHW tensors on `device`, backend tag).

    nvJPEG when the device is CUDA and prefer_nvjpeg is set, else cv2. If nvJPEG rejects any
    blob the whole batch is decoded by cv2, so the tag ("cuda_nvjpeg" | "cpu_cv2") is true for
    every returned tensor. flips are LibRaw sizes.flip values (previews carry no orientation).
    Raises JpegDecodeError when cv2 cannot decode a blob either."""
    import torch
    if flips is not None and len(flips) != len(jpeg_blobs):
        raise ValueError(f"{len(flips)} flips for {len(jpeg_blobs)} images")
    if not jpeg_blobs:
        return [], BACKEND_NVJPEG if prefer_nvjpeg and device.startswith("cuda") else BACKEND_CPU
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")
    imgs = None
    if dev.type == "cuda" and prefer_nvjpeg:
        imgs = _decode_nvjpeg(jpeg_blobs, str(dev))
    backend = BACKEND_NVJPEG
    if imgs is None:
        imgs, backend = _decode_cpu(jpeg_blobs, str(dev)), BACKEND_CPU
    if flips is not None:
        imgs = [rotate_chw_tensor(im, int(f or 0)).contiguous() if f else im
                for im, f in zip(imgs, flips, strict=True)]
    return imgs, backend


@lru_cache(maxsize=64)
def _lanczos4_matrix(n_in: int, n_out: int, device: str) -> torch.Tensor:
    """(n_out, n_in) weights of OpenCV's INTER_LANCZOS4: 8 taps around floor(src), the a=4 kernel
    NOT stretched on downscale (cv2 does not antialias), weights normalised, edge index clamped.
    Ported from tools/rawscreener.py, where it matched cv2.resize within 1 grey level."""
    import torch
    m = torch.zeros((n_out, n_in), dtype=torch.float64)
    scale = n_in / n_out
    for d in range(n_out):
        fx = (d + 0.5) * scale - 0.5
        sx = math.floor(fx)
        fx -= sx
        w = []
        for k in range(8):
            x = (k - 3) - fx
            w.append(1.0 if abs(x) < 1e-12 else
                     4 * math.sin(math.pi * x) * math.sin(math.pi * x / 4)
                     / (math.pi * math.pi * x * x))
        tot = sum(w)
        for k in range(8):
            m[d, min(max(sx - 3 + k, 0), n_in - 1)] += w[k] / tot
    return m.to(device=device, dtype=torch.float32)


def lanczos4_resize_gpu(chw_tensor: torch.Tensor, out_w: int, out_h: int) -> torch.Tensor:
    """uint8 [..., H, W] tensor -> float [..., out_h, out_w] in [0, 1], equal to
    cv2.resize(INTER_LANCZOS4) / 255 within one grey level. Two matmuls on the input's device."""
    import torch
    if out_w < 1 or out_h < 1:
        raise ValueError(f"bad output size {out_w}x{out_h}")
    ry = _lanczos4_matrix(int(chw_tensor.shape[-2]), int(out_h), str(chw_tensor.device))
    rx = _lanczos4_matrix(int(chw_tensor.shape[-1]), int(out_w), str(chw_tensor.device))
    x = torch.matmul(torch.matmul(ry, chw_tensor.float()), rx.T)
    return x.round_().clamp_(0, 255).div_(255.0)


def _capped_size(h: int, w: int, max_long_side: int) -> tuple[int, int] | None:
    """(new_h, new_w), or None when already within the cap. The long side becomes exactly
    max_long_side; the short side is truncated like tools/features.py did."""
    long_side = max(h, w)
    if long_side <= max_long_side:
        return None
    s = max_long_side / long_side
    if h >= w:
        return max_long_side, max(1, int(w * s))
    return max(1, int(h * s)), max_long_side


def cap_long_side_for_iqa(img_or_tensor: Any, max_long_side: int = 1024) -> Any:
    """Downscale so the long side is <= max_long_side (never upscale). Transformer IQA on an
    uncapped 8K image tried to allocate 39 GB.

    numpy HW / HWC -> cv2 INTER_AREA (as tools/), same dtype.
    torch [..., H, W] -> area interpolation on the tensor's device, same dtype."""
    if max_long_side < 1:
        raise ValueError("max_long_side must be >= 1")
    if isinstance(img_or_tensor, np.ndarray):
        import cv2
        h, w = img_or_tensor.shape[:2]
        size = _capped_size(h, w, max_long_side)
        if size is None:
            return img_or_tensor
        return cv2.resize(img_or_tensor, (size[1], size[0]), interpolation=cv2.INTER_AREA)

    import torch
    import torch.nn.functional as F
    t = img_or_tensor
    if not isinstance(t, torch.Tensor) or t.ndim < 2:
        raise TypeError(f"expected an ndarray or a [..., H, W] tensor, got {type(t).__name__}")
    h, w = int(t.shape[-2]), int(t.shape[-1])
    size = _capped_size(h, w, max_long_side)
    if size is None:
        return t
    lead = t.shape[:-2]
    x = t.reshape(-1, 1, h, w).float()
    y = F.interpolate(x, size=size, mode="area").reshape(*lead, *size)
    if t.dtype == torch.uint8:
        return y.round_().clamp_(0, 255).to(torch.uint8)
    return y.to(t.dtype)
