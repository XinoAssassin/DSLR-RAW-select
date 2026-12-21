"""Shared foundation: settings, hardware detection, UTF-8 logging, path keys, enums, orientation,
ICC and colour."""
from __future__ import annotations

from .colorspace import adobergb_to_srgb_bgr, adobergb_to_srgb_rgb, detect_raw_colorspace
from .config import Settings, get_settings
from .hardware import (
    WorkerHardwareProfile,
    advise_dontneed_fd,
    detect_available_memory_gib,
    detect_effective_cpus,
    evict_path_page_cache,
    recommend_worker_profile,
    resolve_worker_profile,
    trim_process_memory,
)
from .icc import (
    adobe_rgb_icc,
    display_p3_icc,
    icc_for,
    inject_jpeg_icc,
    inject_jpeg_icc_bytes,
    srgb_icc,
)
from .log import configure_console_utf8, setup_logging
from .orientation import exif_to_flip, rotate_chw_tensor, rotate_ndarray
from .paths import (
    infer_shoot_name,
    is_inside_trash,
    normalize_rel_dir,
    sha256_bytes,
    sharded_cache_relpath,
    split_logical_key,
)
from .types import (
    COMPANION_IMAGE_EXTS,
    DNG_EXTS,
    IGNORED_VIDEO_EXTS,
    RAW_NATIVE_EXTS,
    CullTier,
    FileKind,
    PreviewColorSpace,
    PreviewSourceKind,
    StageStatus,
)

__all__ = [
    "COMPANION_IMAGE_EXTS",
    "DNG_EXTS",
    "IGNORED_VIDEO_EXTS",
    "RAW_NATIVE_EXTS",
    "CullTier",
    "FileKind",
    "PreviewColorSpace",
    "PreviewSourceKind",
    "Settings",
    "StageStatus",
    "WorkerHardwareProfile",
    "adobe_rgb_icc",
    "adobergb_to_srgb_bgr",
    "adobergb_to_srgb_rgb",
    "advise_dontneed_fd",
    "configure_console_utf8",
    "detect_available_memory_gib",
    "detect_effective_cpus",
    "detect_raw_colorspace",
    "display_p3_icc",
    "evict_path_page_cache",
    "exif_to_flip",
    "get_settings",
    "icc_for",
    "infer_shoot_name",
    "inject_jpeg_icc",
    "inject_jpeg_icc_bytes",
    "is_inside_trash",
    "normalize_rel_dir",
    "recommend_worker_profile",
    "resolve_worker_profile",
    "rotate_chw_tensor",
    "rotate_ndarray",
    "setup_logging",
    "sha256_bytes",
    "sharded_cache_relpath",
    "split_logical_key",
    "srgb_icc",
    "trim_process_memory",
]
