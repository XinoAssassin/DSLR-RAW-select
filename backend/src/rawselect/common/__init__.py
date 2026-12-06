"""Shared foundation: settings, UTF-8 logging, path keys, enums, orientation, ICC and colour."""
from __future__ import annotations

from .colorspace import adobergb_to_srgb_bgr, adobergb_to_srgb_rgb, detect_raw_colorspace
from .config import Settings, get_settings
from .icc import adobe_rgb_icc, icc_for, inject_jpeg_icc, srgb_icc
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
    "adobe_rgb_icc",
    "adobergb_to_srgb_bgr",
    "adobergb_to_srgb_rgb",
    "configure_console_utf8",
    "detect_raw_colorspace",
    "exif_to_flip",
    "get_settings",
    "icc_for",
    "infer_shoot_name",
    "inject_jpeg_icc",
    "is_inside_trash",
    "normalize_rel_dir",
    "rotate_chw_tensor",
    "rotate_ndarray",
    "setup_logging",
    "sha256_bytes",
    "sharded_cache_relpath",
    "split_logical_key",
    "srgb_icc",
]
