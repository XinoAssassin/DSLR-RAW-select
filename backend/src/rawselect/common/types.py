"""Shared enums and constants: the contract between db, ingest, imaging, pipeline, ml_service,
worker and server. Enum values are what the database stores, so never rename a value."""
from __future__ import annotations

from enum import StrEnum


class FileKind(StrEnum):
    RAW_NATIVE = "raw_native"
    DNG = "dng_lr_or_native"
    COMPANION_NON_RAW = "companion_non_raw"


class PreviewColorSpace(StrEnum):
    ADOBE_RGB = "adobe_rgb"
    SRGB = "srgb"


class PreviewSourceKind(StrEnum):
    RAW_NATIVE = "raw_native"          # ARW etc. embedded preview (1616x1080 on the A7R3)
    DNG_EMBEDDED = "dng_embedded"      # Lightroom DNG preview (1024x683, biased IQA scores)
    HALF_RENDERED = "half_rendered"    # rendered from a LibRaw half_size decode


class StageStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    SKIPPED = "skipped"


class CullTier(StrEnum):
    KEEP = "keep"
    REJECT_HARD = "reject_hard"
    REJECT_DUP = "reject_dup"
    REVIEW_SUSPECT = "review_suspect"


# lower-case extensions without the dot
RAW_NATIVE_EXTS = frozenset({"arw", "nef", "rw2", "cr2", "cr3", "raf", "orf", "pef"})
DNG_EXTS = frozenset({"dng"})
COMPANION_IMAGE_EXTS = frozenset({"jpg", "jpeg", "hif", "heic", "heif"})
IGNORED_VIDEO_EXTS = frozenset({"mov", "mp4", "avi", "mkv", "mts"})
