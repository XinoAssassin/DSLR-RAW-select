"""Ingest: manual directory scan, (rel_dir, stem) grouping, EXIF and header-only previews."""
from __future__ import annotations

from .exiftool import (
    ExifToolError,
    ExifToolNotFound,
    ExifToolPool,
    ExifToolProcess,
    ExtractedExif,
    extract_af_point_norm,
    extract_exif_fallback,
    find_exiftool,
    parse_exif_datetime,
    parse_exiftool_json,
)
from .preview_extractor import (
    TONE_CAMERA_ARW,
    TONE_CAMERA_OTHER,
    TONE_LR_DNG,
    ExtractedPreview,
    classify_tone_family,
    extract_embedded_preview,
    extract_embedded_preview_decoded,
)
from .scanner import LogicalPhotoGroup, ScannedFile, scan_directory

__all__ = [
    "TONE_CAMERA_ARW",
    "TONE_CAMERA_OTHER",
    "TONE_LR_DNG",
    "ExifToolError",
    "ExifToolNotFound",
    "ExifToolPool",
    "ExifToolProcess",
    "ExtractedExif",
    "ExtractedPreview",
    "LogicalPhotoGroup",
    "ScannedFile",
    "classify_tone_family",
    "extract_af_point_norm",
    "extract_embedded_preview",
    "extract_embedded_preview_decoded",
    "extract_exif_fallback",
    "find_exiftool",
    "parse_exif_datetime",
    "parse_exiftool_json",
    "scan_directory",
]
