"""Ingest: manual directory scan, (rel_dir, stem) grouping, EXIF and header-only previews."""
from __future__ import annotations

from .exiftool import (
    ExifToolError,
    ExifToolNotFound,
    ExifToolPool,
    ExifToolProcess,
    ExtractedExif,
    extract_exif_fallback,
    find_exiftool,
    parse_exif_datetime,
    parse_exiftool_json,
)
from .preview_extractor import ExtractedPreview, extract_embedded_preview
from .scanner import LogicalPhotoGroup, ScannedFile, scan_directory

__all__ = [
    "ExifToolError",
    "ExifToolNotFound",
    "ExifToolPool",
    "ExifToolProcess",
    "ExtractedExif",
    "ExtractedPreview",
    "LogicalPhotoGroup",
    "ScannedFile",
    "extract_embedded_preview",
    "extract_exif_fallback",
    "find_exiftool",
    "parse_exif_datetime",
    "parse_exiftool_json",
    "scan_directory",
]
