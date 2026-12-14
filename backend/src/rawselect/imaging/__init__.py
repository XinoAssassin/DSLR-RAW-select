"""Pixels: LibRaw half decode, 1:1 focus crops and the three-tier preview cache."""
from __future__ import annotations

from .cache_builder import (
    DISPLAY_MAX_LONG_SIDE,
    DISPLAY_MIN_EMBEDDED_LONG_SIDE,
    MODEL_MIN_EMBEDDED_LONG_SIDE,
    BuiltPreviewArtifacts,
    build_model_preview_from_embedded,
    build_three_tier_previews,
    prepare_model_srgb_bgr,
    store_focus_crop,
    store_model_preview_bgr,
)
from .raw_decoder import (
    DIAG_LIBRAW_HALF,
    DIAG_LINEAR_DNG_SCALED_HALF,
    HALF_RENDER_LONG_SIDE,
    DecodedHalf,
    RawCorruptError,
    RawDecodeError,
    RawUnsupportedError,
    crop_focus_patch_1to1,
    decode_raw_half,
    render_preview_from_half,
)

__all__ = [
    "DIAG_LIBRAW_HALF",
    "DIAG_LINEAR_DNG_SCALED_HALF",
    "DISPLAY_MAX_LONG_SIDE",
    "DISPLAY_MIN_EMBEDDED_LONG_SIDE",
    "HALF_RENDER_LONG_SIDE",
    "MODEL_MIN_EMBEDDED_LONG_SIDE",
    "BuiltPreviewArtifacts",
    "DecodedHalf",
    "RawCorruptError",
    "RawDecodeError",
    "RawUnsupportedError",
    "build_model_preview_from_embedded",
    "build_three_tier_previews",
    "crop_focus_patch_1to1",
    "decode_raw_half",
    "prepare_model_srgb_bgr",
    "render_preview_from_half",
    "store_focus_crop",
    "store_model_preview_bgr",
]
