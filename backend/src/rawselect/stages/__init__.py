"""Business stages. Everything here is CPU-only and never imports torch, so it runs in the
plain rawselect-worker processes; GPU models live behind ml_service."""
from __future__ import annotations

from .cull_engine import (
    CullFrameDecision,
    CullFrameInput,
    build_scenes,
    cull_shoot,
    same_face,
    scene_category,
)
from .face_and_classical import (
    DetectedFaceDiagnostic,
    HalfDiagnosticResult,
    PreviewExposureResult,
    analyze_half_diagnostic,
    analyze_preview_exposure,
    find_model_file,
    safe_shutter_ratio,
    spectral_anisotropy,
)

__all__ = [
    "CullFrameDecision",
    "CullFrameInput",
    "DetectedFaceDiagnostic",
    "HalfDiagnosticResult",
    "PreviewExposureResult",
    "analyze_half_diagnostic",
    "analyze_preview_exposure",
    "build_scenes",
    "cull_shoot",
    "find_model_file",
    "safe_shutter_ratio",
    "same_face",
    "scene_category",
    "spectral_anisotropy",
]
