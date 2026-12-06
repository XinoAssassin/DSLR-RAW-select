"""rawselect-ml: stateless GPU inference service, its residency manager and its client."""
from __future__ import annotations

from .app import (
    DecodeCheckRequest,
    InferContext,
    InferenceHandler,
    InferRequest,
    MlRuntime,
    create_ml_app,
    register_inference_handler,
    unregister_inference_handler,
)
from .client import MlServiceClient, MlServiceError
from .gpu_manager import (
    BACKEND_CPU,
    BACKEND_NVJPEG,
    GpuModelManager,
    JpegDecodeError,
    cap_long_side_for_iqa,
    decode_jpegs_gpu,
    lanczos4_resize_gpu,
    probe_compute_environment,
)

__all__ = [
    "BACKEND_CPU",
    "BACKEND_NVJPEG",
    "DecodeCheckRequest",
    "GpuModelManager",
    "InferContext",
    "InferRequest",
    "InferenceHandler",
    "JpegDecodeError",
    "MlRuntime",
    "MlServiceClient",
    "MlServiceError",
    "cap_long_side_for_iqa",
    "create_ml_app",
    "decode_jpegs_gpu",
    "lanczos4_resize_gpu",
    "probe_compute_environment",
    "register_inference_handler",
    "unregister_inference_handler",
]
