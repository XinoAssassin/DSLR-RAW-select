"""Service settings, read from RAWSELECT_* environment variables."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAWSELECT_", extra="ignore")

    db_url: str = "postgresql://rawselect:rawselect@localhost:5432/rawselect"
    valkey_url: str = "redis://localhost:6379/0"
    ml_service_url: str = "http://localhost:8001"
    media_root: Path = Path("/media/dslr")
    thumbs_dir: Path = Path("/cache/thumbs")
    previews_dir: Path = Path("/cache/previews")
    models_dir: Path = Path("/cache/models")
    trash_dirname: str = "_trash"
    web_dist_dir: Path | None = None  # the built web SPA (web/dist); None = M0 control page
    # batch Ultra HDR exports go to <hdr_export_dir>/<shoot>/<stem>_hdr.jpg; None = download
    # only. Must lie outside media_root: the library is never written to.
    hdr_export_dir: Path | None = None
    # worker concurrency: 0 = auto-tune to the host / cgroup CPUs and RAM (common.hardware),
    # > 0 = explicit override
    exiftool_pool_size: int = 0
    raw_decode_workers: int = 0
    prefetch_queue: int = 0           # RAW files read ahead of the half-decode pool
    gpu_memory_fraction: float = 0.80
    # rawselect-ml model residency: auto (by GPU VRAM) | single | wide_co_resident | all_resident
    ml_residency_mode: str = "auto"
    # idle resource release (0 disables): worker tears down decode/ExifTool pools and trims RAM;
    # ml unloads resident GPU models and releases CUDA cache / host RAM
    worker_idle_release_s: float = 60.0
    ml_idle_unload_s: float = 300.0
    iqa_max_long_side: int = 1024     # transformer IQA on 8K inputs tried to allocate 39 GB
    prefer_nvjpeg: bool = True
    log_level: str = "INFO"

    @field_validator("hdr_export_dir", mode="before")
    @classmethod
    def _blank_path_is_none(cls, v: object) -> object:
        """RAWSELECT_HDR_EXPORT_DIR= (set but empty) means unset, not the working directory."""
        return None if isinstance(v, str) and not v.strip() else v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings; tests call get_settings.cache_clear() after changing the env."""
    return Settings()
