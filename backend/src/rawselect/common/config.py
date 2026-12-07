"""Service settings, read from RAWSELECT_* environment variables."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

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
    exiftool_pool_size: int = 2
    raw_decode_workers: int = 4
    gpu_memory_fraction: float = 0.80
    iqa_max_long_side: int = 1024     # transformer IQA on 8K inputs tried to allocate 39 GB
    prefer_nvjpeg: bool = True
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings; tests call get_settings.cache_clear() after changing the env."""
    return Settings()
