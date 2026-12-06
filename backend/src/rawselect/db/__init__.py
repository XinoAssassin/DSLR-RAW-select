"""PostgreSQL 17 + pgvector layer: pool, versioned migrations, repositories and the pure
ARW -> DNG reconciliation plan (docs/architecture.md §5)."""
from __future__ import annotations

from .migrate import SCHEMA_DIR, apply_migrations, discover_migrations, migrate_database
from .pool import create_pool
from .repos import (
    LR_ACTION_REJECT_FLAG,
    EmbeddingBackendMismatchError,
    JobRepository,
    JobRow,
    JobStatus,
    LogicalPhotoReconcilePlan,
    LrSyncRepository,
    PhotoRepository,
    PhotoRow,
    ScannedFileRecord,
    StageRepository,
    StageStateRow,
    check_embed_backend,
    choose_lr_sync_rel_path,
    choose_pixel_file,
    embed_backend_key,
    halfvec_literal,
    parse_halfvec,
    plan_photo_reconciliation,
)

__all__ = [
    "LR_ACTION_REJECT_FLAG",
    "SCHEMA_DIR",
    "EmbeddingBackendMismatchError",
    "JobRepository",
    "JobRow",
    "JobStatus",
    "LogicalPhotoReconcilePlan",
    "LrSyncRepository",
    "PhotoRepository",
    "PhotoRow",
    "ScannedFileRecord",
    "StageRepository",
    "StageStateRow",
    "apply_migrations",
    "check_embed_backend",
    "choose_lr_sync_rel_path",
    "choose_pixel_file",
    "create_pool",
    "discover_migrations",
    "embed_backend_key",
    "halfvec_literal",
    "migrate_database",
    "parse_halfvec",
    "plan_photo_reconciliation",
]
