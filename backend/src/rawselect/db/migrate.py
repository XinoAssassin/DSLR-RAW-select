"""Versioned SQL migrations: schema/NNNN_name.sql, applied in order, one transaction each."""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import psycopg

log = logging.getLogger(__name__)

SCHEMA_DIR = Path(__file__).resolve().parent / "schema"

_NAME_RE = re.compile(r"^(\d{4})_[a-z0-9_]+$")
_LOCK_KEY = 0x72617773656C   # b"rawsel": serialises server and worker migrating at startup
_CREATE_MIGRATIONS_TABLE = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    "version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
)


def discover_migrations(schema_dir: Path | None = None) -> list[tuple[str, Path]]:
    """(version, path) of every schema/*.sql, sorted. The version is the file stem
    ('0001_init'); the 4-digit prefix must be unique."""
    found = sorted((p.stem, p) for p in (schema_dir or SCHEMA_DIR).glob("*.sql"))
    seen: dict[str, str] = {}
    for version, _ in found:
        m = _NAME_RE.match(version)
        if m is None:
            raise ValueError(f"migration file name must look like 0001_name.sql: {version!r}")
        if m.group(1) in seen:
            raise ValueError(f"duplicate migration number: {seen[m.group(1)]!r} and {version!r}")
        seen[m.group(1)] = version
    return found


def _first(row: Any) -> Any:
    """First column of a row, whatever the connection's row factory is."""
    return next(iter(row.values())) if isinstance(row, Mapping) else row[0]


def apply_migrations(conn: psycopg.Connection[Any], schema_dir: Path | None = None) -> list[str]:
    """Apply the pending migrations and return their versions; [] when up to date.

    Pass an idle connection. Each migration and its schema_migrations row commit together,
    so a failing file leaves the earlier ones applied and itself not at all. An advisory lock
    makes concurrent callers wait and then find nothing left to do."""
    migrations = discover_migrations(schema_dir)
    applied: list[str] = []
    with conn.cursor() as cur:
        with conn.transaction():
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_KEY,))
            cur.execute(_CREATE_MIGRATIONS_TABLE)
            cur.execute("SELECT version FROM schema_migrations")
            done = {_first(r) for r in cur.fetchall()}
        for version, path in migrations:
            if version in done:
                continue
            with conn.transaction():
                cur.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_KEY,))
                cur.execute("SELECT 1 FROM schema_migrations WHERE version = %s", (version,))
                if cur.fetchone() is None:   # nobody applied it while we waited for the lock
                    # no parameters -> simple query protocol, which takes a multi-statement file
                    cur.execute(path.read_text(encoding="utf-8"))
                    cur.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
                    applied.append(version)
                    log.info("applied migration %s", version)
    return applied


def migrate_database(db_url: str) -> list[str]:
    """Apply the pending migrations over a dedicated connection. Run this before
    `create_pool`, so every pooled connection finds the pgvector types to register."""
    with psycopg.connect(db_url, autocommit=True) as conn:
        return apply_migrations(conn)
