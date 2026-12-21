"""Unit tests for rawselect.db: the 0001 schema text, the migration runner on a fake connection,
the pure ARW -> DNG reconciliation plan and the embedding backend guard. No database needed;
one end-to-end test runs against a real PostgreSQL 17 + pgvector when RAWSELECT_TEST_DB_URL
is set."""
from __future__ import annotations

import os
import re
import uuid
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import psycopg
import pytest
from psycopg.rows import dict_row

import rawselect.db as db
from rawselect.common import (
    CullTier,
    FileKind,
    PreviewColorSpace,
    PreviewSourceKind,
    StageStatus,
)
from rawselect.db import (
    SCHEMA_DIR,
    EmbeddingBackendMismatchError,
    JobRepository,
    LrSyncRepository,
    PhotoRepository,
    ScannedFileRecord,
    StageRepository,
    StageStateRow,
    apply_migrations,
    check_embed_backend,
    create_pool,
    discover_migrations,
    embed_backend_key,
    halfvec_literal,
    parse_halfvec,
    plan_photo_reconciliation,
)
from rawselect.db.repos import AnalysisRepository

# ---------------------------------------------------------------------------
# 0001_init.sql
# ---------------------------------------------------------------------------

SQL_PATH = SCHEMA_DIR / "0001_init.sql"

FK = "BIGINT NOT NULL REFERENCES photos(id) ON DELETE CASCADE"
FK_PK = "BIGINT PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE"
TS = "TIMESTAMPTZ NOT NULL DEFAULT now()"
DP = "DOUBLE PRECISION"

EXPECTED_COLUMNS: dict[str, dict[str, str]] = {
    "schema_migrations": {"version": "TEXT PRIMARY KEY", "applied_at": TS},
    "photos": {
        "id": "BIGSERIAL PRIMARY KEY", "shoot": "TEXT NOT NULL", "rel_dir": "TEXT NOT NULL",
        "stem": "TEXT NOT NULL", "capture_time": "TIMESTAMPTZ", "capture_epoch": DP,
        "orient": "SMALLINT NOT NULL DEFAULT 0", "preview_cs": "TEXT",
        "preview_source_kind": "TEXT", "thumb_key": "TEXT", "preview_orig_key": "TEXT",
        "preview_srgb_key": "TEXT", "focus_crop_key": "TEXT", "focus_crop_box": "JSONB",
        "status": "TEXT NOT NULL DEFAULT 'discovered'",
        "in_trash": "BOOLEAN NOT NULL DEFAULT FALSE", "created_at": TS, "updated_at": TS,
    },
    "photo_files": {
        "id": "BIGSERIAL PRIMARY KEY", "photo_id": FK, "ext": "TEXT NOT NULL",
        "rel_path": "TEXT NOT NULL UNIQUE", "file_kind": "TEXT NOT NULL",
        "size_bytes": "BIGINT NOT NULL", "mtime_epoch": f"{DP} NOT NULL",
        "is_present": "BOOLEAN NOT NULL DEFAULT TRUE", "trash_orig_rel_path": "TEXT",
        "updated_at": TS,
    },
    "exif_meta": {
        "photo_id": FK_PK, "camera_make": "TEXT", "camera_model": "TEXT", "lens_model": "TEXT",
        "focal_length_mm": DP, "focal_35mm": DP, "shutter_s": DP, "f_number": DP, "iso": "INT",
        "exposure_bias": DP, "gps_lat": DP, "gps_lon": DP, "gps_alt": DP, "raw_width": "INT",
        "raw_height": "INT", "raw_tags": "JSONB NOT NULL DEFAULT '{}'::jsonb",
    },
    "stage_states": {
        "photo_id": FK, "stage": "TEXT NOT NULL", "version": "INT NOT NULL",
        "backend": "TEXT NOT NULL", "status": "TEXT NOT NULL", "duration_ms": "INT",
        "error": "TEXT", "updated_at": TS,
    },
    "embeddings": {
        "photo_id": FK, "model": "TEXT NOT NULL", "version": "TEXT NOT NULL",
        "backend": "TEXT NOT NULL", "dim": "INT NOT NULL", "vec": "halfvec NOT NULL",
        "created_at": TS,
    },
    "faces": {
        "id": "BIGSERIAL PRIMARY KEY", "photo_id": FK, "face_idx": "SMALLINT NOT NULL",
        "bbox_norm": "REAL[] NOT NULL", "det_score": "REAL NOT NULL",
        "width_ratio": "REAL NOT NULL", "eye_sharpness_max": "REAL", "eye_sharpness_min": "REAL",
        "face_sharpness": "REAL", "blink_score": "REAL", "ear_min": "REAL",
        "gaze_offcenter": "REAL", "head_yaw": "REAL", "head_pitch": "REAL",
        "thumb_gray": "BYTEA", "face_emb": "halfvec(512)",
    },
    "quality_metrics": {
        "photo_id": FK_PK,
        **dict.fromkeys((
            "mean_prev", "clip_hi_prev", "clip_lo_prev",
            "lapvar_half_global", "lapvar_tile_max", "lapvar_tile_med", "tile_max_cx",
            "tile_max_cy", "subject_mask_sharpness", "subject_bg_sharpness_ratio",
            "directional_anisotropy", "spectral_high_freq_ratio", "safe_shutter_ratio",
            "blur_model_score", "defocus_model_score", "tech_iqa_score", "aes_iqa_score"), DP),
        "extra": "JSONB NOT NULL DEFAULT '{}'::jsonb", "updated_at": TS,
    },
    "cull_results": {
        "photo_id": FK_PK, "scene_id": "TEXT", "scene_category": "TEXT",
        "category_manual": "BOOLEAN NOT NULL DEFAULT FALSE", "group_id": "TEXT",
        "tier": "TEXT NOT NULL DEFAULT 'keep'", "deletable": "BOOLEAN NOT NULL DEFAULT FALSE",
        "stars": "SMALLINT", "quality_pct": "REAL", "reasons": "TEXT[] NOT NULL DEFAULT '{}'",
        "updated_at": TS,
    },
    "marks": {
        "photo_id": FK_PK, "user_pick": "SMALLINT NOT NULL DEFAULT 0", "user_stars": "SMALLINT",
        "accepted_suggestion": "BOOLEAN NOT NULL DEFAULT FALSE", "updated_at": TS,
    },
    "lr_sync_queue": {
        "id": "BIGSERIAL PRIMARY KEY", "photo_id": FK, "target_rel_path": "TEXT NOT NULL",
        "action": "TEXT NOT NULL DEFAULT 'reject_flag'", "queued_at": TS,
        "synced_at": "TIMESTAMPTZ",
    },
    "jobs": {
        "id": "UUID PRIMARY KEY", "job_type": "TEXT NOT NULL", "target_dir": "TEXT",
        "status": "TEXT NOT NULL DEFAULT 'queued'", "stage_current": "TEXT",
        "done_count": "INT NOT NULL DEFAULT 0", "total_count": "INT NOT NULL DEFAULT 0",
        "error": "TEXT", "created_at": TS, "started_at": "TIMESTAMPTZ",
        "finished_at": "TIMESTAMPTZ",
    },
    "meta": {"k": "TEXT PRIMARY KEY", "v": "TEXT NOT NULL", "updated_at": TS},
}

# (table, columns, unique, where)
EXPECTED_INDEXES = {
    ("photos", "shoot", False, None),
    ("photos", "capture_epoch", False, None),
    ("photos", "status", False, None),
    ("photos", "in_trash", False, None),
    ("photo_files", "photo_id, is_present", False, None),
    ("photo_files", "file_kind, is_present", False, None),
    ("exif_meta", "camera_model", False, None),
    ("exif_meta", "gps_lat, gps_lon", False, "gps_lat IS NOT NULL"),
    ("stage_states", "stage, status, version", False, None),
    ("embeddings", "model, backend", False, None),
    ("cull_results", "scene_id", False, None),
    ("cull_results", "group_id", False, None),
    ("cull_results", "tier", False, None),
    ("cull_results", "deletable", False, None),
    ("lr_sync_queue", "photo_id, action", True, "synced_at IS NULL"),
    ("jobs", "status, created_at DESC", False, None),
}

_TABLE_RE = re.compile(r"^CREATE TABLE (?:IF NOT EXISTS )?(\w+) \((.*)\)$", re.S)
_INDEX_RE = re.compile(r"^CREATE (UNIQUE )?INDEX (\w+) ON (\w+) \((.+?)\)(?: WHERE (.+))?$")
_TABLE_LEVEL = ("CONSTRAINT", "UNIQUE", "PRIMARY KEY", "CHECK")


def _statements() -> list[str]:
    sql = re.sub(r"--[^\n]*", "", SQL_PATH.read_text(encoding="utf-8"))
    return [s.strip() for s in sql.split(";") if s.strip()]


def _tables() -> dict[str, list[str]]:
    """table -> its definition lines (columns and table-level constraints), comma-stripped."""
    out = {}
    for st in _statements():
        m = _TABLE_RE.match(st)
        if m:
            out[m.group(1)] = [" ".join(ln.split()).rstrip(",")
                               for ln in m.group(2).splitlines() if ln.strip()]
    return out


def _columns(lines: list[str]) -> dict[str, str]:
    return dict(ln.split(" ", 1) for ln in lines if not ln.startswith(_TABLE_LEVEL))


def test_schema_file_is_utf8_without_bom_and_only_creates():
    raw = SQL_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    raw.decode("utf-8")
    sts = _statements()
    assert sts[0] == "CREATE EXTENSION IF NOT EXISTS vector"
    assert sts[1] == "CREATE EXTENSION IF NOT EXISTS pg_trgm"
    for st in sts:
        assert st.startswith("CREATE "), st[:60]
        assert st.count("(") == st.count(")"), st[:60]
        assert st.count("'") % 2 == 0, st[:60]


def test_schema_has_no_transaction_control():
    # migrate.py wraps the file in one transaction; these would break or escape it
    sql = " ".join(_statements()).upper()
    for word in ("BEGIN", "COMMIT", "ROLLBACK", "CONCURRENTLY"):
        assert not re.search(rf"\b{word}\b", sql), word


def test_schema_defines_exactly_the_required_tables():
    assert set(_tables()) == set(EXPECTED_COLUMNS)


@pytest.mark.parametrize("table", sorted(EXPECTED_COLUMNS))
def test_schema_table_columns(table):
    assert _columns(_tables()[table]) == EXPECTED_COLUMNS[table]


def test_schema_logical_key_and_composite_keys():
    t = _tables()
    assert "UNIQUE (rel_dir, stem)" in t["photos"]
    assert "PRIMARY KEY (photo_id, stage)" in t["stage_states"]
    assert "PRIMARY KEY (photo_id, model)" in t["embeddings"]
    assert "UNIQUE (photo_id, face_idx)" in t["faces"]


def test_schema_halfvec_columns():
    t = _tables()
    assert _columns(t["embeddings"])["vec"] == "halfvec NOT NULL"
    assert _columns(t["faces"])["face_emb"] == "halfvec(512)"
    # no fp32 vector column anywhere: §4 wants halfvec throughout
    assert not re.search(r"\bvector\(", SQL_PATH.read_text(encoding="utf-8"))


def test_schema_every_child_table_cascades_from_photos():
    t = _tables()
    children = {name for name, lines in t.items()
                if any("REFERENCES photos(id) ON DELETE CASCADE" in ln for ln in lines)}
    assert children == set(EXPECTED_COLUMNS) - {"schema_migrations", "photos", "jobs", "meta"}
    sql = " ".join(_statements())
    assert sql.count("REFERENCES") == sql.count("REFERENCES photos(id) ON DELETE CASCADE") == 9


def test_schema_indexes():
    found = {}
    for st in _statements():
        m = _INDEX_RE.match(" ".join(st.split()))
        if m:
            found[m.group(2)] = (m.group(3), m.group(4), bool(m.group(1)), m.group(5))
    assert EXPECTED_INDEXES <= set(found.values())
    assert found["idx_lr_sync_pending"] == (
        "lr_sync_queue", "photo_id, action", True, "synced_at IS NULL")
    assert len(found) == len(set(found.values())), "two indexes on the same columns"
    n_index_statements = sum(" INDEX " in st for st in _statements())
    assert n_index_statements == len(found), "an index statement the test could not parse"


@pytest.mark.parametrize("column, enum", [
    ("file_kind", FileKind),
    ("preview_cs", PreviewColorSpace),
    ("preview_source_kind", PreviewSourceKind),
    ("status", StageStatus),
    ("tier", CullTier),
])
def test_schema_checks_match_the_shared_enums(column, enum):
    sql = " ".join(" ".join(_statements()).split())
    m = re.search(rf"CHECK \({column} IN \(([^)]*)\)\)", sql)
    assert m, f"no CHECK on {column}"
    assert {v.strip().strip("'") for v in m.group(1).split(",")} == {e.value for e in enum}


# ---------------------------------------------------------------------------
# migrations on a fake connection
# ---------------------------------------------------------------------------

class FakeMigrationDb:
    """Just enough of a psycopg connection for apply_migrations: a schema_migrations set,
    transactions that roll it back on error, and a log of what ran."""

    def __init__(self, applied=(), dict_rows=False, fail_on=None, applied_behind_lock=()):
        self.applied = set(applied)
        self.dict_rows = dict_rows
        self.fail_on = fail_on                          # body text that raises
        self.applied_behind_lock = set(applied_behind_lock)   # another process got there first
        self.log: list[tuple[str, tuple]] = []
        self.in_tx = False
        self.bodies_outside_tx = 0

    def cursor(self, **_kw):
        return _FakeMigrationCursor(self)

    def transaction(self):
        return _FakeTx(self)

    def ran(self, prefix: str) -> list[str]:
        return [sql for sql, _ in self.log if sql.startswith(prefix)]


class _FakeTx:
    def __init__(self, fake):
        self.fake = fake

    def __enter__(self):
        assert not self.fake.in_tx, "nested transaction"
        self.fake.in_tx = True
        self.snapshot = set(self.fake.applied)
        return self

    def __exit__(self, exc_type, *_):
        self.fake.in_tx = False
        if exc_type is not None:
            self.fake.applied = self.snapshot
        return False


class _FakeMigrationCursor:
    def __init__(self, fake):
        self.fake = fake
        self.rows: list = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def _row(self, value):
        return {"col": value} if self.fake.dict_rows else (value,)

    def execute(self, sql, params=None):
        fake = self.fake
        fake.log.append((sql, tuple(params or ())))
        self.rows = []
        if sql.startswith("SELECT version FROM schema_migrations"):
            self.rows = [self._row(v) for v in sorted(fake.applied)]
        elif sql.startswith("SELECT 1 FROM schema_migrations"):
            if params[0] in fake.applied | fake.applied_behind_lock:
                self.rows = [self._row(1)]
        elif sql.startswith("INSERT INTO schema_migrations"):
            assert fake.in_tx
            fake.applied.add(params[0])
        elif sql.startswith(("SELECT pg_advisory_xact_lock", "CREATE TABLE IF NOT EXISTS")):
            assert fake.in_tx
        else:                                           # a migration file body
            if not fake.in_tx:
                fake.bodies_outside_tx += 1
            assert params is None, "a multi-statement file must go out without parameters"
            if fake.fail_on is not None and fake.fail_on in sql:
                raise psycopg.errors.SyntaxError("boom")

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


@pytest.fixture
def three_migrations(tmp_path):
    for name in ("0002_second", "0010_tenth", "0001_first"):
        (tmp_path / f"{name}.sql").write_text(f"CREATE TABLE t_{name} (id INT);",
                                              encoding="utf-8")
    (tmp_path / "README.md").write_text("not a migration", encoding="utf-8")
    return tmp_path


def test_discover_migrations_real_schema_dir():
    found = discover_migrations()
    assert found[0] == ("0001_init", SQL_PATH)
    assert [v for v, _ in found] == sorted(v for v, _ in found)


def test_migration_0004_capture_wall_time_is_discovered_and_well_formed():
    found = dict(discover_migrations())
    assert "0004_capture_wall_time" in found
    assert list(found)[:4] == [
        "0001_init",
        "0002_three_track_sources",
        "0003_hdr_recipes",
        "0004_capture_wall_time",
    ]
    raw = found["0004_capture_wall_time"].read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    sql = raw.decode("utf-8")
    code = " ".join(ln.split("--", 1)[0] for ln in sql.splitlines()).upper()
    for word in ("BEGIN", "COMMIT", "ROLLBACK", "CONCURRENTLY"):
        assert not re.search(rf"\b{word}\b", code), word
    assert "ALTER TABLE PHOTOS ADD COLUMN IF NOT EXISTS CAPTURE_WALL_TIME TEXT" in " ".join(
        code.split()
    )


def test_migration_0005_embeddings_hnsw_is_discovered_and_well_formed():
    found = dict(discover_migrations())
    assert "0005_embeddings_hnsw" in found
    assert list(found)[:5] == [
        "0001_init",
        "0002_three_track_sources",
        "0003_hdr_recipes",
        "0004_capture_wall_time",
        "0005_embeddings_hnsw",
    ]
    raw = found["0005_embeddings_hnsw"].read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    sql = raw.decode("utf-8")
    code = " ".join(ln.split("--", 1)[0] for ln in sql.splitlines())
    upper = code.upper()
    for word in ("BEGIN", "COMMIT", "ROLLBACK", "CONCURRENTLY"):
        assert not re.search(rf"\b{word}\b", upper), word
    normalized = " ".join(code.split())
    assert "CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw_siglip2_b16" in normalized
    assert "ON embeddings USING hnsw ((vec::halfvec(768)) halfvec_cosine_ops)" in normalized
    assert "WHERE model = 'siglip2_b16' AND dim = 768" in normalized


def test_discover_migrations_sorted_by_number(three_migrations):
    found = discover_migrations(three_migrations)
    assert [v for v, _ in found] == ["0001_first", "0002_second", "0010_tenth"]
    assert all(p == three_migrations / f"{v}.sql" for v, p in found)


@pytest.mark.parametrize("bad", ["init.sql", "1_init.sql", "0001-init.sql", "0001_Init.sql"])
def test_discover_migrations_rejects_bad_names(tmp_path, bad):
    (tmp_path / bad).write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(ValueError, match="0001_name.sql"):
        discover_migrations(tmp_path)


def test_discover_migrations_rejects_duplicate_numbers(tmp_path):
    for name in ("0001_a.sql", "0001_b.sql"):
        (tmp_path / name).write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate migration number"):
        discover_migrations(tmp_path)


@pytest.mark.parametrize("dict_rows", [False, True])
def test_apply_migrations_runs_pending_in_order_then_is_idempotent(three_migrations, dict_rows):
    fake = FakeMigrationDb(dict_rows=dict_rows)
    assert apply_migrations(fake, three_migrations) == ["0001_first", "0002_second", "0010_tenth"]
    assert fake.ran("CREATE TABLE t_") == [
        "CREATE TABLE t_0001_first (id INT);", "CREATE TABLE t_0002_second (id INT);",
        "CREATE TABLE t_0010_tenth (id INT);"]
    assert fake.bodies_outside_tx == 0
    assert fake.applied == {"0001_first", "0002_second", "0010_tenth"}
    assert fake.ran("CREATE TABLE IF NOT EXISTS schema_migrations")
    assert fake.ran("SELECT pg_advisory_xact_lock")

    fake.log.clear()
    assert apply_migrations(fake, three_migrations) == []
    assert fake.ran("CREATE TABLE t_") == []
    assert fake.ran("INSERT INTO schema_migrations") == []


def test_apply_migrations_only_runs_what_is_missing(three_migrations):
    fake = FakeMigrationDb(applied={"0001_first"})
    assert apply_migrations(fake, three_migrations) == ["0002_second", "0010_tenth"]
    assert len(fake.ran("CREATE TABLE t_")) == 2


def test_apply_migrations_failure_keeps_earlier_ones_and_rolls_back_itself(three_migrations):
    fake = FakeMigrationDb(fail_on="t_0002_second")
    with pytest.raises(psycopg.errors.SyntaxError):
        apply_migrations(fake, three_migrations)
    assert fake.applied == {"0001_first"}
    assert not fake.ran("CREATE TABLE t_0010")
    # fixed and rerun: picks up where it stopped
    fake.fail_on = None
    assert apply_migrations(fake, three_migrations) == ["0002_second", "0010_tenth"]


def test_apply_migrations_skips_a_version_applied_while_waiting_for_the_lock(three_migrations):
    fake = FakeMigrationDb(applied_behind_lock={"0001_first", "0002_second", "0010_tenth"})
    assert apply_migrations(fake, three_migrations) == []
    assert fake.ran("CREATE TABLE t_") == []


def test_apply_migrations_sends_the_real_schema_file_verbatim():
    fake = FakeMigrationDb()
    applied = apply_migrations(fake)
    assert applied[0] == "0001_init"
    assert SQL_PATH.read_text(encoding="utf-8") in [sql for sql, _ in fake.log]
    assert apply_migrations(fake) == []


# ---------------------------------------------------------------------------
# plan_photo_reconciliation: the ARW -> DNG lifecycle (docs/architecture.md §5.1)
# ---------------------------------------------------------------------------

REL_DIR, STEM = "2025/2025-05-17", "_NJS0001"
_KINDS = {"ARW": FileKind.RAW_NATIVE, "DNG": FileKind.DNG,
          "JPG": FileKind.COMPANION_NON_RAW, "HIF": FileKind.COMPANION_NON_RAW}


def scanned(ext: str, size: int = 82_000_000, mtime: float = 1_747_450_000.5,
            stem: str = STEM, rel_dir: str = REL_DIR) -> ScannedFileRecord:
    return ScannedFileRecord(rel_dir=rel_dir, stem=stem, ext=ext.lower(),
                             rel_path=f"{rel_dir}/{stem}.{ext}", file_kind=_KINDS[ext.upper()],
                             size_bytes=size, mtime_epoch=mtime)


ARW, DNG, JPG, HIF = scanned("ARW"), scanned("DNG", size=41_000_000), scanned("JPG"), scanned("HIF")


def file_row(f: ScannedFileRecord, *, is_present: bool = True, photo_id: int = 7, **extra) -> dict:
    return {"id": 100, "photo_id": photo_id, "ext": f.ext, "rel_path": f.rel_path,
            "file_kind": f.file_kind.value, "size_bytes": f.size_bytes,
            "mtime_epoch": f.mtime_epoch, "is_present": is_present,
            "trash_orig_rel_path": None, **extra}


def photo_row(preview_kind: str | None = None, **extra) -> dict:
    return {"id": 7, "shoot": "2025-05-17", "rel_dir": REL_DIR, "stem": STEM,
            "preview_source_kind": preview_kind,
            "preview_orig_key": "ab/cd/abcd.jpg" if preview_kind else None, **extra}


def test_case1_fresh_arw_ingest():
    plan = plan_photo_reconciliation(None, [], [ARW])
    assert (plan.rel_dir, plan.stem) == (REL_DIR, STEM)
    assert plan.photo_id is None and plan.creates_photo
    assert plan.new_files == (ARW,) and plan.changed_files == () and plan.missing_rel_paths == ()
    assert plan.preferred_pixel_file == ARW
    assert plan.preferred_lr_sync_rel_path == ARW.rel_path
    assert plan.should_regenerate_preview and plan.preview_regen_reason == "no_preview"
    assert not plan.has_redundant_arw_dng_pair and plan.companion_non_raw_files == ()
    assert plan.has_file_changes


def test_case2_arw_converted_to_dng_and_deleted_keeps_photo_and_preview():
    plan = plan_photo_reconciliation(photo_row("raw_native"), [file_row(ARW)], [DNG])
    assert plan.photo_id == 7 and not plan.creates_photo          # same logical photo
    assert plan.missing_rel_paths == (ARW.rel_path,)               # ARW -> is_present = FALSE
    assert plan.new_files == (DNG,)                                # DNG -> is_present = TRUE
    assert plan.present_files == (DNG,)
    assert plan.should_regenerate_preview is False                 # keep the 1616x1080 preview
    assert plan.preview_regen_reason is None
    assert plan.preferred_pixel_file == DNG
    assert plan.preferred_lr_sync_rel_path == DNG.rel_path
    assert not plan.has_redundant_arw_dng_pair


def test_case3_arw_and_dng_both_present():
    plan = plan_photo_reconciliation(photo_row("raw_native"), [file_row(ARW)], [ARW, DNG])
    assert plan.has_redundant_arw_dng_pair is True
    assert plan.preferred_pixel_file == ARW                        # pixels from the ARW
    assert plan.preferred_lr_sync_rel_path == DNG.rel_path         # Lightroom tracks the DNG
    assert plan.new_files == (DNG,) and plan.missing_rel_paths == ()
    assert plan.should_regenerate_preview is False
    # the same answer for a pair that is new to the database, in either scan order
    fresh = plan_photo_reconciliation(None, [], [DNG, ARW])
    assert fresh.has_redundant_arw_dng_pair and fresh.preferred_pixel_file == ARW
    assert fresh.preferred_lr_sync_rel_path == DNG.rel_path
    assert fresh.should_regenerate_preview


def test_case4_dng_only_then_arw_restored_upgrades_the_preview():
    first = plan_photo_reconciliation(None, [], [DNG])
    assert first.creates_photo and first.preferred_pixel_file == DNG
    assert first.should_regenerate_preview and first.preview_regen_reason == "no_preview"

    plan = plan_photo_reconciliation(photo_row("dng_embedded"), [file_row(DNG)], [ARW, DNG])
    assert plan.photo_id == 7 and plan.new_files == (ARW,)
    assert plan.should_regenerate_preview is True
    assert plan.preview_regen_reason == "raw_native_upgrade"
    assert plan.preferred_pixel_file == ARW
    assert plan.preferred_lr_sync_rel_path == DNG.rel_path


def test_case4_upgrade_is_still_due_on_the_next_scan_if_it_never_ran():
    # ARW already tracked, preview still dng_embedded: the worker died before regenerating
    plan = plan_photo_reconciliation(
        photo_row("dng_embedded"), [file_row(DNG), file_row(ARW)], [ARW, DNG])
    assert not plan.has_file_changes
    assert plan.should_regenerate_preview and plan.preview_regen_reason == "raw_native_upgrade"


def test_case5_arw_with_jpg_and_hif_companions():
    plan = plan_photo_reconciliation(None, [], [ARW, JPG, HIF])
    assert plan.companion_non_raw_files == (HIF, JPG)
    assert plan.preferred_pixel_file == ARW
    assert plan.preferred_lr_sync_rel_path == ARW.rel_path
    assert not plan.has_redundant_arw_dng_pair
    assert set(plan.new_files) == {ARW, JPG, HIF}


def test_companion_without_raw_is_nobodys_companion():
    plan = plan_photo_reconciliation(None, [], [JPG])
    assert plan.companion_non_raw_files == () and plan.preferred_pixel_file is None
    assert not plan.creates_photo and not plan.should_regenerate_preview
    # the RAW of a tracked photo is deleted, its JPG stays: still not a cleanup candidate
    plan = plan_photo_reconciliation(
        photo_row("raw_native"), [file_row(ARW), file_row(JPG)], [JPG])
    assert plan.missing_rel_paths == (ARW.rel_path,)
    assert plan.companion_non_raw_files == () and plan.preferred_lr_sync_rel_path is None


def test_unchanged_rescan_changes_nothing():
    plan = plan_photo_reconciliation(
        photo_row("raw_native"), [file_row(ARW), file_row(JPG)], [ARW, JPG])
    assert not plan.has_file_changes and not plan.should_regenerate_preview
    assert plan.present_files == (ARW, JPG) and plan.companion_non_raw_files == (JPG,)


def test_rewritten_and_reappearing_files_are_updates_not_inserts():
    rewritten = replace(DNG, size_bytes=40_000_000, mtime_epoch=DNG.mtime_epoch + 60)
    plan = plan_photo_reconciliation(
        photo_row("raw_native"), [file_row(ARW, is_present=False), file_row(DNG)],
        [ARW, rewritten])
    assert plan.new_files == () and plan.missing_rel_paths == ()
    assert plan.changed_files == (ARW, rewritten)
    assert plan.should_regenerate_preview is False       # a rewritten DNG reruns nothing


def test_everything_gone_flags_all_files_and_keeps_the_photo():
    plan = plan_photo_reconciliation(photo_row("raw_native"), [file_row(ARW), file_row(DNG)], [])
    assert plan.photo_id == 7 and (plan.rel_dir, plan.stem) == (REL_DIR, STEM)
    assert plan.missing_rel_paths == (ARW.rel_path, DNG.rel_path)
    assert plan.present_files == () and plan.preferred_pixel_file is None
    assert plan.preferred_lr_sync_rel_path is None and not plan.should_regenerate_preview


@pytest.mark.parametrize("photo, files, expected", [
    (photo_row("raw_native"), [ARW], None),                       # already the best source
    (photo_row("raw_native"), [DNG], None),                       # anti-downgrade
    (photo_row("raw_native"), [ARW, DNG], None),
    (photo_row("dng_embedded"), [DNG], None),                     # nothing better on disk
    (photo_row("dng_embedded"), [ARW], "raw_native_upgrade"),
    (photo_row("half_rendered"), [DNG], None),
    (photo_row("half_rendered"), [ARW, DNG], None),               # clean 1616px render, kept
    (photo_row(None), [DNG], "no_preview"),
    (photo_row(None, preview_source_kind="raw_native"), [DNG], "no_preview"),   # key missing
])
def test_preview_regeneration_rule(photo, files, expected):
    plan = plan_photo_reconciliation(photo, [], files)
    assert plan.preview_regen_reason == expected
    assert plan.should_regenerate_preview is (expected is not None)


def test_files_in_the_trash_are_left_to_the_trash_flow():
    trashed = file_row(JPG, rel_path=f"_trash/{JPG.rel_path}", trash_orig_rel_path=JPG.rel_path)
    plan = plan_photo_reconciliation(photo_row("raw_native"), [file_row(ARW), trashed], [ARW])
    assert not plan.has_file_changes


def test_full_lifecycle_stays_on_one_photo_id():
    files: dict[str, dict] = {}

    def rescan(photo, on_disk):
        plan = plan_photo_reconciliation(photo, list(files.values()), on_disk)
        for p in plan.missing_rel_paths:
            files[p]["is_present"] = False
        for f in (*plan.new_files, *plan.changed_files):
            files[f.rel_path] = file_row(f)
        return plan

    assert rescan(None, [ARW]).creates_photo                       # shot, copied to the NAS
    photo = photo_row("raw_native")                                # ingest cached the preview
    pair = rescan(photo, [ARW, DNG])                               # Lightroom converted it
    done = rescan(photo, [DNG])                                    # ...and the ARW was removed
    again = rescan(photo, [DNG])
    assert pair.photo_id == done.photo_id == again.photo_id == 7
    assert not (pair.should_regenerate_preview or done.should_regenerate_preview)
    assert {p: r["is_present"] for p, r in files.items()} == {
        ARW.rel_path: False, DNG.rel_path: True}
    assert not again.has_file_changes


def test_plan_rejects_files_of_another_photo():
    other = scanned("ARW", stem="_NJS0002")
    with pytest.raises(ValueError, match="exactly one"):
        plan_photo_reconciliation(None, [], [ARW, other])
    with pytest.raises(ValueError, match="exactly one"):
        plan_photo_reconciliation(photo_row("raw_native"), [], [other])
    with pytest.raises(ValueError, match="exactly one"):
        plan_photo_reconciliation(None, [], [])
    with pytest.raises(ValueError, match="duplicate rel_path"):
        plan_photo_reconciliation(None, [], [ARW, ARW])
    with pytest.raises(ValueError, match="without existing_photo"):
        plan_photo_reconciliation(None, [file_row(ARW)], [ARW])


def test_scanned_file_record_normalises_and_adapts():
    rec = ScannedFileRecord(REL_DIR, STEM, ".ARW", ARW.rel_path, "raw_native", 1, 2.0)
    assert rec.ext == "arw" and rec.file_kind is FileKind.RAW_NATIVE
    like_scanner = SimpleNamespace(rel_dir=REL_DIR, stem=STEM, ext="dng", rel_path=DNG.rel_path,
                                   abs_path="ignored", file_kind=FileKind.DNG,
                                   size_bytes=DNG.size_bytes, mtime_epoch=DNG.mtime_epoch)
    assert ScannedFileRecord.from_scanned(like_scanner) == DNG
    with pytest.raises(ValueError):
        ScannedFileRecord(REL_DIR, STEM, "mov", "x.mov", "video", 1, 2.0)


# ---------------------------------------------------------------------------
# repositories on a fake connection
# ---------------------------------------------------------------------------

class FakeConn:
    """Records every statement (whitespace-collapsed) and answers through `handler`, which
    returns a list of dict rows, or an int rowcount."""

    def __init__(self, handler=None):
        self.handler = handler or (lambda sql, params: 0)
        self.log: list[tuple[str, tuple]] = []

    def cursor(self, row_factory=None):
        assert row_factory is dict_row
        return _FakeCursor(self)

    def ran(self, prefix: str) -> list[tuple]:
        return [params for sql, params in self.log if sql.startswith(prefix)]


class _FakeCursor:
    def __init__(self, conn):
        self.conn, self.rows, self.rowcount = conn, [], -1

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, sql, params=()):
        sql = " ".join(sql.split())
        self.conn.log.append((sql, tuple(params)))
        res = self.conn.handler(sql, tuple(params))
        self.rows, self.rowcount = ([], res) if isinstance(res, int) else (res, len(res))

    def executemany(self, sql, seq):
        total = 0
        for params in seq:
            self.execute(sql, params)
            total += self.rowcount
        self.rowcount = total

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows


class EmbedStore:
    """meta + embeddings, as far as StageRepository's statements go."""

    def __init__(self):
        self.meta: dict[str, str] = {}
        self.vectors: dict[tuple[int, str], dict] = {}

    def __call__(self, sql, p):
        if sql.startswith("INSERT INTO meta"):
            return 0 if p[0] in self.meta else int(bool(self.meta.setdefault(p[0], p[1])))
        if sql.startswith("SELECT v FROM meta"):
            return [{"v": self.meta[p[0]]}] if p[0] in self.meta else []
        if sql.startswith("SELECT backend FROM embeddings"):
            return [{"backend": v["backend"]} for (_, model), v in self.vectors.items()
                    if model == p[0] and v["backend"] != p[1]][:1]
        if sql.startswith("INSERT INTO embeddings"):
            assert "%s::halfvec" in sql
            photo_id, model, version, backend, dim, vec = p
            self.vectors[(photo_id, model)] = {
                "version": version, "backend": backend, "dim": dim, "vec": vec}
            return 1
        if sql.startswith("SELECT photo_id, vec::text"):
            return [{"photo_id": pid, "vec": v["vec"]} for (pid, model), v in self.vectors.items()
                    if model == p[0] and (len(p) == 1 or pid in p[1])]
        if sql.startswith("DELETE FROM embeddings"):
            gone = [k for k in self.vectors if k[1] == p[0]]
            for k in gone:
                del self.vectors[k]
            return len(gone)
        if sql.startswith("DELETE FROM meta"):
            return int(self.meta.pop(p[0], None) is not None)
        raise AssertionError(f"unexpected SQL: {sql}")


VEC = np.linspace(-1.0, 1.0, 8, dtype=np.float32)


def test_first_embedding_stamps_the_backend():
    store = EmbedStore()
    stages = StageRepository(FakeConn(store))
    assert stages.get_embed_backend("dinov2_vitb14") is None
    stages.put_embedding(1, "dinov2_vitb14", "1", "cuda_nvjpeg", VEC)
    assert store.meta == {"embed_backend:dinov2_vitb14": "cuda_nvjpeg"}
    assert stages.get_embed_backend("dinov2_vitb14") == "cuda_nvjpeg"
    row = store.vectors[(1, "dinov2_vitb14")]
    assert (row["backend"], row["dim"], row["version"]) == ("cuda_nvjpeg", 8, "1")
    np.testing.assert_allclose(stages.get_embeddings("dinov2_vitb14")[1], VEC, rtol=1e-6)
    np.testing.assert_allclose(stages.get_embeddings("dinov2_vitb14", [1])[1], VEC, rtol=1e-6)
    assert stages.get_embeddings("dinov2_vitb14", [2]) == {}


def test_mixing_cpu_cv2_into_a_cuda_nvjpeg_index_raises():
    store = EmbedStore()
    conn = FakeConn(store)
    stages = StageRepository(conn)
    stages.put_embeddings("dinov2_vitb14", "1", "cuda_nvjpeg", [(1, VEC), (2, VEC)])
    conn.log.clear()

    with pytest.raises(EmbeddingBackendMismatchError) as e:
        stages.put_embedding(3, "dinov2_vitb14", "1", "cpu_cv2", VEC)
    assert (e.value.model, e.value.stamped, e.value.attempted) == (
        "dinov2_vitb14", "cuda_nvjpeg", "cpu_cv2")
    assert "cuda_nvjpeg" in str(e.value) and "cpu_cv2" in str(e.value)
    assert conn.ran("INSERT INTO embeddings") == []            # nothing was written
    assert sorted(store.vectors) == [(1, "dinov2_vitb14"), (2, "dinov2_vitb14")]
    assert store.meta["embed_backend:dinov2_vitb14"] == "cuda_nvjpeg"

    # overwriting an existing photo's vector is refused just the same
    with pytest.raises(EmbeddingBackendMismatchError):
        stages.put_embedding(1, "dinov2_vitb14", "2", "cpu_cv2", VEC)
    assert store.vectors[(1, "dinov2_vitb14")]["backend"] == "cuda_nvjpeg"
    # the stamped backend keeps working, and the stamp is per model
    stages.put_embedding(3, "dinov2_vitb14", "1", "cuda_nvjpeg", VEC)
    stages.put_embedding(1, "siglip2_so400m", "1", "cpu_cv2", VEC)
    assert store.meta["embed_backend:siglip2_so400m"] == "cpu_cv2"


def test_unstamped_model_with_vectors_from_another_backend_raises():
    store = EmbedStore()
    store.vectors[(1, "dinov2_vitb14")] = {"version": "1", "backend": "cuda_nvjpeg", "dim": 8,
                                           "vec": halfvec_literal(VEC)[1]}
    stages = StageRepository(FakeConn(store))
    with pytest.raises(EmbeddingBackendMismatchError):
        stages.put_embedding(2, "dinov2_vitb14", "1", "cpu_cv2", VEC)
    assert (2, "dinov2_vitb14") not in store.vectors


def test_reset_embeddings_is_the_explicit_way_to_switch_backend():
    store = EmbedStore()
    stages = StageRepository(FakeConn(store))
    stages.put_embeddings("dinov2_vitb14", "1", "cuda_nvjpeg", [(1, VEC), (2, VEC)])
    stages.put_embedding(1, "siglip2_so400m", "1", "cuda_nvjpeg", VEC)
    assert stages.reset_embeddings("dinov2_vitb14") == 2
    assert stages.get_embed_backend("dinov2_vitb14") is None
    stages.put_embedding(1, "dinov2_vitb14", "1", "cpu_cv2", VEC)
    assert store.meta == {"embed_backend:dinov2_vitb14": "cpu_cv2",
                          "embed_backend:siglip2_so400m": "cuda_nvjpeg"}


def test_embed_backend_pure_check_and_key():
    assert embed_backend_key("dinov2_vitb14") == "embed_backend:dinov2_vitb14"
    check_embed_backend("m", None, "cpu_cv2")
    check_embed_backend("m", "cpu_cv2", "cpu_cv2")
    with pytest.raises(EmbeddingBackendMismatchError):
        check_embed_backend("m", "cuda_nvjpeg", "cpu_cv2")
    with pytest.raises(ValueError):
        StageRepository(FakeConn()).ensure_embed_backend("m", "")


def test_halfvec_literal_roundtrip_and_validation():
    dim, text = halfvec_literal([0.5, -0.25, 1e-3])
    assert dim == 3 and text == "[0.5,-0.25,0.00100000005]"
    out = parse_halfvec(text)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.array([0.5, -0.25, 1e-3], dtype=np.float32))
    for bad in ([], [[1.0, 2.0]], [1.0, float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            halfvec_literal(bad)


def test_stage_states_put_and_get():
    rows: dict[tuple, dict] = {}

    def handler(sql, p):
        if sql.startswith("INSERT INTO stage_states"):
            assert "ON CONFLICT (photo_id, stage) DO UPDATE" in sql
            rows[p[:2]] = dict(zip(("photo_id", "stage", "version", "backend", "status",
                                    "duration_ms", "error"), p, strict=True))
            return 1
        return [rows[p]] if p in rows else []

    stages = StageRepository(FakeConn(handler))
    assert stages.get(1, "ingest") is None
    # anything with the attributes will do, e.g. pipeline.stage.StageState
    stages.put(SimpleNamespace(photo_id=1, stage="ingest", version=2, backend="cpu",
                               status="ok", duration_ms=12, error=None))
    assert stages.get(1, "ingest") == StageStateRow(1, "ingest", 2, "cpu", StageStatus.OK, 12)
    assert stages.get(1, "ingest").status is StageStatus.OK
    assert stages.pending_photo_ids("ingest", 2, []) == []


def _photo_handler(new_id: int = 11):
    return lambda sql, p: [{"id": new_id}] if sql.startswith("INSERT INTO photos") else 1


def test_apply_plan_for_a_converted_arw_touches_files_only():
    conn = FakeConn(_photo_handler())
    plan = plan_photo_reconciliation(photo_row("raw_native"), [file_row(ARW)], [DNG])
    assert PhotoRepository(conn).apply_plan(plan) == 7
    assert conn.ran("INSERT INTO photos") == []                 # no second photo row
    assert conn.ran("UPDATE photo_files SET is_present = FALSE") == [(7, [ARW.rel_path])]
    assert conn.ran("INSERT INTO photo_files") == [
        (7, "dng", DNG.rel_path, "dng_lr_or_native", DNG.size_bytes, DNG.mtime_epoch)]
    # a reject queued against the ARW now points at the DNG
    assert conn.ran("UPDATE lr_sync_queue SET target_rel_path") == [
        (DNG.rel_path, 7, DNG.rel_path)]
    # previews, scores, vectors and marks are not this method's business
    touched = " ".join(sql for sql, _ in conn.log)
    for table in ("embeddings", "stage_states", "quality_metrics", "cull_results", "marks",
                  "preview_orig_key", "DELETE"):
        assert table not in touched


def test_apply_plan_creates_the_photo_once_for_a_fresh_ingest():
    conn = FakeConn(_photo_handler(11))
    plan = plan_photo_reconciliation(None, [], [ARW, JPG])
    assert PhotoRepository(conn).apply_plan(plan) == 11
    assert conn.ran("INSERT INTO photos") == [("2025-05-17", REL_DIR, STEM)]
    assert [p[:3] for p in conn.ran("INSERT INTO photo_files")] == [
        (11, "arw", ARW.rel_path), (11, "jpg", JPG.rel_path)]


def test_apply_plan_without_changes_or_without_a_raw_writes_nothing():
    conn = FakeConn(_photo_handler())
    repo = PhotoRepository(conn)
    unchanged = plan_photo_reconciliation(photo_row("raw_native"), [file_row(ARW)], [ARW])
    assert repo.apply_plan(unchanged) == 7
    assert repo.apply_plan(plan_photo_reconciliation(None, [], [JPG])) is None
    assert conn.log == []


def test_apply_plan_clears_in_trash_only_when_pixel_file_is_present():
    conn = FakeConn(_photo_handler())
    trashed_row = file_row(ARW, rel_path=f"_trash/{ARW.rel_path}",
                           is_present=False, trash_orig_rel_path=ARW.rel_path)
    reappeared = plan_photo_reconciliation(
        photo_row("raw_native", in_trash=True), [trashed_row], [ARW])
    assert PhotoRepository(conn).apply_plan(reappeared) == 7
    assert conn.ran("UPDATE photos SET in_trash = FALSE, updated_at = now() WHERE id = %s") == [
        (7,)
    ]

    conn_missing = FakeConn(_photo_handler())
    all_gone = plan_photo_reconciliation(photo_row("raw_native"), [file_row(ARW)], [])
    assert PhotoRepository(conn_missing).apply_plan(all_gone) == 7
    assert conn_missing.ran("UPDATE photos SET updated_at = now() WHERE id = %s") == [(7,)]
    assert conn_missing.ran("UPDATE photos SET in_trash = FALSE") == []


def test_reconcile_looks_the_photo_up_by_rel_dir_and_stem():
    def handler(sql, p):
        if sql.startswith("SELECT") and "FROM photos WHERE rel_dir = %s AND stem = %s" in sql:
            assert p == (REL_DIR, STEM) and sql.endswith("FOR UPDATE")
            return [photo_row("raw_native")]
        if sql.startswith("SELECT") and "FROM photo_files" in sql:
            return [file_row(ARW)]
        return 1

    conn = FakeConn(handler)
    photo_id, plan = PhotoRepository(conn).reconcile([DNG])
    assert photo_id == 7 and plan.photo_id == 7
    assert plan.missing_rel_paths == (ARW.rel_path,) and not plan.should_regenerate_preview
    with pytest.raises(ValueError):
        PhotoRepository(conn).reconcile([])
    # all files gone: the caller names the photo
    photo_id, plan = PhotoRepository(conn).reconcile([], rel_dir=REL_DIR, stem=STEM)
    assert photo_id == 7 and plan.present_files == ()


def test_set_preview_reports_a_refused_downgrade():
    conn = FakeConn(lambda sql, p: 0)       # the WHERE guard matched no row
    kwargs = dict(preview_cs="srgb", thumb_key="t", preview_orig_key="o", preview_srgb_key="s")
    assert PhotoRepository(conn).set_preview(7, source_kind="dng_embedded", **kwargs) is False
    sql, params = conn.log[0]
    assert "NOT (preview_source_kind = 'raw_native' AND preview_orig_key IS NOT NULL" in sql
    assert params[0] == params[-1] == "dng_embedded"
    with pytest.raises(ValueError):
        PhotoRepository(conn).set_preview(7, source_kind="lightroom", **kwargs)


def test_set_capture_persists_capture_wall_time():
    from datetime import UTC, datetime

    conn = FakeConn(lambda sql, p: 1)
    dt = datetime(2025, 5, 17, 6, 3, 22, tzinfo=UTC)
    wall = "2025-05-17T14:03:22+08:00"
    PhotoRepository(conn).set_capture(7, dt, 1_747_461_802.0, orient=6, capture_wall_time=wall)
    sql, params = conn.log[0]
    assert "capture_time = %s" in sql and "capture_wall_time = %s" in sql
    assert params == (dt, wall, 1_747_461_802.0, 6, 7)


def test_job_repository_statements():
    job_id = uuid.uuid4()
    conn = FakeConn(lambda sql, p: [{"id": p[0], "job_type": p[1], "target_dir": p[2],
                                     "status": "queued", "total_count": p[3]}]
                    if sql.startswith("INSERT INTO jobs") else 1)
    jobs = JobRepository(conn)
    job = jobs.create("scan_process", "2026/2026-12-06", total_count=40, job_id=job_id)
    assert (job.id, job.job_type, job.target_dir, job.status, job.total_count, job.done_count) == (
        job_id, "scan_process", "2026/2026-12-06", "queued", 40, 0)
    assert isinstance(jobs.create("scan").id, uuid.UUID)
    assert jobs.start(job_id) is True
    jobs.progress(job_id, done_count=5, stage_current="ingest")
    jobs.finish(job_id)
    jobs.finish(job_id, error="exiftool died")
    jobs.finish(job_id, status="cancelled")
    assert conn.ran("UPDATE jobs SET done_count") == [(5, None, "ingest", job_id)]
    assert conn.ran("UPDATE jobs SET status = %s") == [
        ("done", None, job_id), ("failed", "exiftool died", job_id), ("cancelled", None, job_id)]
    assert jobs.list_recent(limit=30) == []
    select_sql, select_params = next(
        (sql, params) for sql, params in conn.log if sql.startswith("SELECT ")
    )
    assert (
        "ORDER BY (status = 'running') DESC, (status = 'queued') DESC, created_at DESC"
        in select_sql
    )
    assert select_params == (None, None, 30)
    with pytest.raises(ValueError):
        jobs.finish(job_id, status="exploded")


def test_lr_sync_repository_statements():
    present: list[dict] = []

    def handler(sql, p):
        if sql.startswith("SELECT rel_path FROM photo_files"):
            assert p == (7, "dng_lr_or_native", "raw_native", "dng_lr_or_native")
            return present
        if sql.startswith("INSERT INTO lr_sync_queue"):
            assert "ON CONFLICT (photo_id, action) WHERE synced_at IS NULL" in sql
            return [{"id": 31}]
        return 2

    conn = FakeConn(handler)
    lr = LrSyncRepository(conn)
    assert lr.enqueue_reject(7) is None                         # nothing on disk to flag
    assert conn.ran("INSERT INTO lr_sync_queue") == []
    present.append({"rel_path": DNG.rel_path})
    assert lr.enqueue_reject(7) == 31
    assert conn.ran("INSERT INTO lr_sync_queue") == [(7, DNG.rel_path, "reject_flag")]
    assert lr.ack([]) == 0 and conn.ran("UPDATE lr_sync_queue SET synced_at") == []
    assert lr.ack([31, 32]) == 2
    assert conn.ran("UPDATE lr_sync_queue SET synced_at") == [([31, 32],)]


def test_analysis_search_uses_hnsw_expression_for_siglip2_b16():
    recorded: list[tuple[str, dict]] = []

    class DictParamsCursor:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def execute(self, sql, params=None):
            recorded.append((" ".join(sql.split()), dict(params or {})))

        def fetchall(self):
            return [{"photo_id": 42, "score": 0.91}]

    class DictParamsConn:
        def cursor(self, row_factory=None):
            assert row_factory is dict_row
            return DictParamsCursor()

    analysis = AnalysisRepository(DictParamsConn())

    rows_hnsw = analysis.search("siglip2_b16", np.ones(768, np.float32), shoot="2025-05-17",
                                category="portrait", tier="keep", limit=25)
    assert rows_hnsw == [{"photo_id": 42, "score": 0.91}]
    sql_hnsw, params_hnsw = recorded[-1]
    assert "1 - ((e.vec::halfvec(768)) <=> %(q)s::halfvec(768)) AS score" in sql_hnsw
    assert "WHERE e.model = 'siglip2_b16' AND e.dim = 768 AND NOT p.in_trash" in sql_hnsw
    assert "ORDER BY (e.vec::halfvec(768)) <=> %(q)s::halfvec(768), e.photo_id" in sql_hnsw
    assert "p.shoot = %(shoot)s::text" in sql_hnsw
    assert "c.scene_category = %(cat)s::text" in sql_hnsw
    assert "c.tier = %(tier)s::text" in sql_hnsw
    assert params_hnsw["shoot"] == "2025-05-17"
    assert params_hnsw["cat"] == "portrait"
    assert params_hnsw["tier"] == "keep"
    assert params_hnsw["limit"] == 25

    rows_generic = analysis.search("custom_model", np.ones(8, np.float32))
    assert rows_generic == [{"photo_id": 42, "score": 0.91}]
    sql_generic, params_generic = recorded[-1]
    assert "1 - (e.vec <=> %(q)s::halfvec) AS score" in sql_generic
    assert "WHERE e.model = %(model)s AND e.dim = %(dim)s AND NOT p.in_trash" in sql_generic
    assert "ORDER BY e.vec <=> %(q)s::halfvec, e.photo_id" in sql_generic
    assert "::halfvec(768)" not in sql_generic
    assert (params_generic["model"], params_generic["dim"]) == ("custom_model", 8)


def test_public_exports_and_lazy_pool():
    for name in db.__all__:
        assert hasattr(db, name), name
    assert db.__all__ == sorted(db.__all__, key=lambda s: (not s.isupper(), not s[0].isupper(), s))
    pool = create_pool("postgresql://nobody@127.0.0.1:1/none", min_size=2, max_size=3,
                       open_pool=False)                         # must not connect
    assert (pool.min_size, pool.max_size, pool.closed) == (2, 3, True)
    assert pool.kwargs["row_factory"] is dict_row


# ---------------------------------------------------------------------------
# optional: the same lifecycle against a real PostgreSQL 17 + pgvector
# ---------------------------------------------------------------------------

LIVE_DB_URL = os.environ.get("RAWSELECT_TEST_DB_URL")


@pytest.mark.skipif(not LIVE_DB_URL, reason="set RAWSELECT_TEST_DB_URL to a scratch database")
def test_live_postgres_lifecycle():
    schema = f"rawselect_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(LIVE_DB_URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        conn.execute(f'SET search_path TO "{schema}", public')
        try:
            assert apply_migrations(conn) == [v for v, _ in discover_migrations()]
            assert apply_migrations(conn) == []
            photos, stages = PhotoRepository(conn), StageRepository(conn)
            jobs, lr = JobRepository(conn), LrSyncRepository(conn)

            pid, plan = photos.reconcile([ARW])
            assert plan.creates_photo and photos.get_by_key(REL_DIR, STEM).id == pid
            kwargs = dict(preview_cs="adobe_rgb", thumb_key="t", preview_orig_key="o",
                          preview_srgb_key="s")
            assert photos.set_preview(pid, source_kind="raw_native", orient=6, **kwargs)
            queued = lr.enqueue_reject(pid)
            assert lr.enqueue_reject(pid) == queued                   # one pending row
            assert lr.list_pending()[0]["target_rel_path"] == ARW.rel_path

            pid2, plan2 = photos.reconcile([DNG])
            assert pid2 == pid and not plan2.should_regenerate_preview
            assert {f["rel_path"]: f["is_present"] for f in photos.list_files(pid)} == {
                ARW.rel_path: False, DNG.rel_path: True}
            assert lr.list_pending()[0]["target_rel_path"] == DNG.rel_path
            assert not photos.set_preview(pid, source_kind="dng_embedded", **kwargs)
            photo = photos.get(pid)
            assert (photo.preview_source_kind, photo.orient) == ("raw_native", 6)
            assert [p.id for p in photos.list_by_dir("2025", recursive=True)] == [pid]
            photos.upsert_exif(pid, {"camera_model": "ILCE-7RM3", "iso": 100, "shutter_s": 0.005,
                                     "raw_tags": {"LensModel": "FE 85mm F1.4 GM"}})

            stages.put_embedding(pid, "dinov2_vitb14", "1", "cuda_nvjpeg", VEC)
            with pytest.raises(EmbeddingBackendMismatchError):
                stages.put_embedding(pid, "dinov2_vitb14", "1", "cpu_cv2", VEC)
            np.testing.assert_allclose(stages.get_embeddings("dinov2_vitb14")[pid], VEC, atol=1e-3)
            stages.put(StageStateRow(pid, "ingest", 1, "cpu", StageStatus.OK, 5))
            assert stages.get(pid, "ingest").status is StageStatus.OK
            assert stages.pending_photo_ids("ingest", 1, [pid]) == []
            assert stages.pending_photo_ids("ingest", 2, [pid]) == [pid]
            assert stages.invalidate(pid, ["ingest"]) == 1

            job = jobs.create("scan_process", REL_DIR, total_count=1)
            assert jobs.start(job.id) and not jobs.start(job.id)
            jobs.progress(job.id, done_count=1, stage_current="ingest")
            jobs.finish(job.id)
            done = jobs.get(job.id)
            assert (done.status, done.done_count, done.stage_current) == ("done", 1, "ingest")
            assert [j.id for j in jobs.list_recent(status="done")] == [job.id]

            assert lr.ack([queued]) == 1 and lr.list_pending() == []
            assert photos.mark_missing_under("2025", []) == 1
            assert photos.list_files(pid, present_only=True) == []
        finally:
            conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
