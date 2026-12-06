"""The M0 store: everything the worker and the server read and write, behind one protocol.

PostgresM0Store is production: it wraps the rawselect.db repositories, one transaction per
call. InMemoryM0Store keeps the same rows in dicts and reuses plan_photo_reconciliation, so the
ARW -> DNG rules (docs/architecture.md §5.1) -- the photo_id surviving the conversion, a
raw_native preview never being replaced, companion and ARW+DNG flags, the Lightroom queue
following the photo to its DNG -- behave the same in tests and single-process runs without a
PostgreSQL daemon.

Both return plain JSON-ready dicts (datetimes as ISO strings, job ids as str), and photos in the
one shape built by `_photo_view`, so the server never needs to know which store it has.
"""
from __future__ import annotations

import copy
import itertools
import threading
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from psycopg.rows import dict_row

from ..common.paths import normalize_rel_dir
from ..common.types import FileKind, PreviewSourceKind
from ..db import (
    LR_ACTION_REJECT_FLAG,
    JobRepository,
    JobStatus,
    LogicalPhotoReconcilePlan,
    LrSyncRepository,
    PhotoRepository,
    ScannedFileRecord,
    StageRepository,
    choose_lr_sync_rel_path,
    choose_pixel_file,
    plan_photo_reconciliation,
)
from ..imaging import BuiltPreviewArtifacts
from ..ingest import ExtractedExif, LogicalPhotoGroup
from ..pipeline import StageState, StageStateStore

# exif_meta's typed columns, filled from the ExtractedExif attributes of the same name
EXIF_COLUMNS = ("camera_make", "camera_model", "lens_model", "focal_length_mm", "focal_35mm",
                "shutter_s", "f_number", "iso", "exposure_bias", "gps_lat", "gps_lon",
                "gps_alt", "raw_width", "raw_height")

PHOTO_COLUMNS = ("id", "shoot", "rel_dir", "stem", "capture_time", "capture_epoch", "orient",
                 "preview_cs", "preview_source_kind", "thumb_key", "preview_orig_key",
                 "preview_srgb_key", "focus_crop_key", "focus_crop_box", "status", "in_trash")
JOB_COLUMNS = ("id", "job_type", "target_dir", "status", "stage_current", "done_count",
               "total_count", "error", "created_at", "started_at", "finished_at")
LR_QUEUE_COLUMNS = ("id", "photo_id", "target_rel_path", "action", "queued_at", "synced_at")
_CULL_COLUMNS = ("scene_category", "group_id", "tier", "deletable", "stars", "quality_pct",
                 "reasons")

# The queue module calls a finished job 'succeeded'; jobs.status (db.JobStatus) says 'done'.
_JOB_STATUS_ALIASES = {"succeeded": JobStatus.DONE.value, "completed": JobStatus.DONE.value}
TERMINAL_JOB_STATUSES = frozenset({JobStatus.DONE.value, JobStatus.FAILED.value,
                                   JobStatus.CANCELLED.value})
_PIXEL_KINDS = (FileKind.RAW_NATIVE.value, FileKind.DNG.value)


def normalize_job_status(status: str) -> str:
    """A jobs.status value; raises ValueError for anything db.JobStatus does not know."""
    s = str(status)
    return JobStatus(_JOB_STATUS_ALIASES.get(s, s)).value


def _validate_mark(user_pick: int | None, user_stars: int | None) -> None:
    if user_pick is not None and user_pick not in (-1, 0, 1):
        raise ValueError(f"user_pick must be -1, 0 or 1, got {user_pick!r}")
    if user_stars is not None and not 0 <= user_stars <= 5:
        raise ValueError(f"user_stars must be 0..5, got {user_stars!r}")


# ---------------------------------------------------------------------------
# shared row -> dict views
# ---------------------------------------------------------------------------

def _jsonable(v: Any) -> Any:
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, uuid.UUID):
        return str(v)
    return v


def _view(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {c: _jsonable(row.get(c)) for c in columns}


def _group_records(group: LogicalPhotoGroup) -> list[ScannedFileRecord]:
    return [ScannedFileRecord.from_scanned(f)
            for f in (*group.raw_files, *group.dng_files, *group.companion_files)]


def _in_library(f: Mapping[str, Any]) -> bool:
    """Present at its place in the library (not gone, not in the trash)."""
    return bool(f["is_present"]) and f.get("trash_orig_rel_path") is None


def _photo_view(photo: Mapping[str, Any], files: Iterable[Mapping[str, Any]],
                mark: Mapping[str, Any] | None, cull: Mapping[str, Any] | None,
                exif: Mapping[str, Any] | None) -> dict[str, Any]:
    """The one photo shape both stores return. The §5.1 flags are derived from the files the
    same way plan_photo_reconciliation derives them."""
    files = sorted(files, key=lambda f: f["rel_path"])
    present = [ScannedFileRecord(rel_dir=photo["rel_dir"], stem=photo["stem"], ext=f["ext"],
                                 rel_path=f["rel_path"], file_kind=f["file_kind"],
                                 size_bytes=int(f["size_bytes"]),
                                 mtime_epoch=float(f["mtime_epoch"]))
               for f in files if _in_library(f)]
    pixel = choose_pixel_file(present)
    kinds = {f.file_kind for f in present}
    companions = [f.rel_path for f in present
                  if f.file_kind is FileKind.COMPANION_NON_RAW] if pixel else []
    out = _view(photo, PHOTO_COLUMNS)
    out["files"] = [{
        "rel_path": f["rel_path"], "ext": f["ext"], "file_kind": str(f["file_kind"]),
        "size_bytes": int(f["size_bytes"]), "mtime_epoch": float(f["mtime_epoch"]),
        "is_present": bool(f["is_present"]),
        "trash_orig_rel_path": f.get("trash_orig_rel_path"),
    } for f in files]
    out["pixel_rel_path"] = pixel.rel_path if pixel else None
    out["lr_sync_rel_path"] = choose_lr_sync_rel_path(present)
    out["has_redundant_arw_dng_pair"] = {FileKind.RAW_NATIVE, FileKind.DNG} <= kinds
    out["companion_non_raw"] = companions
    out["has_companion_non_raw"] = bool(companions)
    mark = mark or {}
    out["user_pick"] = int(mark.get("user_pick") or 0)
    out["user_stars"] = mark.get("user_stars")
    out["accepted_suggestion"] = bool(mark.get("accepted_suggestion") or False)
    cull = cull or {}
    for c in _CULL_COLUMNS:
        out["model_stars" if c == "stars" else c] = _jsonable(cull.get(c))
    out["deletable"] = bool(cull.get("deletable") or False)
    out["reasons"] = list(cull.get("reasons") or [])
    out["exif"] = ({c: exif.get(c) for c in EXIF_COLUMNS} if exif is not None else None)
    return out


def _mark_view(photo_id: int, mark: Mapping[str, Any]) -> dict[str, Any]:
    return {"photo_id": photo_id, "user_pick": int(mark["user_pick"]),
            "user_stars": mark.get("user_stars"),
            "accepted_suggestion": bool(mark.get("accepted_suggestion") or False),
            "updated_at": _jsonable(mark.get("updated_at"))}


def _exif_row(exif: ExtractedExif) -> dict[str, Any]:
    return {**{c: getattr(exif, c) for c in EXIF_COLUMNS}, "raw_tags": dict(exif.raw_tags or {})}


def _capture_datetime(iso: str | None) -> datetime | None:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class M0Store(Protocol):
    # jobs
    def create_job(self, job_type: str, target_dir: str | None = None, *,
                   job_id: str | None = None) -> dict: ...
    def get_job(self, job_id: Any) -> dict | None: ...
    def list_jobs(self, limit: int = 50) -> list[dict]: ...
    def update_job_progress(self, job_id: Any, *, status: str | None = None,
                            stage_current: str | None = None, done_count: int | None = None,
                            total_count: int | None = None, error: str | None = None) -> None: ...

    # photos and ingest
    def reconcile_scanned_group(
        self, group: LogicalPhotoGroup) -> tuple[int, LogicalPhotoReconcilePlan]: ...
    def mark_missing_under(self, target_rel_dir: str | None, seen_rel_paths: set[str]) -> int: ...
    def save_exif(self, photo_id: int, exif: ExtractedExif) -> None: ...
    def save_preview_artifacts(self, photo_id: int, artifacts: BuiltPreviewArtifacts) -> bool: ...
    def save_focus_crop(self, photo_id: int, crop_key: str, crop_box: dict) -> None: ...
    def set_photo_status(self, photo_id: int, status: str) -> None: ...

    # queries and marks
    def list_shoots(self) -> list[dict]: ...
    def list_photos(self, *, shoot: str | None = None, tier: str | None = None,
                    deletable: bool | None = None, has_companion_non_raw: bool | None = None,
                    has_redundant_arw_dng: bool | None = None, include_trashed: bool = False,
                    limit: int = 200, offset: int = 0) -> list[dict]: ...
    def get_photo(self, photo_id: int) -> dict | None: ...
    def set_mark(self, photo_id: int, *, user_pick: int | None = None,
                 user_stars: int | None = None) -> dict: ...

    # trash and the Lightroom queue
    def record_trashed_files(self, photo_id: int | None,
                             moved_pairs: list[tuple[str, str]]) -> None: ...
    def record_restored_files(self, restored_rel_paths: list[str]) -> None: ...
    def enqueue_lr_rejects(self, photo_ids: list[int]) -> list[dict]: ...
    def list_pending_lr_rejects(self) -> list[dict]: ...
    def ack_lr_rejects(self, queue_ids: list[int]) -> int: ...

    # pipeline
    def stage_state_store(self) -> StageStateStore: ...
    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------------------

_PRESENT = "f.is_present AND f.trash_orig_rel_path IS NULL"
_HAS_KIND = f"EXISTS (SELECT 1 FROM photo_files f WHERE f.photo_id = p.id AND {_PRESENT} " \
            "AND f.file_kind = {kind})"
_HAS_PIXEL = _HAS_KIND.format(kind=f"ANY(ARRAY['{_PIXEL_KINDS[0]}', '{_PIXEL_KINDS[1]}'])")
_HAS_RAW = _HAS_KIND.format(kind=f"'{FileKind.RAW_NATIVE.value}'")
_HAS_DNG = _HAS_KIND.format(kind=f"'{FileKind.DNG.value}'")
_HAS_COMPANION = _HAS_KIND.format(kind=f"'{FileKind.COMPANION_NON_RAW.value}'")

_REFRESH_IN_TRASH = f"""
    UPDATE photos p SET updated_at = now(), in_trash =
        (NOT {_HAS_PIXEL}
         AND EXISTS (SELECT 1 FROM photo_files f WHERE f.photo_id = p.id
                       AND f.trash_orig_rel_path IS NOT NULL
                       AND f.file_kind = ANY(ARRAY['{_PIXEL_KINDS[0]}', '{_PIXEL_KINDS[1]}'])))
    WHERE p.id = ANY(%s)"""


def _q_all(conn: Any, sql: str, params: Any = ()) -> list[dict[str, Any]]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def _q_one(conn: Any, sql: str, params: Any = ()) -> dict[str, Any] | None:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchone()


def _q_exec(conn: Any, sql: str, params: Any = ()) -> int:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.rowcount


def _as_uuid(job_id: Any) -> uuid.UUID | None:
    try:
        return job_id if isinstance(job_id, uuid.UUID) else uuid.UUID(str(job_id))
    except ValueError:
        return None


class _PgStageStateStore:
    """StageRegistry's state store over stage_states, one short transaction per call."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def get(self, photo_id: int, stage: str) -> Any:
        with self._pool.connection() as conn:
            return StageRepository(conn).get(photo_id, stage)

    def put(self, state: StageState) -> None:
        with self._pool.connection() as conn:
            StageRepository(conn).put(state)


class PostgresM0Store:
    """M0Store over PostgreSQL. Each call is one transaction on a pooled connection.
    With owns_pool=True, close() closes the pool as well."""

    def __init__(self, pool: Any, *, owns_pool: bool = False) -> None:
        self._pool = pool
        self._owns_pool = owns_pool
        self._stage_states = _PgStageStateStore(pool)

    def close(self) -> None:
        if self._owns_pool:
            self._pool.close()

    def stage_state_store(self) -> StageStateStore:
        return self._stage_states

    # -- jobs ------------------------------------------------------------------

    @staticmethod
    def _job_view(row: Any) -> dict:
        return _view({c: getattr(row, c) for c in JOB_COLUMNS}, JOB_COLUMNS)

    def create_job(self, job_type: str, target_dir: str | None = None, *,
                   job_id: str | None = None) -> dict:
        jid = _as_uuid(job_id) if job_id is not None else None
        if job_id is not None and jid is None:
            raise ValueError(f"job_id must be a UUID, got {job_id!r}")
        with self._pool.connection() as conn:
            return self._job_view(JobRepository(conn).create(job_type, target_dir, job_id=jid))

    def get_job(self, job_id: Any) -> dict | None:
        jid = _as_uuid(job_id)
        if jid is None:
            return None
        with self._pool.connection() as conn:
            row = JobRepository(conn).get(jid)
        return self._job_view(row) if row else None

    def list_jobs(self, limit: int = 50) -> list[dict]:
        with self._pool.connection() as conn:
            return [self._job_view(r) for r in JobRepository(conn).list_recent(limit)]

    def update_job_progress(self, job_id: Any, *, status: str | None = None,
                            stage_current: str | None = None, done_count: int | None = None,
                            total_count: int | None = None, error: str | None = None) -> None:
        jid = _as_uuid(job_id)
        if jid is None:
            return
        st = normalize_job_status(status) if status is not None else None
        with self._pool.connection() as conn:
            _q_exec(conn, """
                UPDATE jobs SET status = COALESCE(%(st)s::text, status),
                    stage_current = COALESCE(%(stage)s::text, stage_current),
                    done_count = COALESCE(%(done)s::int, done_count),
                    total_count = COALESCE(%(total)s::int, total_count),
                    error = COALESCE(%(error)s::text, error),
                    started_at = CASE WHEN %(st)s::text = 'running'
                                      THEN COALESCE(started_at, now()) ELSE started_at END,
                    finished_at = CASE WHEN %(st)s::text = ANY(%(terminal)s::text[]) THEN now()
                                       WHEN %(st)s::text = 'running' THEN NULL
                                       ELSE finished_at END
                WHERE id = %(id)s""",
                {"st": st, "stage": stage_current, "done": done_count, "total": total_count,
                 "error": error, "terminal": sorted(TERMINAL_JOB_STATUSES), "id": jid})

    # -- photos and ingest -------------------------------------------------------

    def reconcile_scanned_group(
            self, group: LogicalPhotoGroup) -> tuple[int, LogicalPhotoReconcilePlan]:
        with self._pool.connection() as conn:
            return PhotoRepository(conn).reconcile(
                _group_records(group), rel_dir=group.rel_dir, stem=group.stem,
                shoot=group.shoot)

    def mark_missing_under(self, target_rel_dir: str | None, seen_rel_paths: set[str]) -> int:
        with self._pool.connection() as conn:
            return PhotoRepository(conn).mark_missing_under(
                normalize_rel_dir(target_rel_dir or ""), seen_rel_paths)

    def save_exif(self, photo_id: int, exif: ExtractedExif) -> None:
        with self._pool.connection() as conn:
            photos = PhotoRepository(conn)
            photos.upsert_exif(photo_id, _exif_row(exif))
            photos.set_capture(photo_id, _capture_datetime(exif.capture_time_iso),
                               exif.capture_epoch, orient=exif.orient_flip)

    def save_preview_artifacts(self, photo_id: int, artifacts: BuiltPreviewArtifacts) -> bool:
        with self._pool.connection() as conn:
            return PhotoRepository(conn).set_preview(
                photo_id, source_kind=artifacts.source_kind,
                preview_cs=str(artifacts.colorspace), thumb_key=artifacts.thumb_key,
                preview_orig_key=artifacts.preview_orig_key,
                preview_srgb_key=artifacts.preview_srgb_key)

    def save_focus_crop(self, photo_id: int, crop_key: str, crop_box: dict) -> None:
        with self._pool.connection() as conn:
            PhotoRepository(conn).set_focus_crop(photo_id, crop_key, crop_box)

    def set_photo_status(self, photo_id: int, status: str) -> None:
        with self._pool.connection() as conn:
            PhotoRepository(conn).set_status([photo_id], status)

    # -- queries and marks ---------------------------------------------------------

    def list_shoots(self) -> list[dict]:
        with self._pool.connection() as conn:
            rows = _q_all(conn, """
                SELECT shoot, count(*) AS photo_count,
                       count(preview_orig_key) AS preview_count,
                       min(capture_epoch) AS first_capture_epoch,
                       max(capture_epoch) AS last_capture_epoch
                FROM photos WHERE NOT in_trash GROUP BY shoot ORDER BY shoot""")
        return [{**r, "photo_count": int(r["photo_count"]),
                 "preview_count": int(r["preview_count"])} for r in rows]

    def _views(self, conn: Any, photos: list[dict[str, Any]]) -> list[dict]:
        if not photos:
            return []
        ids = [p["id"] for p in photos]
        files: dict[int, list[dict]] = {i: [] for i in ids}
        for f in _q_all(conn, """
                SELECT photo_id, ext, rel_path, file_kind, size_bytes, mtime_epoch, is_present,
                       trash_orig_rel_path
                FROM photo_files WHERE photo_id = ANY(%s)""", (ids,)):
            files[f["photo_id"]].append(f)
        marks = {r["photo_id"]: r for r in _q_all(
            conn, "SELECT * FROM marks WHERE photo_id = ANY(%s)", (ids,))}
        culls = {r["photo_id"]: r for r in _q_all(
            conn, "SELECT * FROM cull_results WHERE photo_id = ANY(%s)", (ids,))}
        exifs = {r["photo_id"]: r for r in _q_all(
            conn, f"SELECT photo_id, {', '.join(EXIF_COLUMNS)} FROM exif_meta "
                  "WHERE photo_id = ANY(%s)", (ids,))}
        return [_photo_view(p, files[p["id"]], marks.get(p["id"]), culls.get(p["id"]),
                            exifs.get(p["id"])) for p in photos]

    def list_photos(self, *, shoot: str | None = None, tier: str | None = None,
                    deletable: bool | None = None, has_companion_non_raw: bool | None = None,
                    has_redundant_arw_dng: bool | None = None, include_trashed: bool = False,
                    limit: int = 200, offset: int = 0) -> list[dict]:
        cols = ", ".join(f"p.{c}" for c in PHOTO_COLUMNS)
        with self._pool.connection() as conn:
            photos = _q_all(conn, f"""
                SELECT {cols} FROM photos p LEFT JOIN cull_results c ON c.photo_id = p.id
                WHERE (%(shoot)s::text IS NULL OR p.shoot = %(shoot)s::text)
                  AND (%(tier)s::text IS NULL OR c.tier = %(tier)s::text)
                  AND (%(del)s::boolean IS NULL
                       OR COALESCE(c.deletable, FALSE) = %(del)s::boolean)
                  AND (%(trash)s::boolean OR NOT p.in_trash)
                  AND (%(comp)s::boolean IS NULL
                       OR ({_HAS_PIXEL} AND {_HAS_COMPANION}) = %(comp)s::boolean)
                  AND (%(pair)s::boolean IS NULL
                       OR ({_HAS_RAW} AND {_HAS_DNG}) = %(pair)s::boolean)
                ORDER BY p.rel_dir, p.capture_epoch NULLS LAST, p.stem
                LIMIT %(limit)s OFFSET %(offset)s""",
                {"shoot": shoot, "tier": tier, "del": deletable, "trash": include_trashed,
                 "comp": has_companion_non_raw, "pair": has_redundant_arw_dng,
                 "limit": max(0, int(limit)), "offset": max(0, int(offset))})
            return self._views(conn, photos)

    def get_photo(self, photo_id: int) -> dict | None:
        with self._pool.connection() as conn:
            row = _q_one(conn, f"SELECT {', '.join(PHOTO_COLUMNS)} FROM photos WHERE id = %s",
                         (photo_id,))
            return self._views(conn, [row])[0] if row else None

    def set_mark(self, photo_id: int, *, user_pick: int | None = None,
                 user_stars: int | None = None) -> dict:
        _validate_mark(user_pick, user_stars)
        with self._pool.connection() as conn:
            if _q_one(conn, "SELECT id FROM photos WHERE id = %s", (photo_id,)) is None:
                raise KeyError(f"no photo {photo_id}")
            row = _q_one(conn, """
                INSERT INTO marks (photo_id, user_pick, user_stars)
                VALUES (%(id)s, COALESCE(%(pick)s::smallint, 0), %(stars)s::smallint)
                ON CONFLICT (photo_id) DO UPDATE SET
                    user_pick = COALESCE(%(pick)s::smallint, marks.user_pick),
                    user_stars = COALESCE(%(stars)s::smallint, marks.user_stars),
                    updated_at = now()
                RETURNING user_pick, user_stars, accepted_suggestion, updated_at""",
                {"id": photo_id, "pick": user_pick, "stars": user_stars})
        return _mark_view(photo_id, row)

    # -- trash and the Lightroom queue ------------------------------------------------

    def record_trashed_files(self, photo_id: int | None,
                             moved_pairs: list[tuple[str, str]]) -> None:
        touched: set[int] = set()
        with self._pool.connection() as conn:
            for orig, trash in moved_pairs:
                touched.update(r["photo_id"] for r in _q_all(conn, """
                    UPDATE photo_files SET rel_path = %(trash)s, trash_orig_rel_path = %(orig)s,
                        is_present = FALSE, updated_at = now()
                    WHERE rel_path = %(orig)s AND trash_orig_rel_path IS NULL
                      AND (%(pid)s::bigint IS NULL OR photo_id = %(pid)s::bigint)
                    RETURNING photo_id""", {"trash": trash, "orig": orig, "pid": photo_id}))
            if touched:
                _q_exec(conn, _REFRESH_IN_TRASH, (sorted(touched),))

    def record_restored_files(self, restored_rel_paths: list[str]) -> None:
        touched: set[int] = set()
        with self._pool.connection() as conn:
            for orig in restored_rel_paths:
                touched.update(r["photo_id"] for r in _q_all(conn, """
                    UPDATE photo_files SET rel_path = trash_orig_rel_path,
                        trash_orig_rel_path = NULL, is_present = TRUE, updated_at = now()
                    WHERE trash_orig_rel_path = %s RETURNING photo_id""", (orig,)))
            if touched:
                _q_exec(conn, _REFRESH_IN_TRASH, (sorted(touched),))

    def enqueue_lr_rejects(self, photo_ids: list[int]) -> list[dict]:
        with self._pool.connection() as conn:
            lr = LrSyncRepository(conn)
            ids = [i for i in (lr.enqueue_reject(pid) for pid in photo_ids) if i is not None]
            rows = _q_all(conn, f"SELECT {', '.join(LR_QUEUE_COLUMNS)} FROM lr_sync_queue "
                                "WHERE id = ANY(%s) ORDER BY id", (ids,)) if ids else []
        return [_view(r, LR_QUEUE_COLUMNS) for r in rows]

    def list_pending_lr_rejects(self) -> list[dict]:
        with self._pool.connection() as conn:
            rows = LrSyncRepository(conn).list_pending()
        return [_view(r, LR_QUEUE_COLUMNS) for r in rows]

    def ack_lr_rejects(self, queue_ids: list[int]) -> int:
        with self._pool.connection() as conn:
            return LrSyncRepository(conn).ack(queue_ids)


# ---------------------------------------------------------------------------
# in memory
# ---------------------------------------------------------------------------

def _now() -> datetime:
    return datetime.now(UTC)


class _LockedStageStateStore:
    def __init__(self) -> None:
        self._rows: dict[tuple[int, str], StageState] = {}
        self._lock = threading.Lock()

    def get(self, photo_id: int, stage: str) -> StageState | None:
        with self._lock:
            return self._rows.get((photo_id, stage))

    def put(self, state: StageState) -> None:
        with self._lock:
            self._rows[(state.photo_id, state.stage)] = state


class InMemoryM0Store:
    """M0Store in dicts, guarded by one lock; safe to share between the worker thread and the
    server. Mirrors PostgresM0Store row for row, including what it refuses to do."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._photo_ids = itertools.count(1)
        self._file_ids = itertools.count(1)
        self._queue_ids = itertools.count(1)
        self._job_seq = itertools.count(1)
        self._photos: dict[int, dict[str, Any]] = {}
        self._photo_by_key: dict[tuple[str, str], int] = {}
        self._files: dict[str, dict[str, Any]] = {}        # rel_path -> photo_files row
        self._exif: dict[int, dict[str, Any]] = {}
        self._marks: dict[int, dict[str, Any]] = {}
        self._cull: dict[int, dict[str, Any]] = {}         # filled by later (M2) stages
        self._lr_queue: dict[int, dict[str, Any]] = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._stage_states = _LockedStageStateStore()

    def close(self) -> None:
        pass

    def stage_state_store(self) -> StageStateStore:
        return self._stage_states

    # -- jobs ------------------------------------------------------------------

    def create_job(self, job_type: str, target_dir: str | None = None, *,
                   job_id: str | None = None) -> dict:
        jid = _as_uuid(job_id) if job_id is not None else uuid.uuid4()
        if jid is None:
            raise ValueError(f"job_id must be a UUID, got {job_id!r}")
        with self._lock:
            if str(jid) in self._jobs:
                raise ValueError(f"job {jid} already exists")
            row = {"id": str(jid), "job_type": job_type, "target_dir": target_dir,
                   "status": JobStatus.QUEUED.value, "stage_current": None, "done_count": 0,
                   "total_count": 0, "error": None, "created_at": _now(), "started_at": None,
                   "finished_at": None, "_seq": next(self._job_seq)}
            self._jobs[row["id"]] = row
            return _view(row, JOB_COLUMNS)

    def get_job(self, job_id: Any) -> dict | None:
        jid = _as_uuid(job_id)
        with self._lock:
            row = self._jobs.get(str(jid)) if jid else None
            return _view(row, JOB_COLUMNS) if row else None

    def list_jobs(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = sorted(self._jobs.values(), key=lambda r: r["_seq"], reverse=True)
            return [_view(r, JOB_COLUMNS) for r in rows[:max(0, limit)]]

    def update_job_progress(self, job_id: Any, *, status: str | None = None,
                            stage_current: str | None = None, done_count: int | None = None,
                            total_count: int | None = None, error: str | None = None) -> None:
        jid = _as_uuid(job_id)
        st = normalize_job_status(status) if status is not None else None
        with self._lock:
            row = self._jobs.get(str(jid)) if jid else None
            if row is None:
                return
            for key, val in (("status", st), ("stage_current", stage_current),
                             ("done_count", done_count), ("total_count", total_count),
                             ("error", error)):
                if val is not None:
                    row[key] = val
            if st == JobStatus.RUNNING:
                row["started_at"] = row["started_at"] or _now()
                row["finished_at"] = None
            elif st in TERMINAL_JOB_STATUSES:
                row["finished_at"] = _now()

    # -- photos and ingest -------------------------------------------------------

    def _files_of(self, photo_id: int) -> list[dict[str, Any]]:
        return [f for f in self._files.values() if f["photo_id"] == photo_id]

    def reconcile_scanned_group(
            self, group: LogicalPhotoGroup) -> tuple[int, LogicalPhotoReconcilePlan]:
        records = _group_records(group)
        with self._lock:
            pid = self._photo_by_key.get((group.rel_dir, group.stem))
            photo = self._photos[pid] if pid is not None else None
            files = [dict(f) for f in self._files_of(pid)] if pid is not None else []
            plan = plan_photo_reconciliation(photo, files, records)
            return self._apply_plan(plan, group.shoot), plan

    def _apply_plan(self, plan: LogicalPhotoReconcilePlan, shoot: str | None) -> int | None:
        """PhotoRepository.apply_plan, in dicts."""
        photo_id = plan.photo_id
        if photo_id is None:
            if not plan.creates_photo:
                return None
            photo_id = next(self._photo_ids)
            self._photos[photo_id] = {
                "id": photo_id, "shoot": shoot or plan.rel_dir.rsplit("/", 1)[-1] or "root",
                "rel_dir": plan.rel_dir, "stem": plan.stem, "capture_time": None,
                "capture_epoch": None, "orient": 0, "preview_cs": None,
                "preview_source_kind": None, "thumb_key": None, "preview_orig_key": None,
                "preview_srgb_key": None, "focus_crop_key": None, "focus_crop_box": None,
                "status": "discovered", "in_trash": False}
            self._photo_by_key[(plan.rel_dir, plan.stem)] = photo_id
        if not plan.has_file_changes:
            return photo_id
        for path in plan.missing_rel_paths:
            row = self._files.get(path)
            if row is not None and row["photo_id"] == photo_id:
                row["is_present"] = False
        for f in (*plan.new_files, *plan.changed_files):
            row = self._files.get(f.rel_path)
            if row is None:
                row = self._files[f.rel_path] = {
                    "id": next(self._file_ids), "photo_id": photo_id, "rel_path": f.rel_path,
                    "trash_orig_rel_path": None}
            row.update(ext=f.ext, file_kind=f.file_kind.value, size_bytes=f.size_bytes,
                       mtime_epoch=f.mtime_epoch, is_present=True)
        if plan.preferred_lr_sync_rel_path:
            self._retarget_pending(photo_id, plan.preferred_lr_sync_rel_path)
        return photo_id

    def _retarget_pending(self, photo_id: int, target: str) -> None:
        for q in self._lr_queue.values():
            if q["photo_id"] == photo_id and q["synced_at"] is None:
                q["target_rel_path"] = target

    def mark_missing_under(self, target_rel_dir: str | None, seen_rel_paths: set[str]) -> int:
        target = normalize_rel_dir(target_rel_dir or "")
        seen = set(seen_rel_paths)
        n = 0
        with self._lock:
            for f in self._files.values():
                rel_dir = self._photos[f["photo_id"]]["rel_dir"]
                inside = (not target or rel_dir == target or rel_dir.startswith(target + "/"))
                if inside and _in_library(f) and f["rel_path"] not in seen:
                    f["is_present"] = False
                    n += 1
        return n

    def _photo(self, photo_id: int) -> dict[str, Any]:
        try:
            return self._photos[photo_id]
        except KeyError:
            raise KeyError(f"no photo {photo_id}") from None

    def save_exif(self, photo_id: int, exif: ExtractedExif) -> None:
        with self._lock:
            photo = self._photo(photo_id)
            self._exif[photo_id] = copy.deepcopy(_exif_row(exif))
            photo.update(capture_time=exif.capture_time_iso, capture_epoch=exif.capture_epoch,
                         orient=exif.orient_flip)

    def save_preview_artifacts(self, photo_id: int, artifacts: BuiltPreviewArtifacts) -> bool:
        kind = PreviewSourceKind(artifacts.source_kind).value
        with self._lock:
            photo = self._photo(photo_id)
            if (photo["preview_source_kind"] == PreviewSourceKind.RAW_NATIVE
                    and photo["preview_orig_key"] and kind != PreviewSourceKind.RAW_NATIVE):
                return False        # §5.1 rule 3: never downgrade a raw_native preview
            photo.update(preview_source_kind=kind, preview_cs=str(artifacts.colorspace),
                         thumb_key=artifacts.thumb_key,
                         preview_orig_key=artifacts.preview_orig_key,
                         preview_srgb_key=artifacts.preview_srgb_key)
            return True

    def save_focus_crop(self, photo_id: int, crop_key: str, crop_box: dict) -> None:
        with self._lock:
            self._photo(photo_id).update(focus_crop_key=crop_key,
                                         focus_crop_box=copy.deepcopy(crop_box))

    def set_photo_status(self, photo_id: int, status: str) -> None:
        with self._lock:
            if photo_id in self._photos:
                self._photos[photo_id]["status"] = status

    # -- queries and marks ---------------------------------------------------------

    def _photo_view(self, photo_id: int) -> dict:
        return copy.deepcopy(_photo_view(
            self._photos[photo_id], self._files_of(photo_id), self._marks.get(photo_id),
            self._cull.get(photo_id), self._exif.get(photo_id)))

    def list_shoots(self) -> list[dict]:
        with self._lock:
            by_shoot: dict[str, list[dict]] = {}
            for p in self._photos.values():
                if not p["in_trash"]:
                    by_shoot.setdefault(p["shoot"], []).append(p)
        out = []
        for shoot in sorted(by_shoot):
            ps = by_shoot[shoot]
            epochs = [p["capture_epoch"] for p in ps if p["capture_epoch"] is not None]
            out.append({"shoot": shoot, "photo_count": len(ps),
                        "preview_count": sum(1 for p in ps if p["preview_orig_key"]),
                        "first_capture_epoch": min(epochs, default=None),
                        "last_capture_epoch": max(epochs, default=None)})
        return out

    def list_photos(self, *, shoot: str | None = None, tier: str | None = None,
                    deletable: bool | None = None, has_companion_non_raw: bool | None = None,
                    has_redundant_arw_dng: bool | None = None, include_trashed: bool = False,
                    limit: int = 200, offset: int = 0) -> list[dict]:
        with self._lock:
            ps = sorted(self._photos.values(), key=lambda p: (
                p["rel_dir"], p["capture_epoch"] is None, p["capture_epoch"] or 0.0, p["stem"]))
            views = [self._photo_view(p["id"]) for p in ps
                     if (include_trashed or not p["in_trash"])
                     and (shoot is None or p["shoot"] == shoot)]
        views = [v for v in views
                 if (tier is None or v["tier"] == tier)
                 and (deletable is None or v["deletable"] == deletable)
                 and (has_companion_non_raw is None
                      or v["has_companion_non_raw"] == has_companion_non_raw)
                 and (has_redundant_arw_dng is None
                      or v["has_redundant_arw_dng_pair"] == has_redundant_arw_dng)]
        start = max(0, int(offset))
        return views[start:start + max(0, int(limit))]

    def get_photo(self, photo_id: int) -> dict | None:
        with self._lock:
            return self._photo_view(photo_id) if photo_id in self._photos else None

    def set_mark(self, photo_id: int, *, user_pick: int | None = None,
                 user_stars: int | None = None) -> dict:
        _validate_mark(user_pick, user_stars)
        with self._lock:
            self._photo(photo_id)
            mark = self._marks.setdefault(photo_id, {
                "user_pick": 0, "user_stars": None, "accepted_suggestion": False})
            if user_pick is not None:
                mark["user_pick"] = user_pick
            if user_stars is not None:
                mark["user_stars"] = user_stars
            mark["updated_at"] = _now()
            return _mark_view(photo_id, mark)

    # -- trash and the Lightroom queue ------------------------------------------------

    def _refresh_in_trash(self, photo_ids: Iterable[int]) -> None:
        for pid in photo_ids:
            files = self._files_of(pid)
            in_library = any(_in_library(f) and f["file_kind"] in _PIXEL_KINDS for f in files)
            trashed = any(f["trash_orig_rel_path"] is not None
                          and f["file_kind"] in _PIXEL_KINDS for f in files)
            self._photos[pid]["in_trash"] = trashed and not in_library

    def record_trashed_files(self, photo_id: int | None,
                             moved_pairs: list[tuple[str, str]]) -> None:
        with self._lock:
            touched: set[int] = set()
            for orig, trash in moved_pairs:
                row = self._files.get(orig)
                if (row is None or row["trash_orig_rel_path"] is not None
                        or (photo_id is not None and row["photo_id"] != photo_id)):
                    continue
                if trash in self._files:
                    raise ValueError(f"photo_files already has a row at {trash!r}")
                del self._files[orig]
                row.update(rel_path=trash, trash_orig_rel_path=orig, is_present=False)
                self._files[trash] = row
                touched.add(row["photo_id"])
            self._refresh_in_trash(touched)

    def record_restored_files(self, restored_rel_paths: list[str]) -> None:
        with self._lock:
            touched: set[int] = set()
            for orig in restored_rel_paths:
                row = next((f for f in self._files.values()
                            if f["trash_orig_rel_path"] == orig), None)
                if row is None:
                    continue
                if orig in self._files:
                    raise ValueError(f"photo_files already has a row at {orig!r}")
                del self._files[row["rel_path"]]
                row.update(rel_path=orig, trash_orig_rel_path=None, is_present=True)
                self._files[orig] = row
                touched.add(row["photo_id"])
            self._refresh_in_trash(touched)

    def enqueue_lr_rejects(self, photo_ids: list[int]) -> list[dict]:
        out = []
        with self._lock:
            for pid in photo_ids:
                cands = sorted((f for f in self._files_of(pid)
                                if _in_library(f) and f["file_kind"] in _PIXEL_KINDS),
                               key=lambda f: (f["file_kind"] != FileKind.DNG, f["rel_path"]))
                if not cands:
                    continue                # LrSyncRepository.enqueue_reject: nothing to flag
                target = cands[0]["rel_path"]
                row = next((q for q in self._lr_queue.values()
                            if q["photo_id"] == pid and q["action"] == LR_ACTION_REJECT_FLAG
                            and q["synced_at"] is None), None)
                if row is None:
                    qid = next(self._queue_ids)
                    row = self._lr_queue[qid] = {
                        "id": qid, "photo_id": pid, "action": LR_ACTION_REJECT_FLAG,
                        "queued_at": _now(), "synced_at": None}
                row["target_rel_path"] = target
                out.append(_view(row, LR_QUEUE_COLUMNS))
        return out

    def list_pending_lr_rejects(self) -> list[dict]:
        with self._lock:
            return [_view(q, LR_QUEUE_COLUMNS) for _, q in sorted(self._lr_queue.items())
                    if q["synced_at"] is None and q["action"] == LR_ACTION_REJECT_FLAG]

    def ack_lr_rejects(self, queue_ids: list[int]) -> int:
        n = 0
        with self._lock:
            for qid in queue_ids:
                q = self._lr_queue.get(qid)
                if q is not None and q["synced_at"] is None:
                    q["synced_at"] = _now()
                    n += 1
        return n


__all__ = [
    "EXIF_COLUMNS",
    "TERMINAL_JOB_STATUSES",
    "InMemoryM0Store",
    "M0Store",
    "PostgresM0Store",
    "normalize_job_status",
]
