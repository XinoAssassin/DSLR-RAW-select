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

import numpy as np
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..common.paths import infer_shoot_name, normalize_rel_dir
from ..common.types import CullTier, FileKind, PreviewSourceKind
from ..db.repos import (
    CULL_COLUMNS,
    FACE_COLUMNS,
    JOB_MODE_CULL,
    LR_ACTION_REJECT_FLAG,
    QUALITY_COLUMNS,
    AnalysisRepository,
    EmbeddingBackendMismatchError,
    JobRepository,
    JobStatus,
    LogicalPhotoReconcilePlan,
    LrSyncRepository,
    PhotoRepository,
    ScannedFileRecord,
    StageRepository,
    check_embed_backend,
    check_job_mode,
    check_track_columns,
    choose_lr_sync_rel_path,
    choose_pixel_file,
    clean_json,
    clean_number,
    embed_backend_key,
    plan_photo_reconciliation,
    split_quality_metrics,
)
from ..imaging import BuiltPreviewArtifacts, HdrRecipe
from ..ingest import ExtractedExif, LogicalPhotoGroup, capture_time_from_raw_tags
from ..pipeline import StageState, StageStateStore
from ..stages import CullFrameDecision, DetectedFaceDiagnostic
from ..stages.cull_engine import CATEGORIES

# exif_meta's typed columns, filled from the ExtractedExif attributes of the same name
EXIF_COLUMNS = ("camera_make", "camera_model", "lens_model", "focal_length_mm", "focal_35mm",
                "shutter_s", "f_number", "iso", "exposure_bias", "gps_lat", "gps_lon",
                "gps_alt", "raw_width", "raw_height")
# the few EXIF values the review UI shows next to a cull verdict
EXIF_SUMMARY_COLUMNS = ("shutter_s", "f_number", "iso", "focal_35mm", "camera_model")

PHOTO_COLUMNS = ("id", "shoot", "rel_dir", "stem", "capture_time", "capture_epoch", "orient",
                 "preview_cs", "preview_source_kind", "thumb_key", "preview_orig_key",
                 "preview_srgb_key", "focus_crop_key", "focus_crop_box", "status", "in_trash",
                 "model_preview_key", "display_source_kind", "model_source_kind",
                 "diagnostic_source_kind", "tone_family", "raw_health", "preview_pipeline_ver")
_PG_PHOTO_SELECT_COLUMNS = (*PHOTO_COLUMNS, "capture_wall_time")
JOB_COLUMNS = ("id", "job_type", "target_dir", "mode", "status", "stage_current", "done_count",
               "total_count", "error", "created_at", "started_at", "finished_at")
LR_QUEUE_COLUMNS = ("id", "photo_id", "target_rel_path", "action", "queued_at", "synced_at")
HDR_RECIPE_COLUMNS = ("photo_id", "preset", "params", "updated_at", "last_exported_at",
                      "last_export_relpath")
_CULL_COLUMNS = ("scene_category", "group_id", "tier", "deletable", "stars", "quality_pct",
                 "reasons")
# the per-face values the faces table has no column for; kept in quality_metrics.extra
_FACES_EXTRA = "faces_extra"
_FACE_EXTRA_FIELDS = ("eye_center_xy_norm", "inner_clip_hi", "preview_face_mean")
_IGNORE_EYES = "ignore_eyes"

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


def _under(rel_dir: str, prefix: str) -> bool:
    """rel_dir lies strictly below prefix ('' = the media root)."""
    return rel_dir != prefix and (not prefix or rel_dir.startswith(prefix + "/"))


def _in_library(f: Mapping[str, Any]) -> bool:
    """Present at its place in the library (not gone, not in the trash)."""
    return bool(f["is_present"]) and f.get("trash_orig_rel_path") is None


def _main_face_view(faces: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Box and eye summary of face 0 (the largest) from faces rows, for the review UI."""
    if not faces:
        return None
    f = min(faces, key=lambda r: r["face_idx"])
    return {"bbox_norm": [float(v) for v in f["bbox_norm"]], "det_score": f["det_score"],
            "width_ratio": f["width_ratio"], "blink_score": f["blink_score"],
            "ear_min": f["ear_min"], "eye_sharpness_min": f["eye_sharpness_min"],
            "eye_sharpness_max": f["eye_sharpness_max"], "face_count": len(faces)}


def _cull_view(cull: Mapping[str, Any]) -> dict[str, Any]:
    return {c: _jsonable(cull.get(c)) for c in CULL_COLUMNS} | {
        "category_manual": bool(cull.get("category_manual") or False),
        "deletable": bool(cull.get("deletable") or False),
        "reasons": list(cull.get("reasons") or [])}


def _photo_view(photo: Mapping[str, Any], files: Iterable[Mapping[str, Any]],
                mark: Mapping[str, Any] | None, cull: Mapping[str, Any] | None,
                exif: Mapping[str, Any] | None,
                faces: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """The one photo shape both stores return. The §5.1 flags are derived from the files the
    same way plan_photo_reconciliation derives them. The cull verdict is there twice: flat
    (the M0 keys) and as `cull` (None before the first cull)."""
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
    out["capture_time"] = (
        photo.get("capture_wall_time")
        or capture_time_from_raw_tags((exif or {}).get("raw_tags"))
        or _jsonable(photo.get("capture_time"))
    )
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
    out["cull"] = _cull_view(cull) if cull is not None else None
    cull = cull or {}
    for c in _CULL_COLUMNS:
        out["model_stars" if c == "stars" else c] = _jsonable(cull.get(c))
    out["scene_id"] = cull.get("scene_id")
    out["category_manual"] = bool(cull.get("category_manual") or False)
    out["deletable"] = bool(cull.get("deletable") or False)
    out["reasons"] = list(cull.get("reasons") or [])
    out["exif"] = ({c: exif.get(c) for c in EXIF_COLUMNS} if exif is not None else None)
    out["exif_summary"] = ({c: exif.get(c) for c in EXIF_SUMMARY_COLUMNS}
                           if exif is not None else None)
    out["main_face"] = _main_face_view(faces)
    return out


def _mark_view(photo_id: int, mark: Mapping[str, Any]) -> dict[str, Any]:
    return {"photo_id": photo_id, "user_pick": int(mark["user_pick"]),
            "user_stars": mark.get("user_stars"),
            "accepted_suggestion": bool(mark.get("accepted_suggestion") or False),
            "updated_at": _jsonable(mark.get("updated_at"))}


def _hdr_recipe_view(row: Mapping[str, Any]) -> dict[str, Any]:
    out = _view(row, HDR_RECIPE_COLUMNS)
    out["params"] = copy.deepcopy(dict(row.get("params") or {}))
    return out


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
# M2 rows: faces, cull decisions, quality metrics
# ---------------------------------------------------------------------------

def _face_row(face: DetectedFaceDiagnostic) -> dict[str, Any]:
    """A faces row (FACE_COLUMNS) from a detection."""
    row = {c: clean_number(getattr(face, c)) for c in FACE_COLUMNS
           if c not in ("bbox_norm", "thumb_gray")}
    row["face_idx"] = int(face.face_idx)
    row["bbox_norm"] = [float(v) for v in face.bbox_norm]
    row["thumb_gray"] = bytes(face.thumb_gray) if face.thumb_gray else None
    return row


def _face_extra(face: DetectedFaceDiagnostic) -> dict[str, Any]:
    return clean_json({"face_idx": int(face.face_idx),
                       **{k: getattr(face, k) for k in _FACE_EXTRA_FIELDS}})


def _face_from(row: Mapping[str, Any], extra: Mapping[str, Any] | None) -> DetectedFaceDiagnostic:
    """DetectedFaceDiagnostic back from a faces row and its faces_extra entry."""
    extra = extra or {}
    x, y, w, h = (float(v) for v in row["bbox_norm"])
    eye = extra.get("eye_center_xy_norm") or (x + w / 2, y + h * 0.4)
    thumb = row.get("thumb_gray")
    return DetectedFaceDiagnostic(
        face_idx=int(row["face_idx"]), bbox_norm=(x, y, w, h),
        det_score=float(row["det_score"]), width_ratio=float(row["width_ratio"]),
        eye_center_xy_norm=(float(eye[0]), float(eye[1])),
        **{c: row.get(c) for c in FACE_COLUMNS if c not in (
            "face_idx", "bbox_norm", "det_score", "width_ratio", "thumb_gray")},
        thumb_gray=bytes(thumb) if thumb else b"",
        inner_clip_hi=extra.get("inner_clip_hi"),
        preview_face_mean=extra.get("preview_face_mean"))


def _faces_by_photo(rows: Iterable[Mapping[str, Any]],
                    quality: Mapping[int, Mapping[str, Any]]
                    ) -> dict[int, list[DetectedFaceDiagnostic]]:
    out: dict[int, list[DetectedFaceDiagnostic]] = {}
    for r in sorted(rows, key=lambda r: (r["photo_id"], r["face_idx"])):
        extras = {e.get("face_idx"): e
                  for e in (quality.get(r["photo_id"]) or {}).get(_FACES_EXTRA) or []}
        out.setdefault(r["photo_id"], []).append(_face_from(r, extras.get(r["face_idx"])))
    return out


def _cull_row(d: CullFrameDecision) -> dict[str, Any]:
    return {"photo_id": int(d.photo_id), "scene_id": d.scene_id,
            "scene_category": d.scene_category, "category_manual": bool(d.category_manual),
            "group_id": d.group_id, "tier": CullTier(d.tier).value,
            "deletable": bool(d.deletable), "stars": int(d.stars),
            "quality_pct": clean_number(float(d.quality_pct)), "reasons": list(d.reasons)}


def _check_category(category: str) -> str:
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES}, got {category!r}")
    return category


def _unit_query(query_vec: Any) -> np.ndarray:
    q = np.asarray(query_vec, np.float32).ravel()
    if q.size == 0 or not np.isfinite(q).all():
        raise ValueError("query vector must be a non-empty finite 1-D vector")
    return q


def ignore_eyes_opt(opts: Mapping[str, str]) -> bool:
    """shoot_opts 'ignore_eyes' as a bool ('true' / '1' / 'yes' are on)."""
    return str(opts.get(_IGNORE_EYES, "")).strip().lower() in ("true", "1", "yes", "on")


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class M0Store(Protocol):
    # jobs
    def create_job(self, job_type: str, target_dir: str | None = None, *,
                   job_id: str | None = None, mode: str = JOB_MODE_CULL) -> dict: ...
    def get_job(self, job_id: Any) -> dict | None: ...
    def list_jobs(self, limit: int = 50, *, status: str | None = None) -> list[dict]: ...
    def update_job_progress(self, job_id: Any, *, status: str | None = None,
                            stage_current: str | None = None, done_count: int | None = None,
                            total_count: int | None = None, error: str | None = None) -> bool: ...
    def cancel_job(self, job_id: Any) -> dict: ...
    def cancel_queued_jobs(self) -> list[str]: ...

    # photos and ingest
    def reconcile_scanned_group(
        self, group: LogicalPhotoGroup) -> tuple[int, LogicalPhotoReconcilePlan]: ...
    def mark_missing_under(self, target_rel_dir: str | None, seen_rel_paths: set[str], *,
                           recursive: bool = True) -> int: ...
    def folder_progress_counts(
        self, rel_dir_prefix: str | None = None) -> dict[str, dict[str, int]]: ...
    def save_exif(self, photo_id: int, exif: ExtractedExif) -> None: ...
    def save_preview_artifacts(self, photo_id: int, artifacts: BuiltPreviewArtifacts) -> bool: ...
    def save_focus_crop(self, photo_id: int, crop_key: str, crop_box: dict) -> None: ...
    def set_photo_status(self, photo_id: int, status: str) -> None: ...

    # queries and marks
    def list_shoots(self) -> list[dict]: ...
    def list_photos(self, *, shoot: str | None = None, tier: str | None = None,
                    deletable: bool | None = None, has_companion_non_raw: bool | None = None,
                    has_redundant_arw_dng: bool | None = None, include_trashed: bool = False,
                    include_missing: bool = False, limit: int = 200,
                    offset: int = 0) -> list[dict]: ...
    def get_photo(self, photo_id: int) -> dict | None: ...
    def set_mark(self, photo_id: int, *, user_pick: int | None = None,
                 user_stars: int | None = None,
                 accepted_suggestion: bool | None = None) -> dict: ...

    # trash and the Lightroom queue
    def record_trashed_files(self, photo_id: int | None,
                             moved_pairs: list[tuple[str, str]]) -> None: ...
    def record_restored_files(self, restored_rel_paths: list[str]) -> None: ...
    def enqueue_lr_rejects(self, photo_ids: list[int]) -> list[dict]: ...
    def list_pending_lr_rejects(self) -> list[dict]: ...
    def ack_lr_rejects(self, queue_ids: list[int]) -> int: ...

    # M2: pixel tracks, embeddings, faces, metrics, cull (docs/architecture.md §5.2b, §5.3)
    def save_photo_tracks(self, photo_id: int, **fields: Any) -> None: ...
    def save_embeddings(self, model: str, version: str, backend: str, dim: int,
                        items: list[tuple[int, list[float]]]) -> int: ...
    def get_embeddings_for_shoot(self, shoot: str, model: str) -> dict[int, np.ndarray]: ...
    def missing_embeddings(self, model: str, photo_ids: Sequence[int]) -> list[int]: ...
    def save_faces(self, photo_id: int, faces: list[DetectedFaceDiagnostic]) -> None: ...
    def get_faces_for_shoot(self, shoot: str) -> dict[int, list[DetectedFaceDiagnostic]]: ...
    def save_quality_metrics(self, photo_id: int, metrics: dict) -> None: ...
    def get_quality_metrics(self, photo_id: int) -> dict | None: ...
    def get_quality_metrics_for_shoot(self, shoot: str) -> dict[int, dict]: ...
    def save_cull_decisions(self, decisions: list[CullFrameDecision]) -> int: ...
    def get_cull_results_for_shoot(self, shoot: str) -> dict[int, dict]: ...
    def list_cull_frames(self, shoot: str) -> list[dict]: ...
    def get_shoot_opts(self, shoot: str) -> dict[str, str]: ...
    def set_shoot_opt(self, shoot: str, k: str, v: str) -> None: ...
    def set_scene_manual_category(self, shoot: str, scene_id: str, category: str) -> int: ...
    def search_by_embedding(self, model: str, query_vec: list[float], *,
                            shoot: str | None = None, category: str | None = None,
                            tier: str | None = None, limit: int = 50) -> list[dict]: ...

    # M4: HDR recipes and exports (docs/hdr-export-plan.md §3)
    def get_hdr_recipe(self, photo_id: int) -> dict | None: ...
    def save_hdr_recipe(self, photo_id: int, params: Mapping[str, Any],
                        preset: str | None = None) -> dict: ...
    def delete_hdr_recipe(self, photo_id: int) -> bool: ...
    def mark_hdr_exported(self, photo_id: int, relpath: str) -> dict: ...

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
                   job_id: str | None = None, mode: str = JOB_MODE_CULL) -> dict:
        jid = _as_uuid(job_id) if job_id is not None else None
        if job_id is not None and jid is None:
            raise ValueError(f"job_id must be a UUID, got {job_id!r}")
        with self._pool.connection() as conn:
            return self._job_view(JobRepository(conn).create(job_type, target_dir, job_id=jid,
                                                             mode=mode))

    def get_job(self, job_id: Any) -> dict | None:
        jid = _as_uuid(job_id)
        if jid is None:
            return None
        with self._pool.connection() as conn:
            row = JobRepository(conn).get(jid)
        return self._job_view(row) if row else None

    def list_jobs(self, limit: int = 50, *, status: str | None = None) -> list[dict]:
        st = normalize_job_status(status) if status is not None else None
        with self._pool.connection() as conn:
            return [self._job_view(r) for r in JobRepository(conn).list_recent(limit, st)]

    def cancel_job(self, job_id: Any) -> dict:
        """queued -> cancelled. KeyError when there is no such job, ValueError when it is not
        queued (a running job is not interrupted)."""
        jid = _as_uuid(job_id)
        if jid is None:
            raise KeyError(f"no job {job_id}")
        with self._pool.connection() as conn:
            jobs = JobRepository(conn)
            row = jobs.cancel_if_queued(jid)
            if row is not None:
                return self._job_view(row)
            existing = jobs.get(jid)
        if existing is None:
            raise KeyError(f"no job {job_id}")
        raise ValueError(f"job {job_id} is {existing.status}, only a queued job can be cancelled")

    def cancel_queued_jobs(self) -> list[str]:
        with self._pool.connection() as conn:
            return [str(i) for i in JobRepository(conn).cancel_all_queued()]

    def update_job_progress(self, job_id: Any, *, status: str | None = None,
                            stage_current: str | None = None, done_count: int | None = None,
                            total_count: int | None = None, error: str | None = None) -> bool:
        jid = _as_uuid(job_id)
        if jid is None:
            return False
        st = normalize_job_status(status) if status is not None else None
        with self._pool.connection() as conn:
            return _q_exec(conn, """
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
                WHERE id = %(id)s AND status <> 'cancelled'""",
                {"st": st, "stage": stage_current, "done": done_count, "total": total_count,
                 "error": error, "terminal": sorted(TERMINAL_JOB_STATUSES), "id": jid}) > 0

    # -- photos and ingest -------------------------------------------------------

    def reconcile_scanned_group(
            self, group: LogicalPhotoGroup) -> tuple[int, LogicalPhotoReconcilePlan]:
        with self._pool.connection() as conn:
            return PhotoRepository(conn).reconcile(
                _group_records(group), rel_dir=group.rel_dir, stem=group.stem,
                shoot=group.shoot)

    def mark_missing_under(self, target_rel_dir: str | None, seen_rel_paths: set[str], *,
                           recursive: bool = True) -> int:
        with self._pool.connection() as conn:
            return PhotoRepository(conn).mark_missing_under(
                normalize_rel_dir(target_rel_dir or ""), seen_rel_paths, recursive=recursive)

    def folder_progress_counts(
            self, rel_dir_prefix: str | None = None) -> dict[str, dict[str, int]]:
        """{rel_dir: {indexed_count, culled_count}} of the photos in the library (not in trash
        and with a present pixel file), under rel_dir_prefix (itself included) or the whole
        library. Indexed = has a preview or was ingested; culled = has a cull_results row.
        One grouped query."""
        prefix = normalize_rel_dir(rel_dir_prefix or "")
        with self._pool.connection() as conn:
            rows = _q_all(conn, f"""
                SELECT p.rel_dir,
                       count(*) FILTER (WHERE p.preview_orig_key IS NOT NULL
                                           OR p.status = 'ingested') AS indexed_count,
                       count(cr.photo_id) AS culled_count
                FROM photos p LEFT JOIN cull_results cr ON cr.photo_id = p.id
                WHERE NOT p.in_trash AND {_HAS_PIXEL}
                  AND (%(p)s::text = '' OR p.rel_dir = %(p)s::text
                       OR starts_with(p.rel_dir, %(p)s::text || '/'))
                GROUP BY p.rel_dir""", {"p": prefix})
        return {r["rel_dir"]: {"indexed_count": int(r["indexed_count"]),
                               "culled_count": int(r["culled_count"])} for r in rows}

    def save_exif(self, photo_id: int, exif: ExtractedExif) -> None:
        with self._pool.connection() as conn:
            photos = PhotoRepository(conn)
            photos.upsert_exif(photo_id, _exif_row(exif))
            photos.set_capture(photo_id, _capture_datetime(exif.capture_time_iso),
                               exif.capture_epoch, orient=exif.orient_flip,
                               capture_wall_time=exif.capture_time_iso)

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
            rows = _q_all(conn, f"""
                SELECT p.shoot, count(*) AS photo_count,
                       count(p.preview_orig_key) AS preview_count,
                       min(p.capture_epoch) AS first_capture_epoch,
                       max(p.capture_epoch) AS last_capture_epoch
                FROM photos p WHERE NOT p.in_trash AND {_HAS_PIXEL}
                GROUP BY p.shoot ORDER BY p.shoot""")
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
        missing_wall_ids = [p["id"] for p in photos if not p.get("capture_wall_time")]
        wall_fallbacks: dict[int, str | None] = {}
        if missing_wall_ids:
            wall_fallbacks = {
                r["photo_id"]: capture_time_from_raw_tags(r.get("raw_tags"))
                for r in _q_all(
                    conn,
                    "SELECT photo_id, raw_tags FROM exif_meta WHERE photo_id = ANY(%s)",
                    (missing_wall_ids,),
                )
            }
        faces: dict[int, list[dict]] = {}
        for f in AnalysisRepository(conn).faces(photo_ids=ids):
            faces.setdefault(f["photo_id"], []).append(f)
        out = []
        for p in photos:
            pid = p["id"]
            if not p.get("capture_wall_time") and wall_fallbacks.get(pid):
                p = {**p, "capture_wall_time": wall_fallbacks[pid]}
            out.append(_photo_view(p, files[pid], marks.get(pid), culls.get(pid),
                                   exifs.get(pid), faces.get(pid, ())))
        return out

    def list_photos(self, *, shoot: str | None = None, tier: str | None = None,
                    deletable: bool | None = None, has_companion_non_raw: bool | None = None,
                    has_redundant_arw_dng: bool | None = None, include_trashed: bool = False,
                    include_missing: bool = False, limit: int = 200,
                    offset: int = 0) -> list[dict]:
        cols = ", ".join(f"p.{c}" for c in _PG_PHOTO_SELECT_COLUMNS)
        with self._pool.connection() as conn:
            photos = _q_all(conn, f"""
                SELECT {cols} FROM photos p LEFT JOIN cull_results c ON c.photo_id = p.id
                WHERE (%(shoot)s::text IS NULL OR p.shoot = %(shoot)s::text)
                  AND (%(tier)s::text IS NULL OR c.tier = %(tier)s::text)
                  AND (%(del)s::boolean IS NULL
                       OR COALESCE(c.deletable, FALSE) = %(del)s::boolean)
                  AND (%(trash)s::boolean OR NOT p.in_trash)
                  AND (%(trash)s::boolean OR %(missing)s::boolean OR {_HAS_PIXEL})
                  AND (%(comp)s::boolean IS NULL
                       OR ({_HAS_PIXEL} AND {_HAS_COMPANION}) = %(comp)s::boolean)
                  AND (%(pair)s::boolean IS NULL
                       OR ({_HAS_RAW} AND {_HAS_DNG}) = %(pair)s::boolean)
                ORDER BY p.rel_dir, p.capture_epoch NULLS LAST, p.stem
                LIMIT %(limit)s OFFSET %(offset)s""",
                {"shoot": shoot, "tier": tier, "del": deletable, "trash": include_trashed,
                 "missing": include_missing, "comp": has_companion_non_raw,
                 "pair": has_redundant_arw_dng, "limit": max(0, int(limit)),
                 "offset": max(0, int(offset))})
            return self._views(conn, photos)

    def get_photo(self, photo_id: int) -> dict | None:
        with self._pool.connection() as conn:
            row = _q_one(
                conn,
                f"SELECT {', '.join(_PG_PHOTO_SELECT_COLUMNS)} FROM photos WHERE id = %s",
                (photo_id,),
            )
            return self._views(conn, [row])[0] if row else None

    def set_mark(self, photo_id: int, *, user_pick: int | None = None,
                 user_stars: int | None = None,
                 accepted_suggestion: bool | None = None) -> dict:
        _validate_mark(user_pick, user_stars)
        eff_acc = (bool(accepted_suggestion) if accepted_suggestion is not None
                   else (False if user_pick is not None else None))
        with self._pool.connection() as conn:
            if _q_one(conn, "SELECT id FROM photos WHERE id = %s", (photo_id,)) is None:
                raise KeyError(f"no photo {photo_id}")
            row = _q_one(conn, """
                INSERT INTO marks (photo_id, user_pick, user_stars, accepted_suggestion)
                VALUES (%(id)s, COALESCE(%(pick)s::smallint, 0),
                        NULLIF(%(stars)s::smallint, 0),
                        COALESCE(%(acc)s::boolean, FALSE))
                ON CONFLICT (photo_id) DO UPDATE SET
                    user_pick = COALESCE(%(pick)s::smallint, marks.user_pick),
                    user_stars = CASE
                        WHEN %(stars)s::smallint IS NULL THEN marks.user_stars
                        WHEN %(stars)s::smallint = 0 THEN NULL
                        ELSE %(stars)s::smallint
                    END,
                    accepted_suggestion = COALESCE(%(acc)s::boolean, marks.accepted_suggestion),
                    updated_at = now()
                RETURNING user_pick, user_stars, accepted_suggestion, updated_at""",
                {"id": photo_id, "pick": user_pick, "stars": user_stars, "acc": eff_acc})
            if user_pick in (0, 1):
                LrSyncRepository(conn).cancel(photo_id)
        return _mark_view(photo_id, row)

    # -- trash and the Lightroom queue ------------------------------------------------

    def record_trashed_files(self, photo_id: int | None,
                             moved_pairs: list[tuple[str, str]]) -> None:
        touched: set[int] = set()
        with self._pool.connection() as conn:
            for orig, trash in moved_pairs:
                stale = _q_all(conn, """
                    DELETE FROM photo_files
                    WHERE rel_path = %(trash)s AND trash_orig_rel_path IS NOT NULL
                    RETURNING photo_id""", {"trash": trash})
                touched.update(r["photo_id"] for r in stale)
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

    # -- M2 ------------------------------------------------------------------------------

    def save_photo_tracks(self, photo_id: int, **fields: Any) -> None:
        with self._pool.connection() as conn:
            PhotoRepository(conn).set_tracks(photo_id, fields)

    def save_embeddings(self, model: str, version: str, backend: str, dim: int,
                        items: list[tuple[int, list[float]]]) -> int:
        items = _checked_vectors(dim, items)
        with self._pool.connection() as conn:
            return StageRepository(conn).put_embeddings(model, version, backend, items)

    def get_embeddings_for_shoot(self, shoot: str, model: str) -> dict[int, np.ndarray]:
        with self._pool.connection() as conn:
            return AnalysisRepository(conn).embeddings_for_shoot(model, shoot)

    def missing_embeddings(self, model: str, photo_ids: Sequence[int]) -> list[int]:
        with self._pool.connection() as conn:
            return AnalysisRepository(conn).missing_embeddings(model, photo_ids)

    def save_faces(self, photo_id: int, faces: list[DetectedFaceDiagnostic]) -> None:
        with self._pool.connection() as conn:
            repo = AnalysisRepository(conn)
            repo.replace_faces(photo_id, [_face_row(f) for f in faces])
            repo.upsert_quality_metrics(photo_id, {_FACES_EXTRA: [_face_extra(f) for f in faces]})

    def get_faces_for_shoot(self, shoot: str) -> dict[int, list[DetectedFaceDiagnostic]]:
        with self._pool.connection() as conn:
            repo = AnalysisRepository(conn)
            return _faces_by_photo(repo.faces(shoot=shoot), repo.quality_metrics(shoot=shoot))

    def save_quality_metrics(self, photo_id: int, metrics: dict) -> None:
        with self._pool.connection() as conn:
            AnalysisRepository(conn).upsert_quality_metrics(photo_id, metrics)

    def get_quality_metrics(self, photo_id: int) -> dict | None:
        with self._pool.connection() as conn:
            return AnalysisRepository(conn).quality_metrics(photo_ids=[photo_id]).get(photo_id)

    def get_quality_metrics_for_shoot(self, shoot: str) -> dict[int, dict]:
        with self._pool.connection() as conn:
            return AnalysisRepository(conn).quality_metrics(shoot=shoot)

    def save_cull_decisions(self, decisions: list[CullFrameDecision]) -> int:
        rows = [_cull_row(d) for d in decisions]
        non_deletable_ids = [r["photo_id"] for r in rows if not r["deletable"]]
        with self._pool.connection() as conn:
            count = AnalysisRepository(conn).upsert_cull(rows)
            if non_deletable_ids:
                released = _q_all(conn, """
                    UPDATE marks
                    SET user_pick = 0, accepted_suggestion = FALSE, updated_at = now()
                    WHERE photo_id = ANY(%s) AND accepted_suggestion AND user_pick = -1
                    RETURNING photo_id""", (non_deletable_ids,))
                if released:
                    lr = LrSyncRepository(conn)
                    for r in released:
                        lr.cancel(r["photo_id"])
            return count

    def get_cull_results_for_shoot(self, shoot: str) -> dict[int, dict]:
        with self._pool.connection() as conn:
            rows = AnalysisRepository(conn).cull_results(shoot)
        return {pid: _cull_view(r) for pid, r in rows.items()}

    def list_cull_frames(self, shoot: str) -> list[dict]:
        with self._pool.connection() as conn:
            return AnalysisRepository(conn).cull_frames(shoot)

    def get_shoot_opts(self, shoot: str) -> dict[str, str]:
        with self._pool.connection() as conn:
            return AnalysisRepository(conn).shoot_opts(shoot)

    def set_shoot_opt(self, shoot: str, k: str, v: str) -> None:
        with self._pool.connection() as conn:
            AnalysisRepository(conn).set_shoot_opt(shoot, k, str(v))

    def set_scene_manual_category(self, shoot: str, scene_id: str, category: str) -> int:
        _check_category(category)
        with self._pool.connection() as conn:
            return AnalysisRepository(conn).set_scene_category(shoot, scene_id, category)

    def search_by_embedding(self, model: str, query_vec: list[float], *,
                            shoot: str | None = None, category: str | None = None,
                            tier: str | None = None, limit: int = 50) -> list[dict]:
        q = _unit_query(query_vec)
        with self._pool.connection() as conn:
            hits = AnalysisRepository(conn).search(model, q, shoot=shoot, category=category,
                                                   tier=tier, limit=limit)
            if not hits:
                return []
            ids = [h["photo_id"] for h in hits]
            rows = {r["id"]: r for r in _q_all(
                conn,
                f"SELECT {', '.join(_PG_PHOTO_SELECT_COLUMNS)} FROM photos WHERE id = ANY(%s)",
                (ids,))}
            views = self._views(conn, [rows[i] for i in ids if i in rows])
        scores = {h["photo_id"]: float(h["score"]) for h in hits}
        return [{**v, "score": scores[v["id"]]} for v in views]

    # -- M4: HDR recipes -------------------------------------------------------------------

    _HDR_RETURNING = f"RETURNING {', '.join(HDR_RECIPE_COLUMNS)}"

    def get_hdr_recipe(self, photo_id: int) -> dict | None:
        with self._pool.connection() as conn:
            row = _q_one(conn, f"SELECT {', '.join(HDR_RECIPE_COLUMNS)} FROM hdr_recipes "
                               "WHERE photo_id = %s", (photo_id,))
        return _hdr_recipe_view(row) if row else None

    def save_hdr_recipe(self, photo_id: int, params: Mapping[str, Any],
                        preset: str | None = None) -> dict:
        """Upsert the recipe; the export bookkeeping of an existing row is kept."""
        with self._pool.connection() as conn:
            if _q_one(conn, "SELECT id FROM photos WHERE id = %s", (photo_id,)) is None:
                raise KeyError(f"no photo {photo_id}")
            row = _q_one(conn, f"""
                INSERT INTO hdr_recipes (photo_id, preset, params)
                VALUES (%(id)s, %(preset)s, %(params)s)
                ON CONFLICT (photo_id) DO UPDATE SET preset = EXCLUDED.preset,
                    params = EXCLUDED.params, updated_at = now()
                {self._HDR_RETURNING}""",
                {"id": photo_id, "preset": preset, "params": Jsonb(clean_json(dict(params)))})
        return _hdr_recipe_view(row)

    def delete_hdr_recipe(self, photo_id: int) -> bool:
        with self._pool.connection() as conn:
            return _q_exec(conn, "DELETE FROM hdr_recipes WHERE photo_id = %s",
                           (photo_id,)) > 0

    def mark_hdr_exported(self, photo_id: int, relpath: str) -> dict:
        """Record an export; a photo exported without a saved recipe gets the default one,
        which is what the export rendered."""
        with self._pool.connection() as conn:
            if _q_one(conn, "SELECT id FROM photos WHERE id = %s", (photo_id,)) is None:
                raise KeyError(f"no photo {photo_id}")
            row = _q_one(conn, f"""
                INSERT INTO hdr_recipes (photo_id, preset, params, last_exported_at,
                                         last_export_relpath)
                VALUES (%(id)s, NULL, %(params)s, now(), %(rel)s)
                ON CONFLICT (photo_id) DO UPDATE SET last_exported_at = now(),
                    last_export_relpath = EXCLUDED.last_export_relpath
                {self._HDR_RETURNING}""",
                {"id": photo_id, "params": Jsonb(HdrRecipe().to_dict()), "rel": relpath})
        return _hdr_recipe_view(row)


def _checked_vectors(dim: int, items: Iterable[tuple[int, Any]]) -> list[tuple[int, Any]]:
    out = []
    for photo_id, vec in items:
        n = int(np.asarray(vec).size)
        if n != int(dim):
            raise ValueError(f"photo {photo_id}: {n}-d vector, the batch says dim={dim}")
        out.append((int(photo_id), vec))
    return out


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
        self._cull: dict[int, dict[str, Any]] = {}
        self._lr_queue: dict[int, dict[str, Any]] = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._stage_states = _LockedStageStateStore()
        # M2: (photo_id, model) -> row with a float16 vec, as halfvec stores it
        self._embeddings: dict[tuple[int, str], dict[str, Any]] = {}
        self._meta: dict[str, str] = {}
        self._faces: dict[int, list[dict[str, Any]]] = {}
        self._quality: dict[int, dict[str, Any]] = {}    # {"cols": {...}, "extra": {...}}
        self._shoot_opts: dict[str, dict[str, str]] = {}
        self._hdr: dict[int, dict[str, Any]] = {}          # hdr_recipes rows

    def close(self) -> None:
        pass

    def stage_state_store(self) -> StageStateStore:
        return self._stage_states

    # -- jobs ------------------------------------------------------------------

    def create_job(self, job_type: str, target_dir: str | None = None, *,
                   job_id: str | None = None, mode: str = JOB_MODE_CULL) -> dict:
        jid = _as_uuid(job_id) if job_id is not None else uuid.uuid4()
        if jid is None:
            raise ValueError(f"job_id must be a UUID, got {job_id!r}")
        check_job_mode(mode)
        with self._lock:
            if str(jid) in self._jobs:
                raise ValueError(f"job {jid} already exists")
            row = {"id": str(jid), "job_type": job_type, "target_dir": target_dir,
                   "mode": mode, "status": JobStatus.QUEUED.value, "stage_current": None,
                   "done_count": 0, "total_count": 0, "error": None, "created_at": _now(),
                   "started_at": None,
                   "finished_at": None, "_seq": next(self._job_seq)}
            self._jobs[row["id"]] = row
            return _view(row, JOB_COLUMNS)

    def get_job(self, job_id: Any) -> dict | None:
        jid = _as_uuid(job_id)
        with self._lock:
            row = self._jobs.get(str(jid)) if jid else None
            return _view(row, JOB_COLUMNS) if row else None

    def list_jobs(self, limit: int = 50, *, status: str | None = None) -> list[dict]:
        st = normalize_job_status(status) if status is not None else None
        with self._lock:
            rows = sorted(
                (r for r in self._jobs.values() if st is None or r["status"] == st),
                key=lambda r: (
                    r["status"] == JobStatus.RUNNING.value,
                    r["status"] == JobStatus.QUEUED.value,
                    r["_seq"],
                ),
                reverse=True,
            )
            return [_view(r, JOB_COLUMNS) for r in rows[:max(0, limit)]]

    def cancel_job(self, job_id: Any) -> dict:
        jid = _as_uuid(job_id)
        with self._lock:
            row = self._jobs.get(str(jid)) if jid else None
            if row is None:
                raise KeyError(f"no job {job_id}")
            if row["status"] != JobStatus.QUEUED.value:
                raise ValueError(f"job {job_id} is {row['status']}, "
                                 "only a queued job can be cancelled")
            row.update(status=JobStatus.CANCELLED.value, finished_at=_now())
            return _view(row, JOB_COLUMNS)

    def cancel_queued_jobs(self) -> list[str]:
        with self._lock:
            rows = sorted((r for r in self._jobs.values()
                           if r["status"] == JobStatus.QUEUED.value), key=lambda r: r["_seq"])
            now = _now()
            for r in rows:
                r.update(status=JobStatus.CANCELLED.value, finished_at=now)
            return [r["id"] for r in rows]

    def update_job_progress(self, job_id: Any, *, status: str | None = None,
                            stage_current: str | None = None, done_count: int | None = None,
                            total_count: int | None = None, error: str | None = None) -> bool:
        jid = _as_uuid(job_id)
        st = normalize_job_status(status) if status is not None else None
        with self._lock:
            row = self._jobs.get(str(jid)) if jid else None
            if row is None or row["status"] == JobStatus.CANCELLED.value:
                return False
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
            return True

    # -- photos and ingest -------------------------------------------------------

    def _files_of(self, photo_id: int) -> list[dict[str, Any]]:
        return [f for f in self._files.values() if f["photo_id"] == photo_id]

    def _has_present_pixel(self, photo_id: int) -> bool:
        return any(
            _in_library(f) and f["file_kind"] in _PIXEL_KINDS
            for f in self._files_of(photo_id)
        )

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
                "id": photo_id, "shoot": shoot or infer_shoot_name(plan.rel_dir),
                "rel_dir": plan.rel_dir, "stem": plan.stem, "capture_time": None,
                "capture_wall_time": None,
                "capture_epoch": None, "orient": 0, "preview_cs": None,
                "preview_source_kind": None, "thumb_key": None, "preview_orig_key": None,
                "preview_srgb_key": None, "focus_crop_key": None, "focus_crop_box": None,
                "status": "discovered", "in_trash": False, "model_preview_key": None,
                "display_source_kind": None, "model_source_kind": None,
                "diagnostic_source_kind": None, "tone_family": None, "raw_health": "ok",
                "preview_pipeline_ver": 2}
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
        if plan.preferred_pixel_file is not None:
            self._photos[photo_id]["in_trash"] = False
        return photo_id

    def _retarget_pending(self, photo_id: int, target: str) -> None:
        for q in self._lr_queue.values():
            if q["photo_id"] == photo_id and q["synced_at"] is None:
                q["target_rel_path"] = target

    def mark_missing_under(self, target_rel_dir: str | None, seen_rel_paths: set[str], *,
                           recursive: bool = True) -> int:
        target = normalize_rel_dir(target_rel_dir or "")
        seen = set(seen_rel_paths)
        n = 0
        with self._lock:
            for f in self._files.values():
                rel_dir = self._photos[f["photo_id"]]["rel_dir"]
                inside = rel_dir == target or (recursive and _under(rel_dir, target))
                if inside and _in_library(f) and f["rel_path"] not in seen:
                    f["is_present"] = False
                    n += 1
        return n

    def folder_progress_counts(
            self, rel_dir_prefix: str | None = None) -> dict[str, dict[str, int]]:
        prefix = normalize_rel_dir(rel_dir_prefix or "")
        out: dict[str, dict[str, int]] = {}
        with self._lock:
            for pid, p in self._photos.items():
                if (p["in_trash"] or not self._has_present_pixel(pid)
                        or not (p["rel_dir"] == prefix or _under(p["rel_dir"], prefix))):
                    continue
                c = out.setdefault(p["rel_dir"], {"indexed_count": 0, "culled_count": 0})
                c["indexed_count"] += bool(p["preview_orig_key"]
                                           or p["status"] == "ingested")
                c["culled_count"] += pid in self._cull
        return out

    def _photo(self, photo_id: int) -> dict[str, Any]:
        try:
            return self._photos[photo_id]
        except KeyError:
            raise KeyError(f"no photo {photo_id}") from None

    def save_exif(self, photo_id: int, exif: ExtractedExif) -> None:
        with self._lock:
            photo = self._photo(photo_id)
            self._exif[photo_id] = copy.deepcopy(_exif_row(exif))
            photo.update(capture_time=exif.capture_time_iso,
                         capture_wall_time=exif.capture_time_iso,
                         capture_epoch=exif.capture_epoch,
                         orient=exif.orient_flip)

    def save_preview_artifacts(self, photo_id: int, artifacts: BuiltPreviewArtifacts) -> bool:
        kind = PreviewSourceKind(artifacts.source_kind).value
        with self._lock:
            photo = self._photo(photo_id)
            if (photo["preview_source_kind"] == PreviewSourceKind.RAW_NATIVE
                    and photo["preview_orig_key"] and kind != PreviewSourceKind.RAW_NATIVE):
                return False        # §5.1 rule 3: never downgrade a raw_native preview
            photo.update(preview_source_kind=kind, display_source_kind=kind,
                         preview_cs=str(artifacts.colorspace),
                         thumb_key=artifacts.thumb_key,
                         preview_orig_key=artifacts.preview_orig_key,
                         preview_srgb_key=artifacts.preview_srgb_key, preview_pipeline_ver=2)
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
            self._cull.get(photo_id), self._exif.get(photo_id),
            self._faces.get(photo_id, ())))

    def list_shoots(self) -> list[dict]:
        with self._lock:
            by_shoot: dict[str, list[dict]] = {}
            for pid, p in self._photos.items():
                if not p["in_trash"] and self._has_present_pixel(pid):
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
                    include_missing: bool = False, limit: int = 200,
                    offset: int = 0) -> list[dict]:
        with self._lock:
            ps = sorted(self._photos.values(), key=lambda p: (
                p["rel_dir"], p["capture_epoch"] is None, p["capture_epoch"] or 0.0, p["stem"]))
            views = [self._photo_view(p["id"]) for p in ps
                     if (include_trashed or not p["in_trash"])
                     and (include_trashed or include_missing
                          or self._has_present_pixel(p["id"]))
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
                 user_stars: int | None = None,
                 accepted_suggestion: bool | None = None) -> dict:
        _validate_mark(user_pick, user_stars)
        with self._lock:
            self._photo(photo_id)
            mark = self._marks.setdefault(photo_id, {
                "user_pick": 0, "user_stars": None, "accepted_suggestion": False})
            if user_pick is not None:
                mark["user_pick"] = user_pick
            if user_stars is not None:
                mark["user_stars"] = None if user_stars == 0 else user_stars
            if accepted_suggestion is not None:
                mark["accepted_suggestion"] = bool(accepted_suggestion)
            elif user_pick is not None:
                mark["accepted_suggestion"] = False
            mark["updated_at"] = _now()
            if user_pick in (0, 1):
                for qid in [qid for qid, q in self._lr_queue.items()
                            if q["photo_id"] == photo_id and q["action"] == LR_ACTION_REJECT_FLAG
                            and q["synced_at"] is None]:
                    del self._lr_queue[qid]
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
                stale = self._files.get(trash)
                if stale is not None and stale.get("trash_orig_rel_path") is not None:
                    self._files.pop(trash)
                    touched.add(stale["photo_id"])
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

    # -- M2 ------------------------------------------------------------------------------

    def _shoot_ids(self, shoot: str) -> list[int]:
        return [pid for pid, p in self._photos.items() if p["shoot"] == shoot]

    def save_photo_tracks(self, photo_id: int, **fields: Any) -> None:
        cols = check_track_columns(fields)
        with self._lock:
            self._photo(photo_id).update({c: fields[c] for c in cols})

    def save_embeddings(self, model: str, version: str, backend: str, dim: int,
                        items: list[tuple[int, list[float]]]) -> int:
        """StageRepository.put_embeddings, in dicts: the same backend guard and stamp."""
        if not backend:
            raise ValueError("embedding backend must be named")
        items = _checked_vectors(dim, items)
        vecs = []
        for pid, vec in items:
            arr = np.asarray(vec, np.float32).ravel()
            if not np.isfinite(arr).all():
                raise ValueError("embedding has NaN or inf")
            vecs.append((pid, arr.astype(np.float16)))
        with self._lock:
            key = embed_backend_key(model)
            check_embed_backend(model, self._meta.get(key), backend)
            if key not in self._meta:
                other = next((r["backend"] for (_, m), r in self._embeddings.items()
                              if m == model and r["backend"] != backend), None)
                if other is not None:
                    raise EmbeddingBackendMismatchError(model, other, backend)
                self._meta[key] = backend
            for pid, arr in vecs:
                self._photo(pid)
                self._embeddings[(pid, model)] = {"version": version, "backend": backend,
                                                  "dim": int(dim), "vec": arr}
        return len(vecs)

    def get_embeddings_for_shoot(self, shoot: str, model: str) -> dict[int, np.ndarray]:
        with self._lock:
            return {pid: self._embeddings[(pid, model)]["vec"].astype(np.float32)
                    for pid in self._shoot_ids(shoot) if (pid, model) in self._embeddings}

    def missing_embeddings(self, model: str, photo_ids: Sequence[int]) -> list[int]:
        with self._lock:
            return [pid for pid in photo_ids if (pid, model) not in self._embeddings]

    def _merge_quality(self, photo_id: int, metrics: Mapping[str, Any]) -> None:
        cols, extra = split_quality_metrics(metrics)
        row = self._quality.setdefault(photo_id, {"cols": {}, "extra": {}})
        row["cols"].update(cols)
        row["extra"].update(copy.deepcopy(extra))

    def _quality_view(self, photo_id: int) -> dict[str, Any] | None:
        row = self._quality.get(photo_id)
        if row is None:
            return None
        return copy.deepcopy({**row["extra"],
                              **{c: row["cols"].get(c) for c in QUALITY_COLUMNS}})

    def save_faces(self, photo_id: int, faces: list[DetectedFaceDiagnostic]) -> None:
        with self._lock:
            self._photo(photo_id)
            self._faces[photo_id] = [{"photo_id": photo_id, **_face_row(f)} for f in faces]
            self._merge_quality(photo_id, {_FACES_EXTRA: [_face_extra(f) for f in faces]})

    def get_faces_for_shoot(self, shoot: str) -> dict[int, list[DetectedFaceDiagnostic]]:
        with self._lock:
            ids = self._shoot_ids(shoot)
            rows = [r for pid in ids for r in self._faces.get(pid, [])]
            quality = {pid: self._quality_view(pid) or {} for pid in ids}
        return _faces_by_photo(rows, quality)

    def save_quality_metrics(self, photo_id: int, metrics: dict) -> None:
        with self._lock:
            self._photo(photo_id)
            self._merge_quality(photo_id, metrics)

    def get_quality_metrics(self, photo_id: int) -> dict | None:
        with self._lock:
            return self._quality_view(photo_id)

    def get_quality_metrics_for_shoot(self, shoot: str) -> dict[int, dict]:
        with self._lock:
            return {pid: q for pid in self._shoot_ids(shoot)
                    if (q := self._quality_view(pid)) is not None}

    def save_cull_decisions(self, decisions: list[CullFrameDecision]) -> int:
        rows = [_cull_row(d) for d in decisions]
        with self._lock:
            now = _now()
            released_ids: set[int] = set()
            for r in rows:
                pid = r["photo_id"]
                self._photo(pid)
                self._cull[pid] = {**r, "updated_at": now}
                if not r["deletable"]:
                    mark = self._marks.get(pid)
                    if (mark is not None and mark.get("accepted_suggestion")
                            and mark.get("user_pick") == -1):
                        mark["user_pick"] = 0
                        mark["accepted_suggestion"] = False
                        mark["updated_at"] = now
                        released_ids.add(pid)
            if released_ids:
                for qid in [qid for qid, q in self._lr_queue.items()
                            if q["photo_id"] in released_ids
                            and q["action"] == LR_ACTION_REJECT_FLAG
                            and q["synced_at"] is None]:
                    del self._lr_queue[qid]
        return len(rows)

    def get_cull_results_for_shoot(self, shoot: str) -> dict[int, dict]:
        with self._lock:
            return {pid: _cull_view(self._cull[pid]) for pid in self._shoot_ids(shoot)
                    if pid in self._cull}

    def list_cull_frames(self, shoot: str) -> list[dict]:
        cols = ("id", "capture_epoch", "raw_health", "diagnostic_source_kind", "tone_family")
        exif_cols = ("exposure_bias", "shutter_s", "f_number", "iso")
        with self._lock:
            ps = [self._photos[pid] for pid in self._shoot_ids(shoot)
                  if not self._photos[pid]["in_trash"] and self._has_present_pixel(pid)]
            ps.sort(key=lambda p: (p["capture_epoch"] is None, p["capture_epoch"] or 0.0,
                                   p["id"]))
            out = []
            for p in ps:
                ex = self._exif.get(p["id"]) or {}
                out.append({**{c: p[c] for c in cols}, **{c: ex.get(c) for c in exif_cols}})
            return out

    def get_shoot_opts(self, shoot: str) -> dict[str, str]:
        with self._lock:
            return dict(sorted(self._shoot_opts.get(shoot, {}).items()))

    def set_shoot_opt(self, shoot: str, k: str, v: str) -> None:
        with self._lock:
            self._shoot_opts.setdefault(shoot, {})[k] = str(v)

    def set_scene_manual_category(self, shoot: str, scene_id: str, category: str) -> int:
        _check_category(category)
        n = 0
        with self._lock:
            for pid in self._shoot_ids(shoot):
                c = self._cull.get(pid)
                if c is not None and c["scene_id"] == scene_id:
                    c.update(scene_category=category, category_manual=True, updated_at=_now())
                    n += 1
        return n

    def search_by_embedding(self, model: str, query_vec: list[float], *,
                            shoot: str | None = None, category: str | None = None,
                            tier: str | None = None, limit: int = 50) -> list[dict]:
        """Cosine similarity, as 1 - pgvector's <=> distance; best first, ties by photo id."""
        q = _unit_query(query_vec)
        qn = float(np.linalg.norm(q))
        with self._lock:
            hits = []
            for (pid, m), row in self._embeddings.items():
                p = self._photos[pid]
                cull = self._cull.get(pid) or {}
                if (m != model or row["dim"] != q.size or p["in_trash"]
                        or not self._has_present_pixel(pid)
                        or (shoot is not None and p["shoot"] != shoot)
                        or (category is not None and cull.get("scene_category") != category)
                        or (tier is not None and cull.get("tier") != tier)):
                    continue
                v = row["vec"].astype(np.float32)
                vn = float(np.linalg.norm(v))
                score = float(q @ v) / (qn * vn) if qn > 0 and vn > 0 else 0.0
                hits.append((score, pid))
            hits.sort(key=lambda h: (-h[0], h[1]))
            return [{**self._photo_view(pid), "score": score}
                    for score, pid in hits[:max(0, int(limit))]]

    # -- M4: HDR recipes -------------------------------------------------------------------

    def get_hdr_recipe(self, photo_id: int) -> dict | None:
        with self._lock:
            row = self._hdr.get(photo_id)
            return _hdr_recipe_view(row) if row else None

    def save_hdr_recipe(self, photo_id: int, params: Mapping[str, Any],
                        preset: str | None = None) -> dict:
        with self._lock:
            self._photo(photo_id)
            row = self._hdr.setdefault(photo_id, {"photo_id": photo_id, "last_exported_at": None,
                                                  "last_export_relpath": None})
            row.update(preset=preset, params=clean_json(dict(params)), updated_at=_now())
            return _hdr_recipe_view(row)

    def delete_hdr_recipe(self, photo_id: int) -> bool:
        with self._lock:
            return self._hdr.pop(photo_id, None) is not None

    def mark_hdr_exported(self, photo_id: int, relpath: str) -> dict:
        with self._lock:
            self._photo(photo_id)
            row = self._hdr.setdefault(photo_id, {"photo_id": photo_id, "preset": None,
                                                  "params": HdrRecipe().to_dict(),
                                                  "updated_at": _now()})
            row.update(last_exported_at=_now(), last_export_relpath=relpath)
            return _hdr_recipe_view(row)


__all__ = [
    "EXIF_COLUMNS",
    "EXIF_SUMMARY_COLUMNS",
    "HDR_RECIPE_COLUMNS",
    "TERMINAL_JOB_STATUSES",
    "InMemoryM0Store",
    "M0Store",
    "PostgresM0Store",
    "ignore_eyes_opt",
    "normalize_job_status",
]
