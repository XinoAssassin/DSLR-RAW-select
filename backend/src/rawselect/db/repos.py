"""Repositories over the rawselect schema, and the pure ARW -> DNG reconciliation plan.

docs/architecture.md §5.1: a logical photo is (rel_dir, stem); its physical files come and go
(Lightroom converts _NJS0001.ARW to _NJS0001.DNG and may delete the ARW) while the photo row,
its scores, vectors, crops and marks stay. `plan_photo_reconciliation` decides what a rescan
changes without touching the database; `PhotoRepository.reconcile` applies it.

Every repository takes a connection and never commits: the caller owns the transaction
(`with pool.connection() as conn:` commits on exit, rolls back on an exception).
"""
from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from enum import StrEnum
from typing import Any

import numpy as np
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..common.paths import infer_shoot_name
from ..common.types import FileKind, PreviewSourceKind, StageStatus

LR_ACTION_REJECT_FLAG = "reject_flag"

# jobs.mode (0002): 'cull' runs the half decode and every focus / blur stage, 'ingest_only'
# indexes an already culled library (previews + embeddings) without it (§5.2)
JOB_MODE_CULL = "cull"
JOB_MODE_INGEST_ONLY = "ingest_only"
JOB_MODES = (JOB_MODE_CULL, JOB_MODE_INGEST_ONLY)

# photos columns added by 0002 that the worker writes with PhotoRepository.set_tracks
PHOTO_TRACK_COLUMNS = ("model_preview_key", "model_source_kind", "diagnostic_source_kind",
                       "tone_family", "raw_health", "preview_pipeline_ver")
# quality_metrics' typed columns; any other measurement goes to quality_metrics.extra
QUALITY_COLUMNS = ("mean_prev", "clip_hi_prev", "clip_lo_prev", "lapvar_half_global",
                   "lapvar_tile_max", "lapvar_tile_med", "tile_max_cx", "tile_max_cy",
                   "subject_mask_sharpness", "subject_bg_sharpness_ratio",
                   "directional_anisotropy", "spectral_high_freq_ratio", "safe_shutter_ratio",
                   "blur_model_score", "defocus_model_score", "tech_iqa_score", "aes_iqa_score")
# faces columns besides photo_id; the M4 face_emb is not written here
FACE_COLUMNS = ("face_idx", "bbox_norm", "det_score", "width_ratio", "eye_sharpness_max",
                "eye_sharpness_min", "face_sharpness", "blink_score", "ear_min", "gaze_offcenter",
                "head_yaw", "head_pitch", "thumb_gray")
CULL_COLUMNS = ("scene_id", "scene_category", "category_manual", "group_id", "tier",
                "deletable", "stars", "quality_pct", "reasons")


def check_job_mode(mode: str) -> str:
    if mode not in JOB_MODES:
        raise ValueError(f"job mode must be one of {JOB_MODES}, got {mode!r}")
    return mode


def check_track_columns(fields_: Mapping[str, Any]) -> list[str]:
    unknown = set(fields_) - set(PHOTO_TRACK_COLUMNS)
    if unknown:
        raise ValueError(f"not track columns: {sorted(unknown)}")
    return [c for c in PHOTO_TRACK_COLUMNS if c in fields_]


def clean_number(v: Any) -> Any:
    """NaN / inf -> None (JSONB rejects them and they mean 'not measured'); numpy scalars ->
    Python numbers; anything else unchanged."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def clean_json(v: Any) -> Any:
    """clean_number applied through dicts, lists and tuples (tuples become lists)."""
    if isinstance(v, Mapping):
        return {str(k): clean_json(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [clean_json(x) for x in v]
    return clean_number(v)


def split_quality_metrics(metrics: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(typed column values, extra) of one save_quality_metrics call, both cleaned."""
    cols = {c: clean_number(metrics[c]) for c in QUALITY_COLUMNS if c in metrics}
    extra = {k: clean_json(v) for k, v in metrics.items()
             if k not in QUALITY_COLUMNS and k != "photo_id"}
    return cols, extra


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


# ---------------------------------------------------------------------------
# typed rows
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ScannedFileRecord:
    """One physical file as a scan saw it (the db-side twin of ingest.scanner.ScannedFile)."""
    rel_dir: str            # POSIX, relative to the media root
    stem: str
    ext: str                # lower-case, no dot
    rel_path: str           # POSIX, original filename case
    file_kind: FileKind
    size_bytes: int
    mtime_epoch: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "file_kind", FileKind(self.file_kind))
        object.__setattr__(self, "ext", self.ext.lower().lstrip("."))

    @classmethod
    def from_scanned(cls, f: Any) -> ScannedFileRecord:
        """From any object with the ScannedFile attributes."""
        return cls(rel_dir=f.rel_dir, stem=f.stem, ext=f.ext, rel_path=f.rel_path,
                   file_kind=f.file_kind, size_bytes=int(f.size_bytes),
                   mtime_epoch=float(f.mtime_epoch))


@dataclass(frozen=True, slots=True)
class LogicalPhotoReconcilePlan:
    """What one rescan of a logical photo changes. Built by plan_photo_reconciliation."""
    rel_dir: str
    stem: str
    photo_id: int | None                            # None: there is no photos row yet
    creates_photo: bool                             # no row yet and a RAW/DNG to hang it on
    new_files: tuple[ScannedFileRecord, ...]        # rel_path not tracked yet -> insert
    changed_files: tuple[ScannedFileRecord, ...]    # reappeared, or size/mtime moved -> update
    missing_rel_paths: tuple[str, ...]              # tracked as present, gone -> is_present=F
    present_files: tuple[ScannedFileRecord, ...]    # everything on disk now
    preferred_pixel_file: ScannedFileRecord | None  # raw_native before DNG
    preferred_lr_sync_rel_path: str | None          # DNG before raw_native
    has_redundant_arw_dng_pair: bool
    companion_non_raw_files: tuple[ScannedFileRecord, ...]
    should_regenerate_preview: bool
    preview_regen_reason: str | None                # 'no_preview' | 'raw_native_upgrade'

    @property
    def has_file_changes(self) -> bool:
        return bool(self.new_files or self.changed_files or self.missing_rel_paths)


@dataclass(frozen=True, slots=True)
class PhotoRow:
    id: int
    shoot: str
    rel_dir: str
    stem: str
    capture_time: datetime | None = None
    capture_epoch: float | None = None
    orient: int = 0
    preview_cs: str | None = None
    preview_source_kind: str | None = None
    thumb_key: str | None = None
    preview_orig_key: str | None = None
    preview_srgb_key: str | None = None
    focus_crop_key: str | None = None
    focus_crop_box: Any = None
    status: str = "discovered"
    in_trash: bool = False
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # 0002: the three pixel tracks (docs/architecture.md §5.2b)
    model_preview_key: str | None = None
    display_source_kind: str | None = None
    model_source_kind: str | None = None
    diagnostic_source_kind: str | None = None
    tone_family: str | None = None
    raw_health: str = "ok"
    preview_pipeline_ver: int = 2
    # 0004: camera wall-clock capture time preserving the original UTC offset
    capture_wall_time: str | None = None


@dataclass(frozen=True, slots=True)
class JobRow:
    id: uuid.UUID
    job_type: str
    target_dir: str | None = None
    mode: str = "cull"
    status: str = JobStatus.QUEUED
    stage_current: str | None = None
    done_count: int = 0
    total_count: int = 0
    error: str | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class StageStateRow:
    """One stage_states row. Same attributes as pipeline.stage.StageState, so a StageRepository
    serves as the registry's StageStateStore."""
    photo_id: int
    stage: str
    version: int
    backend: str
    status: StageStatus
    duration_ms: int | None = None
    error: str | None = None


def _from_row(cls: Any, row: Mapping[str, Any] | None) -> Any:
    if row is None:
        return None
    return cls(**{f.name: row[f.name] for f in fields(cls) if f.name in row})


def _columns(cls: Any) -> str:
    return ", ".join(f.name for f in fields(cls))


# ---------------------------------------------------------------------------
# pure reconciliation logic (no database)
# ---------------------------------------------------------------------------

def _first_of(files: Iterable[ScannedFileRecord], kind: FileKind) -> ScannedFileRecord | None:
    return min((f for f in files if f.file_kind is kind), key=lambda f: f.rel_path, default=None)


def choose_pixel_file(present: Iterable[ScannedFileRecord]) -> ScannedFileRecord | None:
    """Where pixels are read from: the native RAW when it is there (larger embedded preview,
    no Lightroom score bias), else the DNG."""
    present = list(present)
    return _first_of(present, FileKind.RAW_NATIVE) or _first_of(present, FileKind.DNG)


def choose_lr_sync_rel_path(present: Iterable[ScannedFileRecord]) -> str | None:
    """What Lightroom's catalog points at: after a conversion that is the DNG, else the RAW."""
    present = list(present)
    f = _first_of(present, FileKind.DNG) or _first_of(present, FileKind.RAW_NATIVE)
    return f.rel_path if f else None


def _stat_differs(row: Mapping[str, Any], f: ScannedFileRecord) -> bool:
    return (int(row["size_bytes"]) != f.size_bytes
            or float(row["mtime_epoch"]) != f.mtime_epoch
            or row["file_kind"] != f.file_kind
            or row["ext"] != f.ext)


def plan_photo_reconciliation(
    existing_photo: dict | None,
    existing_files: list[dict],
    scanned_files: list[ScannedFileRecord],
) -> LogicalPhotoReconcilePlan:
    """Decide what a rescan of one logical photo changes (docs/architecture.md §5.1).

    existing_photo / existing_files are the photos row and its photo_files rows (None / []
    for a photo not in the database); scanned_files is everything now on disk under the same
    (rel_dir, stem), [] when all of it is gone. Rows sitting in the trash
    (trash_orig_rel_path set) belong to the soft-delete flow and are left alone.

    The preview is regenerated only when there is none yet, or when a native RAW is on disk
    for a photo whose preview came out of a Lightroom DNG (`dng_embedded`). A `raw_native`
    preview is never replaced: the ARW going away and a DNG appearing must not downgrade the
    1616x1080 preview or rerun the scores computed on it. The upgrade test looks at the state,
    not at this scan's delta, so it still fires on the next scan if the worker died in between.
    """
    keys = {(f.rel_dir, f.stem) for f in scanned_files}
    if existing_photo is not None:
        keys.add((existing_photo["rel_dir"], existing_photo["stem"]))
    if len(keys) != 1:
        raise ValueError(f"expected the files of exactly one (rel_dir, stem), got {sorted(keys)}")
    if existing_photo is None and existing_files:
        raise ValueError("existing_files without existing_photo")
    ((rel_dir, stem),) = keys

    scanned = {f.rel_path: f for f in sorted(scanned_files, key=lambda f: f.rel_path)}
    if len(scanned) != len(scanned_files):
        raise ValueError(f"duplicate rel_path in the scan of {rel_dir}/{stem}")
    tracked = {r["rel_path"]: r for r in existing_files if r.get("trash_orig_rel_path") is None}

    new: list[ScannedFileRecord] = []
    changed: list[ScannedFileRecord] = []
    for path, f in scanned.items():
        row = tracked.get(path)
        if row is None:
            new.append(f)
        elif not row["is_present"] or _stat_differs(row, f):
            changed.append(f)
    missing = sorted(p for p, r in tracked.items() if r["is_present"] and p not in scanned)

    present = tuple(scanned.values())
    has_raw = any(f.file_kind is FileKind.RAW_NATIVE for f in present)
    has_dng = any(f.file_kind is FileKind.DNG for f in present)
    pixel = choose_pixel_file(present)

    photo = existing_photo or {}
    has_preview = bool(photo.get("preview_orig_key"))
    reason: str | None = None
    if pixel is None:
        pass                                    # nothing left to render from
    elif not has_preview:
        reason = "no_preview"
    elif photo.get("preview_source_kind") == PreviewSourceKind.DNG_EMBEDDED and has_raw:
        reason = "raw_native_upgrade"

    return LogicalPhotoReconcilePlan(
        rel_dir=rel_dir, stem=stem,
        photo_id=photo.get("id"),
        creates_photo=existing_photo is None and pixel is not None,
        new_files=tuple(new), changed_files=tuple(changed), missing_rel_paths=tuple(missing),
        present_files=present,
        preferred_pixel_file=pixel,
        preferred_lr_sync_rel_path=choose_lr_sync_rel_path(present),
        has_redundant_arw_dng_pair=has_raw and has_dng,
        # a .jpg/.hif with no RAW/DNG beside it is the only copy of that picture, not a companion
        companion_non_raw_files=tuple(
            f for f in present if f.file_kind is FileKind.COMPANION_NON_RAW) if pixel else (),
        should_regenerate_preview=reason is not None,
        preview_regen_reason=reason,
    )


# ---------------------------------------------------------------------------
# embedding backend guard
# ---------------------------------------------------------------------------

class EmbeddingBackendMismatchError(RuntimeError):
    """Vectors of one model must all come from one decode backend: cuda_nvjpeg and cpu_cv2
    pixels differ enough to shift cosine distances (HANDOVER §8.12)."""

    def __init__(self, model: str, stamped: str, attempted: str) -> None:
        self.model, self.stamped, self.attempted = model, stamped, attempted
        super().__init__(
            f"embeddings of {model!r} are stamped backend={stamped!r}; refusing to mix in "
            f"{attempted!r} vectors. Re-embed with {stamped!r}, or call "
            f"StageRepository.reset_embeddings({model!r}) and re-embed everything.")


def embed_backend_key(model: str) -> str:
    return f"embed_backend:{model}"


def check_embed_backend(model: str, stamped: str | None, backend: str) -> None:
    """Raise unless `backend` may write vectors of `model` given the stamp in meta."""
    if stamped is not None and stamped != backend:
        raise EmbeddingBackendMismatchError(model, stamped, backend)


def halfvec_literal(vec: Any) -> tuple[int, str]:
    """(dim, '[v1,v2,...]') for a 1-D vector; sent as text and cast with ::halfvec."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"embedding must be a non-empty 1-D vector, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("embedding has NaN or inf")
    return arr.size, "[" + ",".join(f"{x:.9g}" for x in arr.tolist()) + "]"


def parse_halfvec(text: str) -> np.ndarray:
    return np.array(text.strip()[1:-1].split(","), dtype=np.float32)


# ---------------------------------------------------------------------------
# repositories
# ---------------------------------------------------------------------------

class _Repo:
    """Rows come back as dicts whatever row factory the connection was made with."""

    def __init__(self, conn: psycopg.Connection[Any]) -> None:
        self._conn = conn

    def _one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return cur.fetchone()

    def _all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return cur.fetchall()

    def _exec(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return cur.rowcount

    def _many(self, sql: str, rows: Sequence[Sequence[Any]]) -> int:
        if not rows:
            return 0
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.executemany(sql, rows)
            return cur.rowcount


_PHOTO_COLS = _columns(PhotoRow)
_JOB_COLS = _columns(JobRow)
_FILE_COLS = ("id, photo_id, ext, rel_path, file_kind, size_bytes, mtime_epoch, is_present, "
              "trash_orig_rel_path")
_EXIF_COLS = ("camera_make", "camera_model", "lens_model", "focal_length_mm", "focal_35mm",
              "shutter_s", "f_number", "iso", "exposure_bias", "gps_lat", "gps_lon", "gps_alt",
              "raw_width", "raw_height")

_UPSERT_FILE = """
    INSERT INTO photo_files (photo_id, ext, rel_path, file_kind, size_bytes, mtime_epoch)
    VALUES (%s, %s, %s, %s, %s, %s)
    ON CONFLICT (rel_path) DO UPDATE SET
        ext = EXCLUDED.ext, file_kind = EXCLUDED.file_kind, size_bytes = EXCLUDED.size_bytes,
        mtime_epoch = EXCLUDED.mtime_epoch, is_present = TRUE, updated_at = now()"""

_RETARGET_PENDING = """
    UPDATE lr_sync_queue SET target_rel_path = %s
    WHERE photo_id = %s AND synced_at IS NULL AND target_rel_path <> %s"""

_UPSERT_EXIF = f"""
    INSERT INTO exif_meta (photo_id, {", ".join(_EXIF_COLS)}, raw_tags)
    VALUES (%s, {", ".join(["%s"] * len(_EXIF_COLS))}, %s)
    ON CONFLICT (photo_id) DO UPDATE SET
        {", ".join(f"{c} = EXCLUDED.{c}" for c in _EXIF_COLS)}, raw_tags = EXCLUDED.raw_tags"""

_HAS_PRESENT_PIXEL = (
    "EXISTS (SELECT 1 FROM photo_files f "
    "WHERE f.photo_id = p.id AND f.is_present AND f.trash_orig_rel_path IS NULL "
    f"AND f.file_kind = ANY(ARRAY['{FileKind.RAW_NATIVE.value}', '{FileKind.DNG.value}']))"
)


class PhotoRepository(_Repo):
    def get(self, photo_id: int) -> PhotoRow | None:
        return _from_row(PhotoRow, self._one(
            f"SELECT {_PHOTO_COLS} FROM photos WHERE id = %s", (photo_id,)))

    def get_by_key(self, rel_dir: str, stem: str) -> PhotoRow | None:
        return _from_row(PhotoRow, self._one(
            f"SELECT {_PHOTO_COLS} FROM photos WHERE rel_dir = %s AND stem = %s", (rel_dir, stem)))

    def list_by_dir(self, rel_dir: str, *, recursive: bool = False,
                    include_trash: bool = False) -> list[PhotoRow]:
        """Photos of one directory (or its whole subtree; '' recursive is the library), in
        capture order."""
        rows = self._all(
            f"""SELECT {_PHOTO_COLS} FROM photos
                WHERE (rel_dir = %s
                       OR (%s::boolean
                           AND (%s::text = '' OR starts_with(rel_dir, %s::text || '/'))))
                  AND (%s::boolean OR NOT in_trash)
                ORDER BY rel_dir, capture_epoch NULLS LAST, stem""",
            (rel_dir, recursive, rel_dir, rel_dir, include_trash))
        return [_from_row(PhotoRow, r) for r in rows]

    def list_files(self, photo_id: int, *, present_only: bool = False) -> list[dict[str, Any]]:
        return self._all(
            f"""SELECT {_FILE_COLS} FROM photo_files
                WHERE photo_id = %s AND (is_present OR NOT %s::boolean) ORDER BY rel_path""",
            (photo_id, present_only))

    # -- rescan ----------------------------------------------------------------

    def reconcile(self, scanned_files: Sequence[ScannedFileRecord], *, rel_dir: str | None = None,
                  stem: str | None = None, shoot: str | None = None,
                  ) -> tuple[int | None, LogicalPhotoReconcilePlan]:
        """Plan and apply one logical photo's rescan; returns (photo_id, plan). The photo is
        matched by (rel_dir, stem) -- taken from the files, or passed explicitly when the scan
        found none -- so a DNG that replaced its ARW lands on the same photo_id. photo_id is
        None when there is no row and no RAW/DNG to create one for."""
        scanned = list(scanned_files)
        if scanned:
            rel_dir, stem = scanned[0].rel_dir, scanned[0].stem
        if rel_dir is None or stem is None:
            raise ValueError("reconcile needs scanned files or an explicit (rel_dir, stem)")
        photo = self._one(
            f"SELECT {_PHOTO_COLS} FROM photos WHERE rel_dir = %s AND stem = %s FOR UPDATE",
            (rel_dir, stem))
        files = self.list_files(photo["id"]) if photo else []
        plan = plan_photo_reconciliation(photo, files, scanned)
        return self.apply_plan(plan, shoot=shoot), plan

    def apply_plan(self, plan: LogicalPhotoReconcilePlan, *,
                   shoot: str | None = None) -> int | None:
        """Write a plan's file changes. Rows of files that disappeared are flagged, never
        deleted, and nothing derived (previews, scores, vectors, marks) is touched: acting on
        should_regenerate_preview is the ingest stage's job."""
        photo_id = plan.photo_id
        if photo_id is None:
            if not plan.creates_photo:
                return None
            row = self._one(
                """INSERT INTO photos (shoot, rel_dir, stem) VALUES (%s, %s, %s)
                   ON CONFLICT (rel_dir, stem) DO UPDATE SET updated_at = now()
                   RETURNING id""",
                (shoot or infer_shoot_name(plan.rel_dir), plan.rel_dir, plan.stem))
            photo_id = row["id"]
        if not plan.has_file_changes:
            return photo_id
        if plan.missing_rel_paths:
            self._exec(
                """UPDATE photo_files SET is_present = FALSE, updated_at = now()
                   WHERE photo_id = %s AND rel_path = ANY(%s)""",
                (photo_id, list(plan.missing_rel_paths)))
        self._many(_UPSERT_FILE, [
            (photo_id, f.ext, f.rel_path, f.file_kind.value, f.size_bytes, f.mtime_epoch)
            for f in (*plan.new_files, *plan.changed_files)])
        if plan.preferred_lr_sync_rel_path:
            # a reject queued against the ARW follows the photo to its DNG
            p = plan.preferred_lr_sync_rel_path
            self._exec(_RETARGET_PENDING, (p, photo_id, p))
        if plan.preferred_pixel_file is not None:
            self._exec("UPDATE photos SET in_trash = FALSE, updated_at = now() WHERE id = %s",
                       (photo_id,))
        else:
            self._exec("UPDATE photos SET updated_at = now() WHERE id = %s", (photo_id,))
        return photo_id

    def mark_missing_under(self, target_rel_dir: str, seen_rel_paths: Iterable[str], *,
                           recursive: bool = True) -> int:
        """After a scan of target_rel_dir ('' = the whole library): flag every tracked file in
        that subtree the scan did not see. Catches photos whose files are all gone, which the
        scanner no longer reports and reconcile() therefore never visits. With
        recursive=False (a scan that did not descend) only target_rel_dir itself is touched."""
        return self._exec(
            """UPDATE photo_files f SET is_present = FALSE, updated_at = now()
               FROM photos p
               WHERE p.id = f.photo_id AND f.is_present AND f.trash_orig_rel_path IS NULL
                 AND (p.rel_dir = %(t)s::text
                      OR (%(rec)s::boolean AND (%(t)s::text = ''
                                       OR starts_with(p.rel_dir, %(t)s::text || '/'))))
                 AND NOT (f.rel_path = ANY(%(seen)s::text[]))""",
            {"t": target_rel_dir, "rec": bool(recursive), "seen": list(seen_rel_paths)})

    # -- derived data ------------------------------------------------------------

    def set_preview(self, photo_id: int, *, source_kind: str, preview_cs: str | None,
                    thumb_key: str | None, preview_orig_key: str, preview_srgb_key: str | None,
                    orient: int | None = None) -> bool:
        """Record the cached preview. Returns False, writing nothing, when that would replace
        a raw_native preview with a lesser source (§5.1 rule 3, enforced here as well as in
        the plan)."""
        kind = PreviewSourceKind(source_kind).value
        return self._exec(
            """UPDATE photos SET preview_source_kind = %s, display_source_kind = %s,
                   preview_cs = %s, thumb_key = %s, preview_orig_key = %s, preview_srgb_key = %s,
                   orient = COALESCE(%s::smallint, orient), preview_pipeline_ver = 2,
                   updated_at = now()
               WHERE id = %s
                 AND NOT (preview_source_kind = 'raw_native' AND preview_orig_key IS NOT NULL
                          AND %s::text <> 'raw_native')""",
            (kind, kind, preview_cs, thumb_key, preview_orig_key, preview_srgb_key, orient,
             photo_id, kind)) == 1

    def set_tracks(self, photo_id: int, fields_: Mapping[str, Any]) -> None:
        """Update the 0002 track columns named in `fields_` (PHOTO_TRACK_COLUMNS only)."""
        cols = check_track_columns(fields_)
        if not cols:
            return
        sets = ", ".join(f"{c} = %s" for c in cols)
        self._exec(f"UPDATE photos SET {sets}, updated_at = now() WHERE id = %s",
                   (*(fields_[c] for c in cols), photo_id))

    def set_focus_crop(self, photo_id: int, key: str | None, box: Any) -> None:
        self._exec(
            "UPDATE photos SET focus_crop_key = %s, focus_crop_box = %s, updated_at = now() "
            "WHERE id = %s", (key, Jsonb(box) if box is not None else None, photo_id))

    def set_capture(self, photo_id: int, capture_time: datetime | None,
                    capture_epoch: float | None, orient: int | None = None,
                    capture_wall_time: str | None = None) -> None:
        self._exec(
            """UPDATE photos SET capture_time = %s, capture_wall_time = %s,
                   capture_epoch = %s, orient = COALESCE(%s::smallint, orient),
                   updated_at = now() WHERE id = %s""",
            (capture_time, capture_wall_time, capture_epoch, orient, photo_id))

    def set_status(self, photo_ids: Sequence[int], status: str) -> int:
        if not photo_ids:
            return 0
        return self._exec(
            "UPDATE photos SET status = %s, updated_at = now() WHERE id = ANY(%s)",
            (status, list(photo_ids)))

    def upsert_exif(self, photo_id: int, exif: Mapping[str, Any]) -> None:
        """Replace the photo's exif_meta row. Typed columns come from the keys of the same
        name (absent -> NULL); raw_tags is the full ExifTool dict."""
        self._exec(_UPSERT_EXIF, (photo_id, *(exif.get(c) for c in _EXIF_COLS),
                                  Jsonb(exif.get("raw_tags") or {})))


class StageRepository(_Repo):
    """stage_states bookkeeping, and the embeddings table with its backend guard."""

    def get(self, photo_id: int, stage: str) -> StageStateRow | None:
        return self._state(self._one(
            "SELECT photo_id, stage, version, backend, status, duration_ms, error "
            "FROM stage_states WHERE photo_id = %s AND stage = %s", (photo_id, stage)))

    @staticmethod
    def _state(row: Mapping[str, Any] | None) -> StageStateRow | None:
        if row is None:
            return None
        return StageStateRow(**{**row, "status": StageStatus(row["status"])})

    def put(self, state: Any) -> None:
        self.put_many([state])

    def put_many(self, states: Iterable[Any]) -> int:
        """Upsert states: any objects with the StageStateRow attributes."""
        return self._many(
            """INSERT INTO stage_states
                   (photo_id, stage, version, backend, status, duration_ms, error)
               VALUES (%s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (photo_id, stage) DO UPDATE SET
                   version = EXCLUDED.version, backend = EXCLUDED.backend,
                   status = EXCLUDED.status, duration_ms = EXCLUDED.duration_ms,
                   error = EXCLUDED.error, updated_at = now()""",
            [(s.photo_id, s.stage, s.version, s.backend, StageStatus(s.status).value,
              s.duration_ms, s.error) for s in states])

    def pending_photo_ids(self, stage: str, version: int, photo_ids: Sequence[int], *,
                          retry_failed: bool = False) -> list[int]:
        """The photos the stage still has to run on, in the given order: no state yet, a state
        from another version, or (with retry_failed) a failure at this version."""
        if not photo_ids:
            return []
        rows = self._all(
            """SELECT i.photo_id
               FROM unnest(%s::bigint[]) WITH ORDINALITY AS i(photo_id, ord)
               LEFT JOIN stage_states s ON s.photo_id = i.photo_id AND s.stage = %s
               WHERE s.photo_id IS NULL OR s.version <> %s
                  OR (s.status = 'failed' AND %s::boolean)
               ORDER BY i.ord""",
            (list(photo_ids), stage, version, retry_failed))
        return [r["photo_id"] for r in rows]

    def invalidate(self, photo_id: int, stages: Sequence[str] | None = None) -> int:
        """Forget the photo's states (all, or the named stages) so those stages rerun."""
        if stages is None:
            return self._exec("DELETE FROM stage_states WHERE photo_id = %s", (photo_id,))
        return self._exec("DELETE FROM stage_states WHERE photo_id = %s AND stage = ANY(%s)",
                          (photo_id, list(stages)))

    # -- embeddings ----------------------------------------------------------------

    def get_embed_backend(self, model: str) -> str | None:
        row = self._one("SELECT v FROM meta WHERE k = %s", (embed_backend_key(model),))
        return row["v"] if row else None

    def ensure_embed_backend(self, model: str, backend: str) -> None:
        """Stamp meta('embed_backend:<model>') with `backend` on first use, and raise
        EmbeddingBackendMismatchError when the model is already stamped with another one --
        or when it carries no stamp but already has vectors from another backend."""
        if not backend:
            raise ValueError("embedding backend must be named")
        key = embed_backend_key(model)
        claimed = self._exec(
            "INSERT INTO meta (k, v) VALUES (%s, %s) ON CONFLICT (k) DO NOTHING", (key, backend))
        row = self._one("SELECT v FROM meta WHERE k = %s", (key,))
        check_embed_backend(model, row["v"] if row else None, backend)
        if claimed == 1:
            other = self._one(
                "SELECT backend FROM embeddings WHERE model = %s AND backend <> %s LIMIT 1",
                (model, backend))
            if other is not None:
                raise EmbeddingBackendMismatchError(model, other["backend"], backend)

    def put_embeddings(self, model: str, version: str, backend: str,
                       items: Iterable[tuple[int, Any]]) -> int:
        """Upsert (photo_id, vector) pairs of one model, after the backend guard."""
        self.ensure_embed_backend(model, backend)
        rows = []
        for photo_id, vec in items:
            dim, literal = halfvec_literal(vec)
            rows.append((photo_id, model, version, backend, dim, literal))
        return self._many(
            """INSERT INTO embeddings (photo_id, model, version, backend, dim, vec)
               VALUES (%s, %s, %s, %s, %s, %s::halfvec)
               ON CONFLICT (photo_id, model) DO UPDATE SET
                   version = EXCLUDED.version, backend = EXCLUDED.backend, dim = EXCLUDED.dim,
                   vec = EXCLUDED.vec, created_at = now()""", rows)

    def put_embedding(self, photo_id: int, model: str, version: str, backend: str,
                      vec: Any) -> None:
        self.put_embeddings(model, version, backend, [(photo_id, vec)])

    def get_embeddings(self, model: str,
                       photo_ids: Sequence[int] | None = None) -> dict[int, np.ndarray]:
        """photo_id -> float32 vector, for the given photos or the whole model."""
        if photo_ids is None:
            rows = self._all(
                "SELECT photo_id, vec::text AS vec FROM embeddings WHERE model = %s", (model,))
        else:
            rows = self._all(
                "SELECT photo_id, vec::text AS vec FROM embeddings "
                "WHERE model = %s AND photo_id = ANY(%s)", (model, list(photo_ids)))
        return {r["photo_id"]: parse_halfvec(r["vec"]) for r in rows}

    def reset_embeddings(self, model: str) -> int:
        """Drop every vector of the model and its backend stamp: the one explicit way to move
        a model to another backend. Returns the number of vectors dropped."""
        n = self._exec("DELETE FROM embeddings WHERE model = %s", (model,))
        self._exec("DELETE FROM meta WHERE k = %s", (embed_backend_key(model),))
        return n


class JobRepository(_Repo):
    def create(self, job_type: str, target_dir: str | None = None, *, total_count: int = 0,
               job_id: uuid.UUID | None = None, mode: str = JOB_MODE_CULL) -> JobRow:
        return _from_row(JobRow, self._one(
            f"""INSERT INTO jobs (id, job_type, target_dir, total_count, mode)
                VALUES (%s, %s, %s, %s, %s) RETURNING {_JOB_COLS}""",
            (job_id or uuid.uuid4(), job_type, target_dir, total_count, check_job_mode(mode))))

    def get(self, job_id: uuid.UUID | str) -> JobRow | None:
        return _from_row(JobRow, self._one(
            f"SELECT {_JOB_COLS} FROM jobs WHERE id = %s", (job_id,)))

    def cancel_if_queued(self, job_id: uuid.UUID | str) -> JobRow | None:
        """queued -> cancelled in one statement; None when the job is not queued."""
        return _from_row(JobRow, self._one(
            f"""UPDATE jobs SET status = 'cancelled', finished_at = now()
                WHERE id = %s AND status = 'queued' RETURNING {_JOB_COLS}""", (job_id,)))

    def cancel_all_queued(self) -> list[uuid.UUID]:
        """Every queued job -> cancelled; their ids, oldest first."""
        rows = self._all(
            """UPDATE jobs SET status = 'cancelled', finished_at = now()
               WHERE status = 'queued' RETURNING id, created_at""")
        return [r["id"] for r in sorted(rows, key=lambda r: r["created_at"])]

    def list_recent(self, limit: int = 50, status: str | None = None) -> list[JobRow]:
        rows = self._all(
            f"""SELECT {_JOB_COLS} FROM jobs WHERE (%s::text IS NULL OR status = %s)
                ORDER BY (status = 'running') DESC, (status = 'queued') DESC, created_at DESC
                LIMIT %s""", (status, status, limit))
        return [_from_row(JobRow, r) for r in rows]

    def start(self, job_id: uuid.UUID | str, total_count: int | None = None) -> bool:
        """queued -> running. False when the job is not queued (already taken, or cancelled)."""
        return self._exec(
            """UPDATE jobs SET status = 'running', started_at = now(),
                   total_count = COALESCE(%s::int, total_count)
               WHERE id = %s AND status = 'queued'""", (total_count, job_id)) == 1

    def progress(self, job_id: uuid.UUID | str, *, done_count: int | None = None,
                 total_count: int | None = None, stage_current: str | None = None) -> None:
        """Update whichever of the three is given."""
        self._exec(
            """UPDATE jobs SET done_count = COALESCE(%s::int, done_count),
                   total_count = COALESCE(%s::int, total_count),
                   stage_current = COALESCE(%s::text, stage_current)
               WHERE id = %s""", (done_count, total_count, stage_current, job_id))

    def finish(self, job_id: uuid.UUID | str, error: str | None = None, *,
               status: str | None = None) -> None:
        """done, or failed when an error is given; pass status for 'cancelled'."""
        final = JobStatus(status or (JobStatus.FAILED if error else JobStatus.DONE)).value
        self._exec("UPDATE jobs SET status = %s, error = %s, finished_at = now() WHERE id = %s",
                   (final, error, job_id))


class LrSyncRepository(_Repo):
    """Rejects waiting for RawSelectBridge.lrplugin (§6.3). The queue holds at most one
    pending row per (photo, action)."""

    def enqueue(self, photo_id: int, target_rel_path: str,
                action: str = LR_ACTION_REJECT_FLAG) -> int:
        row = self._one(
            """INSERT INTO lr_sync_queue (photo_id, target_rel_path, action)
               VALUES (%s, %s, %s)
               ON CONFLICT (photo_id, action) WHERE synced_at IS NULL
               DO UPDATE SET target_rel_path = EXCLUDED.target_rel_path
               RETURNING id""", (photo_id, target_rel_path, action))
        return row["id"]

    def enqueue_reject(self, photo_id: int) -> int | None:
        """Queue the photo under the path Lightroom tracks: its present DNG, else its present
        native RAW. None, queuing nothing, when neither is on disk."""
        row = self._one(
            """SELECT rel_path FROM photo_files
               WHERE photo_id = %s AND is_present AND trash_orig_rel_path IS NULL
                 AND file_kind IN (%s, %s)
               ORDER BY (file_kind = %s) DESC, rel_path LIMIT 1""",
            (photo_id, FileKind.DNG.value, FileKind.RAW_NATIVE.value, FileKind.DNG.value))
        return self.enqueue(photo_id, row["rel_path"]) if row else None

    def list_pending(self, action: str = LR_ACTION_REJECT_FLAG,
                     limit: int | None = None) -> list[dict[str, Any]]:
        return self._all(
            """SELECT id, photo_id, target_rel_path, action, queued_at FROM lr_sync_queue
               WHERE synced_at IS NULL AND action = %s ORDER BY id LIMIT %s::bigint""",
            (action, limit))

    def ack(self, ids: Sequence[int]) -> int:
        """Mark queue rows as flagged in Lightroom; rows already synced are left as they are."""
        if not ids:
            return 0
        return self._exec(
            "UPDATE lr_sync_queue SET synced_at = now() WHERE id = ANY(%s) AND synced_at IS NULL",
            (list(ids),))

    def cancel(self, photo_id: int, action: str = LR_ACTION_REJECT_FLAG) -> int:
        """Drop the photo's pending row (the user took the reject back before it was synced)."""
        return self._exec(
            "DELETE FROM lr_sync_queue WHERE photo_id = %s AND action = %s AND synced_at IS NULL",
            (photo_id, action))

    def retarget_pending(self, photo_id: int, target_rel_path: str) -> int:
        return self._exec(_RETARGET_PENDING, (target_rel_path, photo_id, target_rel_path))


def _ids_or_null(photo_ids: Sequence[int] | None) -> list[int] | None:
    return None if photo_ids is None else list(photo_ids)


class AnalysisRepository(_Repo):
    """The M2 results hanging off a photo: quality_metrics, faces, cull_results, shoot_opts,
    and the embedding queries the cull and the search need (docs/architecture.md §5.3)."""

    # -- quality_metrics -------------------------------------------------------------

    def upsert_quality_metrics(self, photo_id: int, metrics: Mapping[str, Any]) -> None:
        """Merge into the photo's row: the typed columns named in `metrics` are replaced, the
        other keys are merged into extra; columns and extra keys not named are left alone."""
        cols, extra = split_quality_metrics(metrics)
        names = ["photo_id", *cols, "extra"]
        sets = [f"{c} = EXCLUDED.{c}" for c in cols]
        sets += ["extra = quality_metrics.extra || EXCLUDED.extra", "updated_at = now()"]
        self._exec(
            f"""INSERT INTO quality_metrics ({", ".join(names)})
                VALUES ({", ".join(["%s"] * len(names))})
                ON CONFLICT (photo_id) DO UPDATE SET {", ".join(sets)}""",
            (photo_id, *cols.values(), Jsonb(extra)))

    def quality_metrics(self, *, photo_ids: Sequence[int] | None = None,
                        shoot: str | None = None) -> dict[int, dict[str, Any]]:
        """photo_id -> {typed columns..., extra keys...}, for some photos or a whole shoot."""
        ids = _ids_or_null(photo_ids)
        cols = ", ".join(f"q.{c}" for c in QUALITY_COLUMNS)
        rows = self._all(
            f"""SELECT q.photo_id, {cols}, q.extra FROM quality_metrics q
                JOIN photos p ON p.id = q.photo_id
                WHERE (%s::bigint[] IS NULL OR q.photo_id = ANY(%s::bigint[]))
                  AND (%s::text IS NULL OR p.shoot = %s::text)""",
            (ids, ids, shoot, shoot))
        return {r["photo_id"]: {**(r["extra"] or {}), **{c: r[c] for c in QUALITY_COLUMNS}}
                for r in rows}

    # -- faces -------------------------------------------------------------------------

    def replace_faces(self, photo_id: int, faces: Sequence[Mapping[str, Any]]) -> int:
        """The photo's faces become exactly `faces` (dicts with FACE_COLUMNS keys)."""
        self._exec("DELETE FROM faces WHERE photo_id = %s", (photo_id,))
        values = ["%s::real[]" if c == "bbox_norm" else "%s" for c in FACE_COLUMNS]
        return self._many(
            f"""INSERT INTO faces (photo_id, {", ".join(FACE_COLUMNS)})
                VALUES (%s, {", ".join(values)})""",
            [(photo_id, *(f.get(c) for c in FACE_COLUMNS)) for f in faces])

    def faces(self, *, shoot: str | None = None,
              photo_ids: Sequence[int] | None = None) -> list[dict[str, Any]]:
        ids = _ids_or_null(photo_ids)
        cols = ", ".join(f"f.{c}" for c in FACE_COLUMNS)
        return self._all(
            f"""SELECT f.photo_id, {cols} FROM faces f JOIN photos p ON p.id = f.photo_id
                WHERE (%s::text IS NULL OR p.shoot = %s::text)
                  AND (%s::bigint[] IS NULL OR f.photo_id = ANY(%s::bigint[]))
                ORDER BY f.photo_id, f.face_idx""",
            (shoot, shoot, ids, ids))

    # -- cull_results ----------------------------------------------------------------------

    def upsert_cull(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Rows with photo_id and CULL_COLUMNS keys. The user's marks live in their own table
        and are never touched."""
        return self._many(
            f"""INSERT INTO cull_results (photo_id, {", ".join(CULL_COLUMNS)})
                VALUES (%s, {", ".join(["%s"] * len(CULL_COLUMNS))})
                ON CONFLICT (photo_id) DO UPDATE SET
                    {", ".join(f"{c} = EXCLUDED.{c}" for c in CULL_COLUMNS)},
                    updated_at = now()""",
            [(r["photo_id"], *(r[c] for c in CULL_COLUMNS)) for r in rows])

    def cull_results(self, shoot: str) -> dict[int, dict[str, Any]]:
        rows = self._all(
            f"""SELECT c.photo_id, {", ".join(f"c.{c}" for c in CULL_COLUMNS)}
                FROM cull_results c JOIN photos p ON p.id = c.photo_id WHERE p.shoot = %s""",
            (shoot,))
        return {r["photo_id"]: r for r in rows}

    def set_scene_category(self, shoot: str, scene_id: str, category: str) -> int:
        """The user's category for every photo of the scene; returns the rows changed."""
        return self._exec(
            """UPDATE cull_results c SET scene_category = %s, category_manual = TRUE,
                   updated_at = now()
               FROM photos p
               WHERE p.id = c.photo_id AND p.shoot = %s AND c.scene_id = %s""",
            (category, shoot, scene_id))

    def cull_frames(self, shoot: str) -> list[dict[str, Any]]:
        """What the cull engine needs from photos, for the shoot's photos in the library."""
        return self._all(
            f"""SELECT p.id, p.capture_epoch, p.raw_health, p.diagnostic_source_kind,
                       p.tone_family, ex.exposure_bias, ex.shutter_s, ex.f_number, ex.iso
               FROM photos p
               LEFT JOIN exif_meta ex ON ex.photo_id = p.id
               WHERE p.shoot = %s AND NOT p.in_trash AND {_HAS_PRESENT_PIXEL}
               ORDER BY p.capture_epoch NULLS LAST, p.id""", (shoot,))

    # -- shoot_opts ------------------------------------------------------------------------

    def shoot_opts(self, shoot: str) -> dict[str, str]:
        return {r["k"]: r["v"] for r in self._all(
            "SELECT k, v FROM shoot_opts WHERE shoot = %s ORDER BY k", (shoot,))}

    def set_shoot_opt(self, shoot: str, k: str, v: str) -> None:
        self._exec(
            """INSERT INTO shoot_opts (shoot, k, v) VALUES (%s, %s, %s)
               ON CONFLICT (shoot, k) DO UPDATE SET v = EXCLUDED.v""", (shoot, k, v))

    # -- embeddings --------------------------------------------------------------------------

    def embeddings_for_shoot(self, model: str, shoot: str) -> dict[int, np.ndarray]:
        rows = self._all(
            """SELECT e.photo_id, e.vec::text AS vec FROM embeddings e
               JOIN photos p ON p.id = e.photo_id WHERE e.model = %s AND p.shoot = %s""",
            (model, shoot))
        return {r["photo_id"]: parse_halfvec(r["vec"]) for r in rows}

    def missing_embeddings(self, model: str, photo_ids: Sequence[int]) -> list[int]:
        """The given photos without a vector of `model`, in the given order."""
        if not photo_ids:
            return []
        rows = self._all(
            """SELECT i.photo_id
               FROM unnest(%s::bigint[]) WITH ORDINALITY AS i(photo_id, ord)
               WHERE NOT EXISTS (SELECT 1 FROM embeddings e
                                 WHERE e.photo_id = i.photo_id AND e.model = %s)
               ORDER BY i.ord""", (list(photo_ids), model))
        return [r["photo_id"] for r in rows]

    def search(self, model: str, query_vec: Any, *, shoot: str | None = None,
               category: str | None = None, tier: str | None = None,
               limit: int = 50) -> list[dict[str, Any]]:
        """[{photo_id, score}] by cosine similarity (1 - pgvector's <=> distance), best first,
        over photos in the library; category and tier filter on cull_results."""
        dim, literal = halfvec_literal(query_vec)
        params: dict[str, Any] = {
            "q": literal, "shoot": shoot, "cat": category, "tier": tier,
            "limit": max(0, int(limit)),
        }
        if model == "siglip2_b16" and dim == 768:
            # Match idx_embeddings_hnsw_siglip2_b16's cast expression and literal predicate so
            # PostgreSQL's planner uses the partial HNSW index instead of a sequential scan.
            dist = "(e.vec::halfvec(768)) <=> %(q)s::halfvec(768)"
            model_pred = "e.model = 'siglip2_b16' AND e.dim = 768"
        else:
            dist = "e.vec <=> %(q)s::halfvec"
            model_pred = "e.model = %(model)s AND e.dim = %(dim)s"
            params.update(model=model, dim=dim)
        return self._all(
            f"""SELECT e.photo_id, 1 - ({dist}) AS score
               FROM embeddings e
               JOIN photos p ON p.id = e.photo_id
               LEFT JOIN cull_results c ON c.photo_id = e.photo_id
               WHERE {model_pred} AND NOT p.in_trash
                 AND {_HAS_PRESENT_PIXEL}
                 AND (%(shoot)s::text IS NULL OR p.shoot = %(shoot)s::text)
                 AND (%(cat)s::text IS NULL OR c.scene_category = %(cat)s::text)
                 AND (%(tier)s::text IS NULL OR c.tier = %(tier)s::text)
               ORDER BY {dist}, e.photo_id
               LIMIT %(limit)s""",
            params)
