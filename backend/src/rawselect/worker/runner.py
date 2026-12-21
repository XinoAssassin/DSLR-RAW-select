"""The worker: takes a manual scan job (docs/architecture.md §5.2) and runs it shoot by shoot.

scan -> mark what vanished -> reconcile each (rel_dir, stem) -> EXIF -> previews -> ML wide pass
-> (cull mode) sequential-read half decode, diagnostics and crop IQA -> cull -> registered stages,
with progress written to the job row and published on the broker for the server's SSE stream.

Two job modes (§5.2): `ingest_only` indexes an already culled library (display / model previews,
DINOv2 + SigLIP 2 vectors) and never half-decodes a RAW that has an embedded preview; `cull`
adds the LibRaw half_size diagnostic track. Pixel tracks are kept apart (§5.2b):

* display: the embedded preview when its long side is >= 1400 px (capped at 2048); a smaller or
  missing one is replaced by a render of the half decode in cull mode;
* model + exposure: an sRGB copy of the embedded preview whenever it is >= 640 px, never a half
  render; exposure is measured on it and compared only inside one tone family;
* diagnostic: the half decode, read by one sequential prefetch thread (a spinning-disk pool
  streams in file order instead of seeking between workers) and decoded by a thread pool
  (LibRaw and OpenCV release the GIL). Each decode is used once for everything cut from it.

Pool sizes, the ExifTool process count and the prefetch depth come from the host / cgroup CPUs
and RAM (common.hardware.resolve_worker_profile; RAWSELECT_* > 0 overrides). The ingest and
diagnostic pools live as long as the runner, so the per-thread YuNet / MediaPipe detectors stay
warm from one job to the next; run_worker_loop releases them (and the ExifTool processes, and
trims the heap) once the worker has idled for RAWSELECT_WORKER_IDLE_RELEASE_S, and the next job
creates them again.

With rawselect-ml, crop IQA overlaps the diagnostic pass: every IQA_BATCH crops cut are scored
on one background thread while the half decodes go on; the results, like every store write,
are persisted from the job's own thread.

The store is synchronous and the broker asynchronous. The runner drives the broker from its own
event loop on a private thread, so run_scan_job can be called from plain code, a thread pool or
a test, and a Valkey client stays on the one loop it was created on.

An `hdr_export` job (M4-B) renders full-resolution Ultra HDR JPEGs of picked photos under their
saved recipes into RAWSELECT_HDR_EXPORT_DIR, one photo at a time; the library is only read.

CPU only: nothing here imports torch. GPU work goes to rawselect-ml through MlServiceClient;
without one the ML stages are skipped and everything else still runs.
"""
from __future__ import annotations

import asyncio
import logging
import os
import queue
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Coroutine, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import cv2
import numpy as np
from PIL import Image

from ..common.config import Settings
from ..common.hardware import advise_dontneed_fd, resolve_worker_profile, trim_process_memory
from ..common.paths import normalize_rel_dir, resolve_media_file
from ..common.types import PreviewColorSpace, PreviewSourceKind
from ..db.repos import (
    JOB_MODE_CULL,
    JOB_MODE_INGEST_ONLY,
    LogicalPhotoReconcilePlan,
    check_job_mode,
)
from ..imaging import (
    DISPLAY_MIN_EMBEDDED_LONG_SIDE,
    HALF_RENDER_LONG_SIDE,
    MODEL_MIN_EMBEDDED_LONG_SIDE,
    BuiltPreviewArtifacts,
    HdrRecipe,
    RawCorruptError,
    RawDecodeError,
    RawUnsupportedError,
    build_three_tier_previews,
    decode_raw_half,
    prepare_model_srgb_bgr,
    render_preview_from_half,
    store_focus_crop,
    store_model_preview_bgr,
)
from ..imaging import hdr as hdr_engine
from ..ingest import (
    ExifToolPool,
    ExtractedExif,
    ExtractedPreview,
    LogicalPhotoGroup,
    classify_tone_family,
    extract_af_point_norm,
    extract_embedded_preview_decoded,
    extract_exif_fallback,
    scan_directory,
)
from ..pipeline import StageContext, StageRegistry
from ..queue import Job, JobBroker, JobEvent
from ..queue import JobStatus as EventStatus
from ..stages import (
    CullFrameDecision,
    CullFrameInput,
    analyze_half_diagnostic,
    analyze_preview_exposure,
    cull_shoot,
    find_model_file,
)
from ..stages.face_and_classical import LANDMARKER_NAMES, YUNET_NAMES
from .store import M0Store, ignore_eyes_opt

if TYPE_CHECKING:
    from ..ml_service.client import MlServiceClient

log = logging.getLogger(__name__)

T = TypeVar("T")

SCAN_JOB_TYPES = frozenset({"scan", "scan_and_process", "scan_process"})
HDR_EXPORT_JOB_TYPE = "hdr_export"
HDR_EXPORT_QUALITY = 92
JOB_MODES = (JOB_MODE_CULL, JOB_MODE_INGEST_ONLY)
# Below this long side the embedded preview is not the display preview: a cull job renders one
# from the half decode (a Lightroom DNG preview is 1024x683).
HALF_RENDER_BELOW_PX = DISPLAY_MIN_EMBEDDED_LONG_SIDE
# Long side of a half-rendered display preview when the runner has no ML client, i.e. the M0
# single-process setup; with rawselect-ml it is the display-track HALF_RENDER_LONG_SIDE.
M0_HALF_RENDER_LONG_SIDE = 1616
INGEST_CHUNK = 64               # groups reconciled, then EXIF'd in one ExifTool batch
PROGRESS_INTERVAL_S = 0.5       # at most this often to the job row and the event stream
PREFETCH_QUEUE = 6              # default read-ahead; the runner uses hw_profile.prefetch_queue
ML_BATCH = 32                   # previews per rawselect-ml request
IQA_BATCH = 16                  # 768 px crops per crop_blur_iqa request

# rawselect-ml model keys (ml_service.models; not imported, it pulls in the service app)
DINOV2_S = "dinov2_s"
SIGLIP2_B16 = "siglip2_b16"

PHOTO_STATUS_INGESTED = "ingested"
PHOTO_STATUS_INGEST_FAILED = "ingest_failed"

RAW_HEALTH_OK = "ok"
RAW_HEALTH_CORRUPT = "corrupt_raw"
RAW_HEALTH_UNSUPPORTED = "unsupported_raw"
DIAG_SKIPPED_UNSUPPORTED = "skipped_unsupported"
DIAG_CORRUPT = "corrupt_raw"


class PreviewUnavailableError(RuntimeError):
    """Neither an embedded preview nor a half decode could be had from the file."""


class _ExifSource(Protocol):
    def extract_many(self, paths: Sequence[Path]) -> list[ExtractedExif]: ...
    def close(self) -> None: ...


class _LoopThread:
    """A private asyncio loop on a daemon thread, started on first use."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def run(self, coro: Coroutine[Any, Any, T], timeout: float | None = None) -> T:
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(target=self._loop.run_forever,
                                                name="rawselect-worker-loop", daemon=True)
                self._thread.start()
            loop = self._loop
        return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout)

    def close(self) -> None:
        with self._lock:
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
        if loop is None:
            return
        loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=10)
        loop.close()


class _Progress:
    """Job row + broker event, throttled to PROGRESS_INTERVAL_S except when forced."""

    def __init__(self, runner: IngestAndCacheJobRunner, job_id: str) -> None:
        self._runner = runner
        self._job_id = job_id
        self._last = 0.0
        self.context = ""               # '[2/14] 2024/2024-07-11' while a job walks its shoots

    def __call__(self, stage: str, done: int, total: int, *, force: bool = False,
                 message: str = "") -> None:
        now = time.monotonic()
        if not force and now - self._last < PROGRESS_INTERVAL_S:
            return
        self._last = now
        if self.context:
            message = f"{self.context}: {message}" if message else self.context
        self._runner.store.update_job_progress(self._job_id, stage_current=stage,
                                               done_count=done, total_count=total)
        self._runner.publish(JobEvent(self._job_id, EventStatus.RUNNING, stage, done, total,
                                      message))


# ---------------------------------------------------------------------------
# sequential RAW prefetch
# ---------------------------------------------------------------------------

_END = object()


class SequentialRawPrefetcher[T]:
    """One background thread reads the files of `items` in sorted order into a bounded queue of
    (item, bytes | Exception); any number of consumer threads take from it. A spinning-disk pool
    then streams one file after the other at full sequential bandwidth instead of seeking
    between decode workers, and at most `maxsize` files wait in memory.

    A file that cannot be read is handed on as its exception, so every item comes out exactly
    once. get() returns None after the last item (to every consumer) or after close()."""

    def __init__(self, items: Sequence[T], path_of: Callable[[T], Path], *,
                 sort_key: Callable[[T], Any] | None = None,
                 maxsize: int = PREFETCH_QUEUE) -> None:
        self._items = sorted(items, key=sort_key) if sort_key is not None else list(items)
        self._path_of = path_of
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max(1, maxsize))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.bytes_read = 0
        self.order: list[T] = []            # the order the files were read in

    def __enter__(self) -> SequentialRawPrefetcher[T]:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._items)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="rawselect-raw-prefetch",
                                            daemon=True)
            self._thread.start()

    def _put(self, entry: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(entry, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            for item in self._items:
                if self._stop.is_set():
                    return
                data: bytes | Exception
                try:
                    with open(self._path_of(item), "rb") as fh:
                        data = fh.read()
                        advise_dontneed_fd(fh.fileno())
                    self.bytes_read += len(data)
                except Exception as e:      # vanished, unreadable: the consumer records it
                    data = e
                self.order.append(item)
                if not self._put((item, data)):
                    return
        finally:
            self._put(_END)

    def get(self) -> tuple[T, bytes | Exception] | None:
        while True:
            try:
                entry = self._q.get(timeout=0.1)
            except queue.Empty:
                if self._stop.is_set():
                    return None
                continue
            if entry is _END:
                self._q.put(_END)           # the next consumer sees the end as well
                return None
            return entry

    def __iter__(self) -> Iterator[tuple[T, bytes | Exception]]:
        while (entry := self.get()) is not None:
            yield entry

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None:
            self._thread.join(timeout=10)


# ---------------------------------------------------------------------------
# per-job bookkeeping
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _JobPhoto:
    """One logical photo of the scan, as the later passes need it."""
    photo_id: int
    abs_path: Path | None                   # the pixel file (RAW before DNG)
    rel_path: str | None
    pixel_changed: bool = False             # new photo, or its pixel file is new / rewritten
    preview_rebuilt: bool = False           # display and model previews written by this job
    ingest_failed: bool = False
    embedded_long_side: int | None = None   # known when the preview was built by this job


@dataclass(slots=True)
class _Tracks:
    """What one embedded preview (or its absence) yields at ingest."""
    artifacts: BuiltPreviewArtifacts
    model_preview_key: str | None = None
    model_source_kind: str | None = None
    tone_family: str | None = None
    exposure: dict[str, float] | None = None
    embedded_long_side: int | None = None


@dataclass(slots=True)
class _DiagItem:
    photo_id: int
    shoot: str
    abs_path: Path
    rel_path: str
    shutter_s: float | None = None
    focal_35mm: float | None = None
    focal_mm: float | None = None
    model_preview_key: str | None = None
    needs_half_display: bool = False
    saliency_centroid: tuple[float, float] | None = None
    saliency_grid: list[float] | None = None
    af_point_norm: tuple[float, float] | None = None


@dataclass(slots=True)
class _DiagOutcome:
    item: _DiagItem
    status: str                             # ok | corrupt_raw | unsupported_raw | failed
    diagnostic_source: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    faces: list[Any] = field(default_factory=list)
    crop_key: str | None = None
    crop_box: dict | None = None
    half_artifacts: BuiltPreviewArtifacts | None = None
    error: str | None = None


def _new_summary(job_id: str, target: str, mode: str = JOB_MODE_CULL) -> dict[str, Any]:
    return {"job_id": job_id, "status": "running", "target_dir": target or None, "mode": mode,
            "groups": 0, "photos_created": 0, "photos_changed": 0, "missing_marked": 0,
            "exif_saved": 0, "previews_built": 0, "previews_refused": 0,
            "previews_half_rendered": 0, "errors": [], "stages": {},
            "ml": {"embedded": 0, "batches": 0, "skipped": None, "errors": []},
            "diagnostic": {"ran": 0, "ok": 0, "corrupt_raw": 0, "unsupported_raw": 0,
                           "failed": 0, "bytes_read": 0, "errors": []},
            "crop_iqa": {"scored": 0, "skipped": None, "errors": []},
            "cull": {}, "duration_s": 0.0}


def _read_rgb(path: Path) -> np.ndarray | None:
    bgr = cv2.imdecode(np.fromfile(str(path), np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _cached_long_side(root: Path, key: str | None) -> int | None:
    if not key:
        return None
    try:
        with Image.open(Path(root) / key) as im:
            return max(im.size)
    except OSError:
        return None


def _ml_items(result: dict[str, Any], n: int) -> list[dict[str, Any]]:
    items = list(result.get("items") or [])
    if len(items) != n:
        raise RuntimeError(f"rawselect-ml returned {len(items)} items for {n} images")
    return items


class IngestAndCacheJobRunner:
    """Runs scan jobs against a store and a broker. Use as a context manager, or call close():
    it owns an ExifTool pool, the ingest and half-decode thread pools and an event-loop thread.

    `exif_pool` replaces the ExifToolPool built from settings (tests pass a fake). `ml_client`
    reaches rawselect-ml; without it the ML wide pass and the crop IQA are skipped, and a
    half-rendered display preview keeps the M0 1616 px unless `half_render_long_side` says
    otherwise."""

    def __init__(self, settings: Settings, store: M0Store, broker: JobBroker,
                 stage_registry: StageRegistry | None = None, *,
                 exif_pool: _ExifSource | None = None,
                 ml_client: MlServiceClient | None = None,
                 half_render_long_side: int | None = None) -> None:
        self.settings = settings
        self.store = store
        self.broker = broker
        self.ml_client = ml_client
        self.stage_registry = (stage_registry if stage_registry is not None
                               else StageRegistry(store.stage_state_store()))
        self.half_render_long_side = half_render_long_side or (
            HALF_RENDER_LONG_SIDE if ml_client is not None else M0_HALF_RENDER_LONG_SIDE)
        self.hw_profile = resolve_worker_profile(settings)
        self._exif_pool = exif_pool
        self._owns_exif_pool = exif_pool is None
        self._ingest_pool: ThreadPoolExecutor | None = None
        self._diag_pool: ThreadPoolExecutor | None = None
        self._loop = _LoopThread()

    # -- plumbing ----------------------------------------------------------------

    def __enter__(self) -> IngestAndCacheJobRunner:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        for pool in (self._ingest_pool, self._diag_pool):
            if pool is not None:
                pool.shutdown(wait=True)
        self._ingest_pool = self._diag_pool = None
        if self._owns_exif_pool and self._exif_pool is not None:
            self._exif_pool.close()
            self._exif_pool = None
        self._loop.close()

    def release_idle_resources(self) -> bool:
        """Shut down the ingest and half-decode pools and the owned ExifTool processes, then
        trim the process heap; the next job creates them again. The event loop and an injected
        ExifTool source stay. Returns False when there was nothing to release."""
        if not (self._diag_pool is not None or self._ingest_pool is not None
                or (self._owns_exif_pool and self._exif_pool is not None)):
            return False
        if self._diag_pool is not None:
            self._diag_pool.shutdown(wait=True)
            self._diag_pool = None
        if self._ingest_pool is not None:
            self._ingest_pool.shutdown(wait=True)
            self._ingest_pool = None
        if self._owns_exif_pool and self._exif_pool is not None:
            self._exif_pool.close()
            self._exif_pool = None
        trim_process_memory()
        return True

    def run_async(self, coro: Coroutine[Any, Any, T], timeout: float | None = None) -> T:
        """Run a broker coroutine on the runner's loop and wait for it."""
        return self._loop.run(coro, timeout)

    def publish(self, event: JobEvent) -> None:
        """Best effort: a broker hiccup must not fail the job it reports on."""
        try:
            self.run_async(self.broker.publish(event), timeout=10)
        except Exception as e:
            log.warning("job %s: progress event not published: %s", event.job_id, e)

    def _exif(self) -> _ExifSource:
        if self._exif_pool is None:
            self._exif_pool = ExifToolPool(size=max(1, self.hw_profile.exiftool_pool_size))
        return self._exif_pool

    def _get_ingest_pool(self) -> ThreadPoolExecutor | None:
        """The preview-building pool, kept across jobs; None with a single decode worker."""
        if self.hw_profile.raw_decode_workers <= 1:
            return None
        if self._ingest_pool is None:
            self._ingest_pool = ThreadPoolExecutor(
                max_workers=self.hw_profile.raw_decode_workers,
                thread_name_prefix="rawselect-ingest")
        return self._ingest_pool

    def _get_diag_pool(self) -> ThreadPoolExecutor:
        """The half-decode pool, kept across jobs so each thread's YuNet / FaceLandmarker
        (stages.face_and_classical, thread-local) is loaded once per worker, not per job."""
        if self._diag_pool is None:
            self._diag_pool = ThreadPoolExecutor(
                max_workers=max(1, self.hw_profile.raw_decode_workers),
                thread_name_prefix="rawselect-half")
        return self._diag_pool

    def _model_file(self, names: tuple[str, ...]) -> Path | None:
        """A face model in settings.models_dir, else bundled /app/models or temp dirs."""
        return find_model_file(names, models_dir=Path(self.settings.models_dir))

    def log_face_model_status(self) -> tuple[Path | None, Path | None]:
        """Log face diagnostic model readiness on startup and return the resolved paths."""
        yunet = self._model_file(YUNET_NAMES)
        landmarker = self._model_file(LANDMARKER_NAMES)
        if yunet is not None and landmarker is not None:
            log.info("worker: face diagnostics ready (yunet=%s, landmarker=%s)", yunet, landmarker)
        else:
            log.warning(
                "worker: missing face diagnostic model(s) (yunet=%s, landmarker=%s); "
                "portrait face/blink culling will be disabled or degraded",
                yunet or "MISSING",
                landmarker or "MISSING",
            )
        return (yunet, landmarker)

    # -- jobs --------------------------------------------------------------------

    def run_job(self, job: Job) -> dict:
        """Dispatch one job taken off the broker. A job the server did not record (e.g. pushed
        by hand) gets a row under the broker's job id first."""
        params = job.params or {}
        target = params.get("target_dir", params.get("target_rel_dir"))
        mode = str(params.get("mode") or JOB_MODE_CULL)
        existing = self.store.get_job(job.job_id)
        if existing is None:
            self.store.create_job(job.job_type, target, job_id=job.job_id,
                                  mode=mode if mode in JOB_MODES else JOB_MODE_CULL)
        elif existing["status"] == "cancelled":
            log.info("job %s was cancelled before it started", job.job_id)
            return {"job_id": job.job_id, "status": "cancelled"}
        if job.job_type == HDR_EXPORT_JOB_TYPE:
            return self.run_hdr_export_job(job.job_id, params.get("photo_ids") or [],
                                           quality=params.get("quality", HDR_EXPORT_QUALITY))
        err = None
        if job.job_type not in SCAN_JOB_TYPES:
            err = f"unknown job type {job.job_type!r}"
        elif mode not in JOB_MODES:
            err = f"unknown job mode {mode!r}"
        if err is not None:
            self.store.update_job_progress(job.job_id, status="failed", error=err)
            self.publish(JobEvent(job.job_id, EventStatus.FAILED, message=err))
            return {"job_id": job.job_id, "status": "failed", "error": err}
        return self.run_scan_job(job.job_id, target,
                                 retry_failed=bool(params.get("retry_failed", False)),
                                 mode=mode, recursive=bool(params.get("recursive", True)))

    def run_scan_job(self, job_id: Any, target_rel_dir: str | None = None,
                     retry_failed: bool = False, *, mode: str = JOB_MODE_CULL,
                     recursive: bool = True) -> dict:
        """Scan media_root (or one directory under it; with recursive=False not its
        subdirectories), bring the store up to date, run the mode's passes and the registered
        stages. A scan that spans several directories is processed one directory (shoot) at a
        time, ingest through cull, so the first shoots are usable while the later ones are
        still to come; the registered stages run once at the end over every photo. Per-photo
        failures are counted and the job still completes; anything else marks the job failed.
        Returns a summary dict."""
        job_id = str(job_id)
        t0 = time.perf_counter()
        summary = _new_summary(job_id, target_rel_dir or "", mode)
        progress = _Progress(self, job_id)
        try:
            check_job_mode(mode)
            target = normalize_rel_dir(target_rel_dir or "")
            summary["target_dir"] = target or None
            if not self.store.update_job_progress(job_id, status="running", stage_current="scan",
                                                  done_count=0, total_count=0):
                cur = self.store.get_job(job_id)
                if cur is not None and cur["status"] == "cancelled":
                    log.info("job %s was cancelled right before scan started", job_id)
                    summary["status"] = "cancelled"
                    return summary
            progress("scan", 0, 0, force=True, message=f"scanning {target or '/'} ({mode})")

            groups = scan_directory(Path(self.settings.media_root), target or None,
                                    self.settings.trash_dirname, recursive=recursive)
            seen = {f.rel_path for g in groups
                    for f in (*g.raw_files, *g.dng_files, *g.companion_files)}
            summary["groups"] = len(groups)
            summary["missing_marked"] = self.store.mark_missing_under(target, seen,
                                                                      recursive=recursive)

            by_dir: dict[str, list[LogicalPhotoGroup]] = {}
            for g in groups:                # scan order: rel_dir, then stem
                by_dir.setdefault(g.rel_dir, []).append(g)
            if len(by_dir) <= 1:
                photo_ids = self._process_groups(groups, mode, summary, progress, retry_failed)
            else:
                photo_ids = []
                for idx, (rel_dir, dir_groups) in enumerate(by_dir.items(), 1):
                    progress.context = f"[{idx}/{len(by_dir)}] {rel_dir or '/'}"
                    photo_ids += self._process_groups(dir_groups, mode, summary, progress,
                                                      retry_failed)
                progress.context = ""
            self._run_stages(job_id, photo_ids, summary, progress, retry_failed)

            summary["status"] = "done"
            summary["duration_s"] = round(time.perf_counter() - t0, 3)
            n = len(groups)
            self.store.update_job_progress(job_id, status="done", done_count=n, total_count=n)
            self.publish(JobEvent(job_id, EventStatus.SUCCEEDED, "done", n, n,
                                  _summary_message(summary)))
        except Exception as e:
            self._fail_job(job_id, summary, e, t0)
        return summary

    def _process_groups(self, groups: list[LogicalPhotoGroup], mode: str, summary: dict,
                        progress: _Progress, retry_failed: bool) -> list[int]:
        """Ingest -> ML wide pass -> (cull mode) half diagnostics, crop IQA and cull of the
        shoots touched. Returns the photo ids, for the registered stages."""
        job_photos = self._ingest(groups, summary, progress)
        saliency = self._ml_wide_pass(job_photos, summary, progress)
        if mode == JOB_MODE_CULL:
            photos = {jp.photo_id: self.store.get_photo(jp.photo_id) for jp in job_photos}
            already_scored: set[int] = set()
            diagnosed = self._diagnostic_pass(job_photos, photos, saliency, summary,
                                              progress, retry_failed,
                                              already_scored=already_scored)
            self._crop_iqa_pass(job_photos, photos, diagnosed, summary, progress,
                                already_scored=already_scored)
            shoots = sorted({p["shoot"] for p in photos.values() if p is not None})
            self._cull_pass(shoots, summary, progress)
        return [jp.photo_id for jp in job_photos]

    def _fail_job(self, job_id: str, summary: dict, e: Exception, t0: float) -> None:
        log.exception("job %s failed", job_id)
        err = f"{type(e).__name__}: {e}"
        summary.update(status="failed", error=err, duration_s=round(time.perf_counter() - t0, 3))
        try:
            self.store.update_job_progress(job_id, status="failed", error=err)
        except Exception:
            log.exception("job %s: could not record the failure", job_id)
        self.publish(JobEvent(job_id, EventStatus.FAILED, message=err))

    # -- HDR export (docs/hdr-export-plan.md §3) --------------------------------------------

    def run_hdr_export_job(self, job_id: Any, photo_ids: Sequence[Any],
                           quality: Any = HDR_EXPORT_QUALITY) -> dict:
        """Full-resolution Ultra HDR JPEG of each photo under its saved recipe (the default
        one when none was saved), written to <hdr_export_dir>/<shoot>/<stem>_hdr.jpg. One
        photo at a time: a 42 MP linear float decode is ~0.5 GB. A photo that fails is
        recorded in summary["errors"] and the batch goes on; the library is only read."""
        job_id = str(job_id)
        t0 = time.perf_counter()
        summary: dict[str, Any] = {"job_id": job_id, "job_type": HDR_EXPORT_JOB_TYPE,
                                   "status": "running", "photos": 0, "exported": 0,
                                   "files": [], "errors": [], "duration_s": 0.0}
        progress = _Progress(self, job_id)
        try:
            root = hdr_export_root(self.settings)
            q = int(quality)
            if not 1 <= q <= 100:
                raise ValueError(f"quality must be 1..100, got {q}")
            ids = list(dict.fromkeys(int(p) for p in photo_ids))
            n = summary["photos"] = len(ids)
            if not self.store.update_job_progress(job_id, status="running",
                                                  stage_current="hdr_export",
                                                  done_count=0, total_count=n):
                cur = self.store.get_job(job_id)
                if cur is not None and cur["status"] == "cancelled":
                    log.info("job %s was cancelled right before hdr_export started", job_id)
                    summary["status"] = "cancelled"
                    return summary
            progress("hdr_export", 0, n, force=True, message=f"exporting {n} HDR JPEG(s)")
            for i, pid in enumerate(ids):
                try:
                    rel = self._export_hdr_one(pid, root, q)
                    summary["files"].append({"photo_id": pid, "relpath": rel})
                    summary["exported"] += 1
                except Exception as e:
                    log.warning("HDR export of photo %s failed: %s", pid, e)
                    summary["errors"].append({"photo_id": pid,
                                              "error": f"{type(e).__name__}: {e}"})
                progress("hdr_export", i + 1, n)
            summary["status"] = "done"
            summary["duration_s"] = round(time.perf_counter() - t0, 3)
            self.store.update_job_progress(job_id, status="done", done_count=n, total_count=n)
            self.publish(JobEvent(job_id, EventStatus.SUCCEEDED, "hdr_export", n, n,
                                  f"{summary['exported']}/{n} HDR JPEG(s) exported, "
                                  f"{len(summary['errors'])} errors"))
        except Exception as e:
            self._fail_job(job_id, summary, e, t0)
        return summary

    def _export_hdr_one(self, photo_id: int, root: Path, quality: int) -> str:
        """Render one photo and write it atomically under root; returns the path relative
        to root, as recorded by mark_hdr_exported."""
        photo = self.store.get_photo(photo_id)
        if photo is None:
            raise LookupError(f"no photo {photo_id}")
        if not photo.get("pixel_rel_path"):
            raise FileNotFoundError(f"photo {photo_id} has no RAW / DNG in the library")
        src = resolve_media_file(Path(self.settings.media_root), photo["pixel_rel_path"])
        recipe = hdr_recipe_from_row(self.store.get_hdr_recipe(photo_id))
        mean_prev = (self.store.get_quality_metrics(photo_id) or {}).get("mean_prev")
        fallback_exif = {**(photo.get("exif") or {}), "capture_time": photo.get("capture_time")}
        jpeg, _meta = hdr_engine.render_hdr_from_path(
            src, recipe, half_size=False, target_mean_srgb=_opt_float(mean_prev),
            quality=quality, copy_exif=True, fallback_exif=fallback_exif)
        rel = hdr_export_relpath(photo)
        dest = root.joinpath(*rel.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_bytes(jpeg)
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        self.store.mark_hdr_exported(photo_id, rel)
        return rel

    # -- ingest ------------------------------------------------------------------

    def _ingest(self, groups: list[LogicalPhotoGroup], summary: dict,
                progress: _Progress) -> list[_JobPhoto]:
        total = len(groups)
        progress("ingest", 0, total, force=True)
        job_photos: list[_JobPhoto] = []
        pool = self._get_ingest_pool() if total > 1 else None
        done = 0
        for start in range(0, total, INGEST_CHUNK):
            chunk = groups[start:start + INGEST_CHUNK]
            work: list[tuple[_JobPhoto, LogicalPhotoReconcilePlan, Path]] = []
            skipped_in_chunk = 0
            for group in chunk:
                pid, plan = self.store.reconcile_scanned_group(group)
                if pid is None:
                    skipped_in_chunk += 1
                    continue
                summary["photos_created"] += plan.creates_photo
                summary["photos_changed"] += plan.has_file_changes and not plan.creates_photo
                pixel = plan.preferred_pixel_file
                jp = _JobPhoto(pid, None, None)
                job_photos.append(jp)
                if pixel is None:
                    skipped_in_chunk += 1
                    continue
                jp.abs_path, jp.rel_path = _abs_path(group, pixel.rel_path), pixel.rel_path
                pixel_changed = any(f.rel_path == pixel.rel_path
                                    for f in (*plan.new_files, *plan.changed_files))
                jp.pixel_changed = plan.creates_photo or pixel_changed
                if plan.creates_photo or plan.should_regenerate_preview or pixel_changed:
                    work.append((jp, plan, jp.abs_path))
                else:
                    skipped_in_chunk += 1
            done += skipped_in_chunk
            exifs = self._extract_exif([path for _, _, path in work])
            preview_futs: dict[int, Future[_Tracks]] = {}
            if pool is not None:
                need_preview = [
                    (i, path, exif)
                    for i, ((_, plan, path), exif) in enumerate(zip(work, exifs, strict=True))
                    if not isinstance(exif, Exception) and plan.should_regenerate_preview
                ]
                if len(need_preview) > 1:
                    for i, path, exif in need_preview:
                        preview_futs[i] = pool.submit(
                            self._build_tracks, path, exif, defer_half=True)
            try:
                for i, ((jp, plan, path), exif) in enumerate(zip(work, exifs, strict=True)):
                    self._ingest_photo(jp, plan, path, exif, summary,
                                       tracks_future=preview_futs.get(i))
                    done += 1
                    progress("ingest", min(done, total), total)
            finally:            # the pool outlives the job: no build may run on past its chunk
                wait(preview_futs.values())
            progress("ingest", min(start + len(chunk), total), total)
        progress("ingest", total, total, force=True)
        return job_photos

    def _extract_exif(self, paths: list[Path]) -> list[ExtractedExif | Exception]:
        """EXIF in one batch; a batch that raises (a file vanished mid-job) is redone file by
        file so only that file fails."""
        if not paths:
            return []
        try:
            return list(self._exif().extract_many(paths))
        except Exception as e:
            log.warning("EXIF batch of %d failed (%s); retrying file by file", len(paths), e)
        out: list[ExtractedExif | Exception] = []
        for p in paths:
            try:
                out.append(self._exif().extract_many([p])[0])
            except Exception as e:
                try:
                    out.append(extract_exif_fallback(p))
                except Exception:
                    out.append(e)
        return out

    def _ingest_photo(self, jp: _JobPhoto, plan: LogicalPhotoReconcilePlan, path: Path,
                      exif: ExtractedExif | Exception, summary: dict, *,
                      tracks_future: Future[_Tracks] | None = None) -> None:
        pid = jp.photo_id
        try:
            if isinstance(exif, Exception):
                raise exif
            self.store.save_exif(pid, exif)
            summary["exif_saved"] += 1
            af_pt = extract_af_point_norm(exif.raw_tags, exif.orient_flip,
                                          exif.raw_width, exif.raw_height)
            if af_pt is not None:
                self.store.save_quality_metrics(
                    pid, {"af_point_norm": [round(af_pt[0], 5), round(af_pt[1], 5)]})
            if plan.should_regenerate_preview:
                # no half decode while an embedded preview exists: a cull job renders the
                # display preview from the half decode it makes anyway (decode once)
                tracks = (tracks_future.result() if tracks_future is not None
                          else self._build_tracks(path, exif, defer_half=True))
                if self.store.save_preview_artifacts(pid, tracks.artifacts):
                    summary["previews_built"] += 1
                    summary["previews_half_rendered"] += (
                        tracks.artifacts.source_kind is PreviewSourceKind.HALF_RENDERED)
                    self._save_tracks(pid, tracks)
                    jp.preview_rebuilt = True
                    jp.embedded_long_side = tracks.embedded_long_side
                else:
                    summary["previews_refused"] += 1
            if plan.creates_photo or plan.should_regenerate_preview:
                self.store.set_photo_status(pid, PHOTO_STATUS_INGESTED)
        except Exception as e:
            log.warning("ingest failed for %s: %s", path, e)
            jp.ingest_failed = True
            summary["errors"].append({"photo_id": pid, "rel_path": plan.preferred_pixel_file
                                      and plan.preferred_pixel_file.rel_path,
                                      "error": f"{type(e).__name__}: {e}"})
            self.store.set_photo_status(pid, PHOTO_STATUS_INGEST_FAILED)

    def _save_tracks(self, pid: int, tracks: _Tracks) -> None:
        self.store.save_photo_tracks(pid, model_preview_key=tracks.model_preview_key,
                                     model_source_kind=tracks.model_source_kind,
                                     tone_family=tracks.tone_family, preview_pipeline_ver=2)
        if tracks.exposure is not None:
            self.store.save_quality_metrics(pid, tracks.exposure)

    def build_preview(self, path: Path, exif: ExtractedExif) -> BuiltPreviewArtifacts:
        """The three cache tiers for one RAW/DNG. An embedded preview of at least
        HALF_RENDER_BELOW_PX is used as is (capped at 2048 px); a smaller or missing one is
        replaced by an upright render of the LibRaw half decode (orient_flip 0). A half
        decode that fails falls back to the embedded preview when there is one."""
        return self._build_tracks(path, exif, defer_half=False).artifacts

    def _build_tracks(self, path: Path, exif: ExtractedExif, *, defer_half: bool) -> _Tracks:
        """Display artifacts plus the model / exposure track of the embedded preview. With
        defer_half, a small embedded preview is kept for display (the cull pass replaces it)
        and the half decode only runs when there is no embedded preview at all."""
        extracted = extract_embedded_preview_decoded(path)
        preview: ExtractedPreview | None = extracted[0] if extracted is not None else None
        bgr: np.ndarray | None = extracted[1] if extracted is not None else None
        flip, cs = exif.orient_flip, exif.colorspace
        out_model: str | None = None
        tone = exposure = long_side = None
        if preview is not None and bgr is not None:
            long_side = max(preview.width, preview.height)
            tone = classify_tone_family(path.suffix, exif.camera_make)
            model_bgr = prepare_model_srgb_bgr(bgr, flip, cs)
            if long_side >= MODEL_MIN_EMBEDDED_LONG_SIDE:
                out_model = store_model_preview_bgr(model_bgr, Path(self.settings.previews_dir))
            e = analyze_preview_exposure(cv2.cvtColor(model_bgr, cv2.COLOR_BGR2RGB))
            exposure = {"mean_prev": e.mean_prev, "clip_hi_prev": e.clip_hi_prev,
                        "clip_lo_prev": e.clip_lo_prev}
        artifacts = None
        if preview is None or (long_side is not None and long_side < HALF_RENDER_BELOW_PX
                               and not defer_half):
            try:
                half = decode_raw_half(path)
                jpeg, _, _ = render_preview_from_half(half.rgb, self.half_render_long_side)
                artifacts = build_three_tier_previews(
                    jpeg, 0, PreviewColorSpace.SRGB, PreviewSourceKind.HALF_RENDERED,
                    Path(self.settings.thumbs_dir), Path(self.settings.previews_dir))
            except Exception as e:
                if preview is None:
                    raise PreviewUnavailableError(
                        f"no embedded preview and no half decode for {path.name}: {e}") from e
                log.info("half decode of %s failed (%s); keeping the %dx%d embedded preview",
                         path.name, e, preview.width, preview.height)
        if artifacts is None:
            assert preview is not None
            artifacts = build_three_tier_previews(
                preview.jpeg_bytes, flip, cs, preview.source_kind,
                Path(self.settings.thumbs_dir), Path(self.settings.previews_dir),
                decoded_bgr=bgr)
        return _Tracks(artifacts=artifacts, model_preview_key=out_model,
                       model_source_kind=(preview.source_kind.value
                                          if out_model is not None and preview else None),
                       tone_family=tone, exposure=exposure, embedded_long_side=long_side)

    # -- ML wide pass ------------------------------------------------------------------

    def _ml_wide_pass(self, job_photos: list[_JobPhoto], summary: dict,
                      progress: _Progress) -> dict[int, dict[str, Any]]:
        """DINOv2-S and SigLIP 2 on the model-track preview of every photo of the job that has
        no vectors yet or got a new preview. Returns photo_id -> saliency for the half
        diagnostics (also stored in quality_metrics.extra)."""
        ml = summary["ml"]
        if self.ml_client is None:
            ml["skipped"] = "no ml_client"
            return {}
        ids = [jp.photo_id for jp in job_photos if not jp.ingest_failed]
        need = ({jp.photo_id for jp in job_photos if jp.preview_rebuilt}
                | set(self.store.missing_embeddings(DINOV2_S, ids))
                | set(self.store.missing_embeddings(SIGLIP2_B16, ids)))
        todo: list[tuple[int, str]] = []
        for pid in ids:
            if pid not in need:
                continue
            photo = self.store.get_photo(pid)
            key = photo and (photo["model_preview_key"] or photo["preview_srgb_key"])
            if key:
                todo.append((pid, key))
        saliency: dict[int, dict[str, Any]] = {}
        total = len(todo)
        progress("ml_embed", 0, total, force=True)
        for start in range(0, total, ML_BATCH):
            batch = todo[start:start + ML_BATCH]
            keys = [k for _, k in batch]
            try:
                dino = self.ml_client.infer_dinov2(keys)
                items = _ml_items(dino, len(batch))
                self.store.save_embeddings(
                    DINOV2_S, str(dino["version"]), str(dino["backend"]), int(dino["dim"]),
                    [(pid, it["embedding"]) for (pid, _), it in zip(batch, items, strict=True)])
                for (pid, _), it in zip(batch, items, strict=True):
                    sal = {"saliency_centroid": it.get("saliency_centroid"),
                           "saliency_grid_16x16": it.get("saliency_grid_16x16")}
                    saliency[pid] = sal
                    self.store.save_quality_metrics(pid, sal)
                sig = self.ml_client.infer_siglip2(keys)
                items = _ml_items(sig, len(batch))
                self.store.save_embeddings(
                    SIGLIP2_B16, str(sig["version"]), str(sig["backend"]), int(sig["dim"]),
                    [(pid, it["embedding"]) for (pid, _), it in zip(batch, items, strict=True)])
                for (pid, _), it in zip(batch, items, strict=True):
                    self.store.save_quality_metrics(pid, {
                        k: v for k, v in it.items() if k == "frame_cat" or k.startswith("s_")})
                ml["embedded"] += len(batch)
                ml["batches"] += 1
            except Exception as e:      # the service down or refusing: the job goes on
                log.warning("ML wide pass batch at %d failed: %s", start, e)
                ml["errors"].append(f"{type(e).__name__}: {e}")
            progress("ml_embed", min(start + len(batch), total), total)
        progress("ml_embed", total, total, force=True)
        return saliency

    # -- cull mode: sequential half decode ---------------------------------------------

    def _needs_half_display(self, jp: _JobPhoto, photo: dict) -> bool:
        """Whether the display track still waits for a render of the half decode: no preview
        yet, or a Lightroom DNG preview under HALF_RENDER_BELOW_PX. A raw_native preview is
        never replaced (§5.1 rule 3), nor is a half render."""
        kind = photo.get("preview_source_kind")
        if kind is None:
            return True
        if kind != PreviewSourceKind.DNG_EMBEDDED:
            return False
        long_side = (jp.embedded_long_side if jp.preview_rebuilt
                     else _cached_long_side(Path(self.settings.previews_dir),
                                            photo.get("preview_orig_key")))
        return long_side is None or long_side < HALF_RENDER_BELOW_PX

    def _diag_items(self, job_photos: list[_JobPhoto], photos: dict[int, dict | None],
                    saliency: dict[int, dict[str, Any]], retry_failed: bool) -> list[_DiagItem]:
        items = []
        for jp in job_photos:
            photo = photos.get(jp.photo_id)
            if jp.ingest_failed or jp.abs_path is None or jp.rel_path is None or photo is None:
                continue
            due = (jp.pixel_changed or photo.get("diagnostic_source_kind") is None
                   or (retry_failed and photo.get("raw_health") != RAW_HEALTH_OK))
            if not due:
                continue
            exif = photo.get("exif") or {}
            stored_qm = self.store.get_quality_metrics(jp.photo_id) or {}
            sal = saliency.get(jp.photo_id) or stored_qm
            centroid = sal.get("saliency_centroid") or stored_qm.get("saliency_centroid")
            sal_grid = sal.get("saliency_grid_16x16") or stored_qm.get("saliency_grid_16x16")
            af_pt = stored_qm.get("af_point_norm")
            items.append(_DiagItem(
                photo_id=jp.photo_id, shoot=photo["shoot"], abs_path=jp.abs_path,
                rel_path=jp.rel_path, shutter_s=exif.get("shutter_s"),
                focal_35mm=exif.get("focal_35mm"), focal_mm=exif.get("focal_length_mm"),
                model_preview_key=photo.get("model_preview_key"),
                needs_half_display=self._needs_half_display(jp, photo),
                saliency_centroid=tuple(centroid) if centroid else None,
                saliency_grid=sal_grid,
                af_point_norm=(float(af_pt[0]), float(af_pt[1]))
                if isinstance(af_pt, list | tuple) and len(af_pt) >= 2 else None))
        return items

    def _diagnostic_pass(self, job_photos: list[_JobPhoto], photos: dict[int, dict | None],
                         saliency: dict[int, dict[str, Any]], summary: dict,
                         progress: _Progress, retry_failed: bool, *,
                         already_scored: set[int] | None = None) -> list[int]:
        """Half decode + diagnostics of every photo due, files read in rel_path order by one
        SequentialRawPrefetcher thread (hw_profile.prefetch_queue files ahead) and decoded by
        up to hw_profile.raw_decode_workers threads of the runner's reusable half-decode pool.
        With an ml_client, each full IQA_BATCH of crops is scored on one background thread
        meanwhile; the ids it handled (scored or failed) are added to `already_scored`, the
        rest is left to _crop_iqa_pass. All results are written from this thread. Returns the
        photo ids diagnosed ok."""
        items = self._diag_items(job_photos, photos, saliency, retry_failed)
        diag = summary["diagnostic"]
        iqa = summary["crop_iqa"]
        total = len(items)
        progress("diagnose", 0, total, force=True)
        if not items:
            return []
        yunet, landmarker = self._model_file(YUNET_NAMES), self._model_file(LANDMARKER_NAMES)
        results: queue.Queue[_DiagOutcome] = queue.Queue()
        ok_ids: list[int] = []
        workers = max(1, min(self.hw_profile.raw_decode_workers, total))
        pending_iqa: list[tuple[int, str]] = []
        iqa_futures: list[tuple[list[tuple[int, str]], Future[dict[str, Any]]]] = []
        iqa_pool: ThreadPoolExecutor | None = None

        def consume(prefetcher: SequentialRawPrefetcher[_DiagItem]) -> None:
            for item, data in prefetcher:
                results.put(self._diagnose_one(item, data, yunet, landmarker))

        def _drain_iqa(block: bool = False) -> None:
            """Persist the crop IQA batches that came back (all of them with block)."""
            for entry in list(iqa_futures):
                batch, fut = entry
                if not (block or fut.done()):
                    continue
                iqa_futures.remove(entry)
                try:
                    for (pid, _), it in zip(batch, _ml_items(fut.result(), len(batch)),
                                            strict=True):
                        self.store.save_quality_metrics(pid, {
                            k: it.get(k) for k in ("topiq_crop", "arniqa_crop", "liqe_score",
                                                   "liqe_blur_prob")})
                    iqa["scored"] += len(batch)
                except Exception as e:  # the service down or refusing: the job goes on
                    log.warning("async crop IQA batch of %d failed: %s", len(batch), e)
                    iqa["errors"].append(f"{type(e).__name__}: {e}")
                if already_scored is not None:  # failed too: _crop_iqa_pass must not retry it
                    already_scored.update(pid for pid, _ in batch)

        pool = self._get_diag_pool()
        futures: list[Future[None]] = []
        try:
            with SequentialRawPrefetcher(items, lambda it: it.abs_path,
                                         sort_key=lambda it: it.rel_path,
                                         maxsize=self.hw_profile.prefetch_queue) as prefetcher:
                futures = [pool.submit(consume, prefetcher) for _ in range(workers)]
                done = 0
                while done < total:
                    _drain_iqa()
                    try:
                        outcome = results.get(timeout=0.5)
                    except queue.Empty:
                        if all(f.done() for f in futures) and results.empty():
                            break
                        continue
                    done += 1
                    if self._persist_diag(outcome, summary):
                        ok_ids.append(outcome.item.photo_id)
                        if self.ml_client is not None and outcome.crop_key is not None:
                            pending_iqa.append((outcome.item.photo_id, outcome.crop_key))
                            if len(pending_iqa) >= IQA_BATCH:
                                full = pending_iqa[:IQA_BATCH]
                                del pending_iqa[:IQA_BATCH]
                                if iqa_pool is None:
                                    iqa_pool = ThreadPoolExecutor(
                                        max_workers=1, thread_name_prefix="rawselect-iqa-async")
                                iqa_futures.append((full, iqa_pool.submit(
                                    self.ml_client.infer_crop_blur_iqa, [k for _, k in full])))
                    progress("diagnose", done, total)
                diag["bytes_read"] += prefetcher.bytes_read
        finally:
            # the prefetcher is closed, so every consumer returns; the pool lives on, but no
            # consumer of this job may outlive it
            for f in futures:
                try:
                    f.result()
                except Exception as e:
                    log.error("half-decode consumer died: %s", e)
            try:
                _drain_iqa(block=True)
            finally:
                if iqa_pool is not None:
                    iqa_pool.shutdown(wait=True)
        progress("diagnose", total, total, force=True,
                 message=f"diagnose: {len(ok_ids)}/{total} ok")
        return ok_ids

    def _diagnose_one(self, item: _DiagItem, data: bytes | Exception,
                      yunet: Path | None, landmarker: Path | None) -> _DiagOutcome:
        """CPU work for one file, on a pool thread: decode once, then cut the focus crop, the
        diagnostics and (when the display track needs it) the half-rendered preview from the
        same pixels. Never raises."""
        if isinstance(data, Exception):
            return _DiagOutcome(item, "failed", error=f"read: {type(data).__name__}: {data}")
        try:
            decoded = decode_raw_half(data)
        except RawUnsupportedError as e:
            return _DiagOutcome(item, RAW_HEALTH_UNSUPPORTED, error=str(e))
        except (RawCorruptError, RawDecodeError) as e:
            return _DiagOutcome(item, RAW_HEALTH_CORRUPT, error=str(e))
        except Exception as e:
            return _DiagOutcome(item, "failed", error=f"decode: {type(e).__name__}: {e}")
        del data
        try:
            previews_dir = Path(self.settings.previews_dir)
            res = analyze_half_diagnostic(
                decoded.rgb, dino_saliency_centroid=item.saliency_centroid,
                dino_saliency_grid_16x16=item.saliency_grid,
                af_point_norm=item.af_point_norm, shutter_s=item.shutter_s,
                focal_35mm=item.focal_35mm, focal_mm=item.focal_mm,
                yunet_path=yunet, landmarker_path=landmarker)
            crop_key = store_focus_crop(res.crop_jpeg, previews_dir)
            if item.model_preview_key:
                prev = _read_rgb(previews_dir / item.model_preview_key)
                if prev is not None:            # face exposure, on the embedded preview only
                    analyze_preview_exposure(prev, res.faces)
            half_artifacts = None
            if item.needs_half_display:
                jpeg, _, _ = render_preview_from_half(decoded.rgb, self.half_render_long_side)
                half_artifacts = build_three_tier_previews(
                    jpeg, 0, PreviewColorSpace.SRGB, PreviewSourceKind.HALF_RENDERED,
                    Path(self.settings.thumbs_dir), previews_dir)
            metrics = {
                "lapvar_half_global": res.lapvar_half_global,
                "lapvar_tile_max": res.lapvar_tile_max, "lapvar_tile_med": res.lapvar_tile_med,
                "tile_max_cx": res.tile_max_cx, "tile_max_cy": res.tile_max_cy,
                "subject_mask_sharpness": res.subject_mask_sharpness,
                "subject_bg_sharpness_ratio": res.subject_bg_sharpness_ratio,
                "directional_anisotropy": res.directional_anisotropy,
                "spectral_high_freq_ratio": res.spectral_high_freq_ratio,
                "safe_shutter_ratio": res.safe_shutter_ratio,
                "dino_roi_lap_p90": res.dino_roi_lap_p90,
                "crop_center_source": res.crop_center_source,
                "half_width": decoded.width, "half_height": decoded.height}
            return _DiagOutcome(item, "ok", diagnostic_source=decoded.diagnostic_source,
                                metrics=metrics, faces=list(res.faces), crop_key=crop_key,
                                crop_box={**res.crop_box, "source": res.crop_center_source},
                                half_artifacts=half_artifacts)
        except Exception as e:
            log.exception("diagnostics failed for %s", item.rel_path)
            return _DiagOutcome(item, "failed", error=f"{type(e).__name__}: {e}")

    def _persist_diag(self, out: _DiagOutcome, summary: dict) -> bool:
        diag = summary["diagnostic"]
        diag["ran"] += 1
        pid = out.item.photo_id
        try:
            if out.status == RAW_HEALTH_CORRUPT:
                diag["corrupt_raw"] += 1
                self.store.save_photo_tracks(pid, raw_health=RAW_HEALTH_CORRUPT,
                                             diagnostic_source_kind=DIAG_CORRUPT)
                log.warning("corrupt RAW %s: %s", out.item.rel_path, out.error)
                return False
            if out.status == RAW_HEALTH_UNSUPPORTED:
                diag["unsupported_raw"] += 1
                self.store.save_photo_tracks(pid, raw_health=RAW_HEALTH_UNSUPPORTED,
                                             diagnostic_source_kind=DIAG_SKIPPED_UNSUPPORTED)
                return False
            if out.status != "ok":
                raise RuntimeError(out.error or "diagnostics failed")
            assert out.crop_key is not None and out.crop_box is not None
            self.store.save_focus_crop(pid, out.crop_key, out.crop_box)
            self.store.save_faces(pid, out.faces)
            self.store.save_quality_metrics(pid, out.metrics)
            self.store.save_photo_tracks(pid, raw_health=RAW_HEALTH_OK,
                                         diagnostic_source_kind=out.diagnostic_source)
            if out.half_artifacts is not None:
                if self.store.save_preview_artifacts(pid, out.half_artifacts):
                    summary["previews_built"] += 1
                    summary["previews_half_rendered"] += 1
                else:
                    summary["previews_refused"] += 1
            diag["ok"] += 1
            return True
        except Exception as e:
            diag["failed"] += 1
            diag["errors"].append({"photo_id": pid, "rel_path": out.item.rel_path,
                                   "error": f"{type(e).__name__}: {e}"})
            log.warning("diagnostics of %s not recorded: %s", out.item.rel_path, e)
            return False

    def _crop_iqa_pass(self, job_photos: list[_JobPhoto], photos: dict[int, dict | None],
                       diagnosed: list[int], summary: dict, progress: _Progress, *,
                       already_scored: set[int] | None = None) -> None:
        """TOPIQ-NR / ARNIQA / LIQE-mix on the 768 px crops: those cut by this job, and older
        ones that never got scores (rawselect-ml was down). Photos in `already_scored` were
        handled during the diagnostic pass and only count towards the progress."""
        iqa = summary["crop_iqa"]
        if self.ml_client is None:
            iqa["skipped"] = "no ml_client"
            return
        skip = already_scored or set()
        ids = [pid for pid in dict.fromkeys(diagnosed) if pid not in skip]
        for jp in job_photos:
            p = photos.get(jp.photo_id)
            if (jp.photo_id not in ids and jp.photo_id not in skip
                    and p is not None and p.get("focus_crop_key")
                    and p.get("raw_health") == RAW_HEALTH_OK
                    and (self.store.get_quality_metrics(jp.photo_id) or {}).get(
                        "topiq_crop") is None):
                ids.append(jp.photo_id)
        todo = []
        for pid in ids:
            photo = self.store.get_photo(pid)
            if photo is not None and photo.get("focus_crop_key"):
                todo.append((pid, photo["focus_crop_key"]))
        total = len(todo)
        done_base = len(skip)
        total_all = done_base + total
        progress("crop_iqa", done_base, total_all, force=True)
        for start in range(0, total, IQA_BATCH):
            batch = todo[start:start + IQA_BATCH]
            try:
                res = self.ml_client.infer_crop_blur_iqa([k for _, k in batch])
                for (pid, _), it in zip(batch, _ml_items(res, len(batch)), strict=True):
                    self.store.save_quality_metrics(pid, {
                        k: it.get(k) for k in ("topiq_crop", "arniqa_crop", "liqe_score",
                                               "liqe_blur_prob")})
                iqa["scored"] += len(batch)
            except Exception as e:
                log.warning("crop IQA batch at %d failed: %s", start, e)
                iqa["errors"].append(f"{type(e).__name__}: {e}")
            progress("crop_iqa", min(done_base + start + len(batch), total_all), total_all)
        progress("crop_iqa", total_all, total_all, force=True)

    def _cull_pass(self, shoots: list[str], summary: dict, progress: _Progress) -> None:
        progress("cull", 0, len(shoots), force=True)
        for i, shoot in enumerate(shoots):
            summary["cull"][shoot] = cull_tier_counts(recull_shoot(self.store, shoot))
            progress("cull", i + 1, len(shoots))
        progress("cull", len(shoots), len(shoots), force=True)

    # -- stages ------------------------------------------------------------------

    def _run_stages(self, job_id: str, photo_ids: list[int], summary: dict,
                    progress: _Progress, retry_failed: bool) -> None:
        stages = self.stage_registry.ordered_stages()
        if not stages or not photo_ids:
            return
        ctx = StageContext(settings=self.settings,
                           extras={"store": self.store, "job_id": job_id})
        n = len(photo_ids)
        for stage in stages:
            progress(stage.name, 0, n, force=True)
            results = self.stage_registry.run_stage(stage.name, photo_ids, ctx,
                                                     retry_failed=retry_failed)
            ok = sum(1 for r in results if r.status == "ok")
            summary["stages"][stage.name] = {"ran": len(results), "ok": ok,
                                             "failed": sum(1 for r in results
                                                           if r.status == "failed")}
            progress(stage.name, n, n, force=True,
                     message=f"{stage.name}: {ok}/{len(results)} ok")


# ---------------------------------------------------------------------------
# cull from stored metrics
# ---------------------------------------------------------------------------

def _opt_float(v: Any) -> float | None:
    return None if v is None else float(v)


def recull_shoot(store: M0Store, shoot: str) -> list[CullFrameDecision]:
    """Rerun cull_shoot on a shoot from what the store holds -- vectors, metrics, faces, the
    shoot's options (ignore_eyes) and the user's scene categories -- and save the decisions.
    No RAW is read, so a UI switch takes effect at once. Returns the decisions."""
    frames = store.list_cull_frames(shoot)
    if not frames:
        return []
    emb = store.get_embeddings_for_shoot(shoot, DINOV2_S)
    quality = store.get_quality_metrics_for_shoot(shoot)
    faces = store.get_faces_for_shoot(shoot)
    previous = store.get_cull_results_for_shoot(shoot)
    ignore_eyes = ignore_eyes_opt(store.get_shoot_opts(shoot))
    inputs = []
    for f in frames:
        pid = f["id"]
        q = quality.get(pid) or {}
        prev = previous.get(pid) or {}
        manual = bool(prev.get("category_manual"))
        inputs.append(CullFrameInput(
            photo_id=pid, capture_epoch=_opt_float(f["capture_epoch"]), embedding=emb.get(pid),
            frame_cat=prev.get("scene_category") if manual else q.get("frame_cat"),
            category_manual=manual, raw_health=f["raw_health"] or RAW_HEALTH_OK,
            diagnostic_source_kind=f["diagnostic_source_kind"], tone_family=f["tone_family"],
            faces=faces.get(pid, []), topiq_crop=_opt_float(q.get("topiq_crop")),
            arniqa_crop=_opt_float(q.get("arniqa_crop")),
            liqe_score=_opt_float(q.get("liqe_score")),
            subject_mask_sharpness=_opt_float(q.get("subject_mask_sharpness")),
            directional_anisotropy=_opt_float(q.get("directional_anisotropy")),
            safe_shutter_ratio=_opt_float(q.get("safe_shutter_ratio")),
            mean_prev=_opt_float(q.get("mean_prev")),
            exposure_bias=_opt_float(f.get("exposure_bias")),
            shutter_s=_opt_float(f.get("shutter_s")),
            f_number=_opt_float(f.get("f_number")),
            iso=int(f["iso"]) if f.get("iso") is not None else None))
    decisions = cull_shoot(inputs, ignore_eyes=ignore_eyes)
    store.save_cull_decisions(decisions)
    return decisions


def cull_tier_counts(decisions: Sequence[CullFrameDecision]) -> dict[str, int]:
    """{'photos', 'deletable', <tier>: n} of one cull."""
    counts = Counter(str(d.tier.value if hasattr(d.tier, "value") else d.tier)
                     for d in decisions)
    return {"photos": len(decisions), "deletable": sum(1 for d in decisions if d.deletable),
            **dict(sorted(counts.items()))}


# ---------------------------------------------------------------------------
# HDR export helpers (shared with the server)
# ---------------------------------------------------------------------------

_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def _safe_name(name: str) -> str:
    """One path component that is valid on POSIX and on an SMB share alike."""
    s = _UNSAFE_NAME.sub("_", str(name)).strip(" .")
    return s or "_"


def hdr_export_relpath(photo: dict) -> str:
    """'<shoot>/<stem>_hdr.jpg', relative to the export dir."""
    return f"{_safe_name(photo['shoot'])}/{_safe_name(photo['stem'])}_hdr.jpg"


def hdr_export_root(settings: Settings) -> Path:
    """settings.hdr_export_dir, resolved. ValueError when it is not configured or lies inside
    media_root: an export never writes into the library."""
    if settings.hdr_export_dir is None:
        raise ValueError("HDR export folder is not configured (RAWSELECT_HDR_EXPORT_DIR)")
    root = Path(settings.hdr_export_dir).resolve()
    if root.is_relative_to(Path(settings.media_root).resolve()):
        raise ValueError(f"RAWSELECT_HDR_EXPORT_DIR {root} is inside the media root")
    return root


def hdr_recipe_from_row(row: dict | None) -> HdrRecipe:
    """The recipe a stored hdr_recipes row describes; HdrRecipe() without one."""
    if row is None:
        return HdrRecipe()
    return HdrRecipe.from_dict({**(row.get("params") or {}), "preset": row.get("preset")})


def _abs_path(group: LogicalPhotoGroup, rel_path: str) -> Path:
    for f in (*group.raw_files, *group.dng_files, *group.companion_files):
        if f.rel_path == rel_path:
            return f.abs_path
    raise KeyError(rel_path)


def _summary_message(s: dict) -> str:
    return (f"{s['groups']} photos, {s['photos_created']} new, {s['previews_built']} previews, "
            f"{len(s['errors'])} errors")


def run_worker_loop(settings: Settings, store: M0Store | None = None,
                    broker: JobBroker | None = None, max_jobs: int | None = None, *,
                    stage_registry: StageRegistry | None = None,
                    ml_client: MlServiceClient | None = None,
                    poll_timeout_s: float = 5.0,
                    idle_timeout_s: float | None = None) -> int:
    """Take jobs off the broker and run them, one at a time, until max_jobs were handled,
    nothing arrived for idle_timeout_s, or Ctrl+C. After settings.worker_idle_release_s without
    a job (0 = never) the runner's pools and ExifTool processes are released and the heap
    trimmed; the next job recreates them. Without a store this is the production worker: it
    builds a PostgreSQL store, a Valkey broker (unless given) and a client for
    settings.ml_service_url, and closes them on the way out. Returns the number of jobs
    handled."""
    owns_store, owns_broker = store is None, broker is None
    owns_ml = ml_client is None and owns_store and bool(settings.ml_service_url)
    if store is None:
        from ..db import create_pool, migrate_database
        from .store import PostgresM0Store
        applied = migrate_database(settings.db_url)
        if applied:
            log.info("worker: applied %d migration(s): %s", len(applied), ", ".join(applied))
        store = PostgresM0Store(create_pool(settings.db_url), owns_pool=True)
    if broker is None:
        from ..queue import ValkeyJobBroker
        broker = ValkeyJobBroker(settings.valkey_url)
    if owns_ml:
        from ..ml_service.client import MlServiceClient
        ml_client = MlServiceClient(settings.ml_service_url)
    runner = IngestAndCacheJobRunner(settings, store, broker, stage_registry,
                                     ml_client=ml_client)
    hw = runner.hw_profile
    log.info("worker: hardware profile: %d effective CPUs, %s RAM -> %d decode workers, "
             "%d ExifTool processes, prefetch %d", hw.effective_cpus,
             "unknown" if hw.memory_gib is None else f"{hw.memory_gib:.1f} GiB",
             hw.raw_decode_workers, hw.exiftool_pool_size, hw.prefetch_queue)
    runner.log_face_model_status()
    handled = 0
    idle_since = time.monotonic()
    resources_warm = False
    log.info("worker: waiting for jobs (media_root=%s)", settings.media_root)
    try:
        while max_jobs is None or handled < max_jobs:
            try:
                job = runner.run_async(broker.dequeue(timeout=poll_timeout_s))
            except Exception as e:
                log.warning("worker: dequeue failed (%s); retrying in 2s", e)
                if idle_timeout_s is not None and time.monotonic() - idle_since >= idle_timeout_s:
                    break
                time.sleep(2.0)
                continue
            if job is None:
                idle_for = time.monotonic() - idle_since
                if (resources_warm and settings.worker_idle_release_s > 0
                        and idle_for >= settings.worker_idle_release_s):
                    if runner.release_idle_resources():
                        log.info("worker: idle for %.0fs, released worker pools and trimmed "
                                 "memory", idle_for)
                    resources_warm = False
                if idle_timeout_s is not None and idle_for >= idle_timeout_s:
                    break
                continue
            log.info("worker: job %s (%s) %s", job.job_id, job.job_type, job.params)
            summary = runner.run_job(job)
            resources_warm = True
            log.info("worker: job %s %s", job.job_id, summary.get("status"))
            handled += 1
            idle_since = time.monotonic()
    except KeyboardInterrupt:
        log.info("worker: interrupted")
    finally:
        if owns_broker:
            try:
                runner.run_async(broker.close(), timeout=10)
            except Exception as e:
                log.warning("worker: broker close failed: %s", e)
        runner.close()
        if owns_ml and ml_client is not None:
            ml_client.close()
        if owns_store:
            store.close()
    return handled
