"""The worker: takes a manual scan job (docs/architecture.md §5.2) and runs it shoot by shoot.

scan -> mark what vanished -> reconcile each (rel_dir, stem) -> EXIF -> previews -> stages,
with progress written to the job row and published on the broker for the server's SSE stream.

The store is synchronous and the broker asynchronous. The runner drives the broker from its own
event loop on a private thread, so run_scan_job can be called from plain code, a thread pool or
a test, and a Valkey client stays on the one loop it was created on.

CPU only: nothing here imports torch. GPU work goes through stages that call rawselect-ml.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Coroutine, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeVar

from ..common.config import Settings
from ..common.paths import normalize_rel_dir
from ..common.types import PreviewColorSpace, PreviewSourceKind
from ..db import LogicalPhotoReconcilePlan
from ..imaging import (
    BuiltPreviewArtifacts,
    build_three_tier_previews,
    decode_raw_half,
    render_preview_from_half,
)
from ..ingest import (
    ExifToolPool,
    ExtractedExif,
    LogicalPhotoGroup,
    extract_embedded_preview,
    extract_exif_fallback,
    scan_directory,
)
from ..pipeline import StageContext, StageRegistry
from ..queue import Job, JobBroker, JobEvent
from ..queue import JobStatus as EventStatus
from .store import M0Store

log = logging.getLogger(__name__)

T = TypeVar("T")

SCAN_JOB_TYPES = frozenset({"scan", "scan_and_process", "scan_process"})
# A Lightroom DNG preview is 1024x683; below this long side the half decode renders a better one.
HALF_RENDER_BELOW_PX = 1280
INGEST_CHUNK = 64               # groups reconciled, then EXIF'd in one ExifTool batch
PROGRESS_INTERVAL_S = 0.5       # at most this often to the job row and the event stream

PHOTO_STATUS_INGESTED = "ingested"
PHOTO_STATUS_INGEST_FAILED = "ingest_failed"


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

    def __call__(self, stage: str, done: int, total: int, *, force: bool = False,
                 message: str = "") -> None:
        now = time.monotonic()
        if not force and now - self._last < PROGRESS_INTERVAL_S:
            return
        self._last = now
        self._runner.store.update_job_progress(self._job_id, stage_current=stage,
                                               done_count=done, total_count=total)
        self._runner.publish(JobEvent(self._job_id, EventStatus.RUNNING, stage, done, total,
                                      message))


def _new_summary(job_id: str, target: str) -> dict[str, Any]:
    return {"job_id": job_id, "status": "running", "target_dir": target or None,
            "groups": 0, "photos_created": 0, "photos_changed": 0, "missing_marked": 0,
            "exif_saved": 0, "previews_built": 0, "previews_refused": 0,
            "previews_half_rendered": 0, "errors": [], "stages": {}, "duration_s": 0.0}


class IngestAndCacheJobRunner:
    """Runs scan jobs against a store and a broker. Use as a context manager, or call close():
    it owns an ExifTool pool and an event-loop thread.

    `exif_pool` replaces the ExifToolPool built from settings (tests pass a fake)."""

    def __init__(self, settings: Settings, store: M0Store, broker: JobBroker,
                 stage_registry: StageRegistry | None = None, *,
                 exif_pool: _ExifSource | None = None) -> None:
        self.settings = settings
        self.store = store
        self.broker = broker
        self.stage_registry = (stage_registry if stage_registry is not None
                               else StageRegistry(store.stage_state_store()))
        self._exif_pool = exif_pool
        self._owns_exif_pool = exif_pool is None
        self._loop = _LoopThread()

    # -- plumbing ----------------------------------------------------------------

    def __enter__(self) -> IngestAndCacheJobRunner:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_exif_pool and self._exif_pool is not None:
            self._exif_pool.close()
            self._exif_pool = None
        self._loop.close()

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
            self._exif_pool = ExifToolPool(size=max(1, self.settings.exiftool_pool_size))
        return self._exif_pool

    # -- jobs --------------------------------------------------------------------

    def run_job(self, job: Job) -> dict:
        """Dispatch one job taken off the broker. A job the server did not record (e.g. pushed
        by hand) gets a row under the broker's job id first."""
        params = job.params or {}
        target = params.get("target_dir", params.get("target_rel_dir"))
        existing = self.store.get_job(job.job_id)
        if existing is None:
            self.store.create_job(job.job_type, target, job_id=job.job_id)
        elif existing["status"] == "cancelled":
            log.info("job %s was cancelled before it started", job.job_id)
            return {"job_id": job.job_id, "status": "cancelled"}
        if job.job_type not in SCAN_JOB_TYPES:
            err = f"unknown job type {job.job_type!r}"
            self.store.update_job_progress(job.job_id, status="failed", error=err)
            self.publish(JobEvent(job.job_id, EventStatus.FAILED, message=err))
            return {"job_id": job.job_id, "status": "failed", "error": err}
        return self.run_scan_job(job.job_id, target,
                                 retry_failed=bool(params.get("retry_failed", False)))

    def run_scan_job(self, job_id: Any, target_rel_dir: str | None = None,
                     retry_failed: bool = False) -> dict:
        """Scan media_root (or one directory under it), bring the store up to date and run the
        registered stages. Per-photo failures are counted and the job still completes; anything
        else marks the job failed. Returns a summary dict."""
        job_id = str(job_id)
        t0 = time.perf_counter()
        summary = _new_summary(job_id, target_rel_dir or "")
        progress = _Progress(self, job_id)
        try:
            target = normalize_rel_dir(target_rel_dir or "")
            summary["target_dir"] = target or None
            self.store.update_job_progress(job_id, status="running", stage_current="scan",
                                           done_count=0, total_count=0)
            progress("scan", 0, 0, force=True, message=f"scanning {target or '/'}")

            groups = scan_directory(Path(self.settings.media_root), target or None,
                                    self.settings.trash_dirname)
            seen = {f.rel_path for g in groups
                    for f in (*g.raw_files, *g.dng_files, *g.companion_files)}
            summary["groups"] = len(groups)
            summary["missing_marked"] = self.store.mark_missing_under(target, seen)

            photo_ids = self._ingest(groups, summary, progress)
            self._run_stages(job_id, photo_ids, summary, progress, retry_failed)

            summary["status"] = "done"
            summary["duration_s"] = round(time.perf_counter() - t0, 3)
            n = len(groups)
            self.store.update_job_progress(job_id, status="done", done_count=n, total_count=n)
            self.publish(JobEvent(job_id, EventStatus.SUCCEEDED, "done", n, n,
                                  _summary_message(summary)))
        except Exception as e:
            log.exception("job %s failed", job_id)
            err = f"{type(e).__name__}: {e}"
            summary.update(status="failed", error=err,
                           duration_s=round(time.perf_counter() - t0, 3))
            try:
                self.store.update_job_progress(job_id, status="failed", error=err)
            except Exception:
                log.exception("job %s: could not record the failure", job_id)
            self.publish(JobEvent(job_id, EventStatus.FAILED, message=err))
        return summary

    # -- ingest ------------------------------------------------------------------

    def _ingest(self, groups: list[LogicalPhotoGroup], summary: dict,
                progress: _Progress) -> list[int]:
        total = len(groups)
        progress("ingest", 0, total, force=True)
        photo_ids: list[int] = []
        for start in range(0, total, INGEST_CHUNK):
            chunk = groups[start:start + INGEST_CHUNK]
            work: list[tuple[int, LogicalPhotoReconcilePlan, Path]] = []
            for group in chunk:
                pid, plan = self.store.reconcile_scanned_group(group)
                if pid is None:
                    continue
                photo_ids.append(pid)
                summary["photos_created"] += plan.creates_photo
                summary["photos_changed"] += plan.has_file_changes and not plan.creates_photo
                pixel = plan.preferred_pixel_file
                if pixel is None:
                    continue
                pixel_changed = any(f.rel_path == pixel.rel_path
                                    for f in (*plan.new_files, *plan.changed_files))
                if plan.creates_photo or plan.should_regenerate_preview or pixel_changed:
                    work.append((pid, plan, _abs_path(group, pixel.rel_path)))
            exifs = self._extract_exif([path for _, _, path in work])
            for (pid, plan, path), exif in zip(work, exifs, strict=True):
                self._ingest_photo(pid, plan, path, exif, summary)
            progress("ingest", min(start + len(chunk), total), total)
        progress("ingest", total, total, force=True)
        return photo_ids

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

    def _ingest_photo(self, pid: int, plan: LogicalPhotoReconcilePlan, path: Path,
                      exif: ExtractedExif | Exception, summary: dict) -> None:
        try:
            if isinstance(exif, Exception):
                raise exif
            self.store.save_exif(pid, exif)
            summary["exif_saved"] += 1
            if plan.should_regenerate_preview:
                artifacts = self.build_preview(path, exif)
                if self.store.save_preview_artifacts(pid, artifacts):
                    summary["previews_built"] += 1
                    summary["previews_half_rendered"] += (
                        artifacts.source_kind is PreviewSourceKind.HALF_RENDERED)
                else:
                    summary["previews_refused"] += 1
            if plan.creates_photo or plan.should_regenerate_preview:
                self.store.set_photo_status(pid, PHOTO_STATUS_INGESTED)
        except Exception as e:
            log.warning("ingest failed for %s: %s", path, e)
            summary["errors"].append({"photo_id": pid, "rel_path": plan.preferred_pixel_file
                                      and plan.preferred_pixel_file.rel_path,
                                      "error": f"{type(e).__name__}: {e}"})
            self.store.set_photo_status(pid, PHOTO_STATUS_INGEST_FAILED)

    def build_preview(self, path: Path, exif: ExtractedExif) -> BuiltPreviewArtifacts:
        """The three cache tiers for one RAW/DNG. The embedded preview is used as is, except
        when there is none or it is a small Lightroom DNG preview: then the LibRaw half decode
        renders a clean upright 1616 px one (orient_flip 0). A half decode that fails falls
        back to the embedded preview when there is one."""
        preview = extract_embedded_preview(path)
        jpeg: bytes | None = None
        flip, cs = exif.orient_flip, exif.colorspace
        kind: PreviewSourceKind | None = None
        if preview is not None:
            jpeg, kind = preview.jpeg_bytes, preview.source_kind
        if preview is None or (preview.source_kind is PreviewSourceKind.DNG_EMBEDDED
                               and max(preview.width, preview.height) < HALF_RENDER_BELOW_PX):
            try:
                half = decode_raw_half(path)
                jpeg, _, _ = render_preview_from_half(half.rgb)
                flip, cs, kind = 0, PreviewColorSpace.SRGB, PreviewSourceKind.HALF_RENDERED
            except Exception as e:
                if preview is None:
                    raise PreviewUnavailableError(
                        f"no embedded preview and no half decode for {path.name}: {e}") from e
                log.info("half decode of %s failed (%s); keeping the %dx%d embedded preview",
                         path.name, e, preview.width, preview.height)
        assert jpeg is not None and kind is not None
        return build_three_tier_previews(jpeg, flip, cs, kind, Path(self.settings.thumbs_dir),
                                         Path(self.settings.previews_dir))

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
                    poll_timeout_s: float = 5.0,
                    idle_timeout_s: float | None = None) -> int:
    """Take jobs off the broker and run them, one at a time, until max_jobs were handled,
    nothing arrived for idle_timeout_s, or Ctrl+C. Builds a PostgreSQL store and a Valkey
    broker from settings when none is given (and closes them on the way out). Returns the
    number of jobs handled."""
    owns_store, owns_broker = store is None, broker is None
    if store is None:
        from ..db import create_pool
        from .store import PostgresM0Store
        store = PostgresM0Store(create_pool(settings.db_url), owns_pool=True)
    if broker is None:
        from ..queue import ValkeyJobBroker
        broker = ValkeyJobBroker(settings.valkey_url)
    runner = IngestAndCacheJobRunner(settings, store, broker, stage_registry)
    handled = 0
    idle_since = time.monotonic()
    log.info("worker: waiting for jobs (media_root=%s)", settings.media_root)
    try:
        while max_jobs is None or handled < max_jobs:
            job = runner.run_async(broker.dequeue(timeout=poll_timeout_s))
            if job is None:
                if idle_timeout_s is not None and time.monotonic() - idle_since >= idle_timeout_s:
                    break
                continue
            log.info("worker: job %s (%s) %s", job.job_id, job.job_type, job.params)
            summary = runner.run_job(job)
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
        if owns_store:
            store.close()
    return handled
