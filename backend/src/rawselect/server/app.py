"""rawselect-server: the FastAPI app (docs/architecture.md §4, §5.2, §6).

REST over the M0 store, the manual "scan and process" trigger (enqueued on the broker for
rawselect-worker, in `cull` or `ingest_only` mode), SSE relay of the worker's progress events,
the three cache tiers streamed with content-addressed ETags, the built web SPA (web/dist) with
the M0 control page as its fallback, soft delete into
<media_root>/_trash, and the queue the RawSelectBridge.lrplugin pulls Lightroom rejects from.
M2 adds the per-shoot cull switches (ignore_eyes, a scene's category), which re-cull the shoot
from stored metrics at once, and SigLIP 2 text search through rawselect-ml. M4-B adds single-RAW
Ultra HDR editing (docs/hdr-export-plan.md §3): per-photo recipes, a fast gain-map preview
rendered from a small LRU of half-size linear decodes, a full-resolution download (one render at
a time) and the batch `hdr_export` job. The library is only read; batch exports go to
RAWSELECT_HDR_EXPORT_DIR.

The store is synchronous (psycopg), so endpoints that touch it are plain `def` and run in the
thread pool; only the broker calls are awaited. No torch here: the server never does GPU work,
it only asks rawselect-ml for a query's text vector.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Hashable
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Literal
from urllib.parse import quote

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..common.config import Settings, get_settings
from ..common.paths import normalize_rel_dir, resolve_media_file
from ..imaging import (
    HDR_PRESETS,
    DecodedLinearRaw,
    HdrRecipe,
    RawCorruptError,
    RawDecodeError,
    RawUnsupportedError,
)
from ..imaging import hdr as hdr_engine
from ..ingest import DiscoveredShootDir, discover_shoot_dirs
from ..queue import Job, JobBroker, JobEvent, JobStatus
from ..worker.runner import (
    HDR_EXPORT_JOB_TYPE,
    HDR_EXPORT_QUALITY,
    SCAN_JOB_TYPES,
    SIGLIP2_B16,
    cull_tier_counts,
    hdr_export_relpath,
    hdr_export_root,
    hdr_recipe_from_row,
    recull_shoot,
)
from ..worker.store import M0Store, ignore_eyes_opt, normalize_job_status
from .trash import move_files_to_trash, restore_files_from_trash

if TYPE_CHECKING:
    from ..ml_service.client import MlServiceClient

log = logging.getLogger(__name__)

SERVICE_NAME = "rawselect-server"
IMMUTABLE_CACHE = "public, max-age=31536000, immutable"
SSE_KEEPALIVE_S = 15.0
_TERMINAL_EVENTS = frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED})
_MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                ".png": "image/png"}
# Explicit, so the Windows registry cannot turn .js into text/plain through mimetypes.
_WEB_MEDIA_TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
                    ".svg": "image/svg+xml", ".ico": "image/x-icon", ".json": "application/json",
                    ".woff2": "font/woff2", ".woff": "font/woff", ".map": "application/json",
                    **_MEDIA_TYPES}

# HDR (M4-B). A 1600 px linear decode is ~20 MB of float32, so three stay well under 100 MB.
HDR_LINEAR_CACHE_ENTRIES = 3
HDR_PREVIEW_SLOTS = 2               # concurrent slider renders (each ~5x its decode in temps)
HDR_FULL_RENDER_WAIT_S = 300.0      # a queued full-res download gives up after this
_RECIPE_FIELDS = tuple(f.name for f in dataclasses.fields(HdrRecipe))


# ---------------------------------------------------------------------------
# request bodies
# ---------------------------------------------------------------------------

class ScanRequest(BaseModel):
    target_dir: str | None = Field(default=None,
                                   description="dir under the media root; empty = whole library")
    retry_failed: bool = False
    mode: Literal["cull", "ingest_only"] = Field(
        default="cull", description="cull: half decode + focus / blur verdicts (a new shoot); "
                                    "ingest_only: previews + embeddings (a culled library)")
    split_by_shoot: bool = False
    order: Literal["asc", "desc"] = "asc"
    skip_done: bool = True


class ShootOptionsRequest(BaseModel):
    ignore_eyes: bool


class SceneCategoryRequest(BaseModel):
    category: Literal["portrait", "documentary", "landscape"]


class MarkRequest(BaseModel):
    user_pick: int | None = Field(default=None, ge=-1, le=1, description="1 keep, -1 reject")
    user_stars: int | None = Field(default=None, ge=0, le=5)
    accepted_suggestion: bool | None = None


class TrashRequest(BaseModel):
    photo_id: int | None = None
    rel_paths: list[str] = Field(min_length=1, description="paths relative to the media root")


class LrEnqueueRequest(BaseModel):
    photo_ids: list[int] = Field(min_length=1)


class LrAckRequest(BaseModel):
    ids: list[int] = Field(default_factory=list)


class HdrRecipeBody(BaseModel):
    """Any subset of HdrRecipe's fields, laid over the photo's current recipe (saved, else the
    default). Out-of-range values are clamped, not rejected; null resets a value."""
    exposure_ev: float | None = None
    hdr_headroom_ev: float | None = None
    highlights: float | None = None
    shadows: float | None = None
    contrast: float | None = None
    saturation: float | None = None
    wb_temp: float | None = None
    wb_tint: float | None = None
    preset: str | None = Field(default=None, max_length=64)


class HdrPreviewRequest(HdrRecipeBody):
    max_long_side: int = Field(default=1600, ge=256, le=2048)
    quality: int = Field(default=88, ge=50, le=98)


class HdrExportRequest(BaseModel):
    photo_ids: list[Annotated[int, Field(gt=0)]] = Field(min_length=1)
    quality: int = Field(default=HDR_EXPORT_QUALITY, ge=60, le=100)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _store(request: Request) -> M0Store:
    store = request.app.state.store
    if store is None:
        raise HTTPException(503, "store is not ready")
    return store


def _broker(request: Request) -> JobBroker:
    broker = request.app.state.broker
    if broker is None:
        raise HTTPException(503, "job broker is not ready")
    return broker


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _ml(request: Request) -> MlServiceClient:
    ml = request.app.state.ml_client
    if ml is None:
        raise HTTPException(503, "rawselect-ml is not configured")
    return ml


StoreDep = Annotated[M0Store, Depends(_store)]
BrokerDep = Annotated[JobBroker, Depends(_broker)]
SettingsDep = Annotated[Settings, Depends(_settings)]
# Any: the client class is only imported for type checking, so the server stays torch-free
MlDep = Annotated[Any, Depends(_ml)]


def _require_shoot(store: M0Store, shoot: str) -> None:
    if not store.list_cull_frames(shoot):
        raise HTTPException(404, f"no photos in shoot {shoot!r}")


def _recull(store: M0Store, shoot: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    decisions = recull_shoot(store, shoot)
    return {"counts": cull_tier_counts(decisions),
            "recull_ms": round((time.perf_counter() - t0) * 1000, 2)}


def _get_photo_or_404(store: M0Store, photo_id: int) -> dict:
    photo = store.get_photo(photo_id)
    if photo is None:
        raise HTTPException(404, f"no photo {photo_id}")
    return photo


def _rel_paths(paths: list[str]) -> list[str]:
    """Forward-slash paths relative to the media root; 400 on '..', drives or empty paths."""
    out = []
    for p in paths:
        try:
            rel = normalize_rel_dir(p)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if not rel:
            raise HTTPException(400, f"empty rel_path: {p!r}")
        out.append(rel)
    return out


def _fs_http_error(e: OSError | ValueError) -> HTTPException:
    if isinstance(e, FileNotFoundError):
        return HTTPException(404, str(e))
    if isinstance(e, FileExistsError):
        return HTTPException(409, str(e))
    if isinstance(e, ValueError):
        return HTTPException(400, str(e))
    return HTTPException(500, f"{type(e).__name__}: {e}")


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    tags = (t.strip() for t in if_none_match.split(","))
    return any(t == "*" or t.removeprefix("W/") == etag for t in tags)


def _cached_file_response(request: Request, root: Path, key: str | None) -> Response:
    """Stream root/key. Keys are content-addressed (<sha256><suffix>.<ext>), so the key's stem
    is a strong ETag and the bytes behind it never change: 304 needs no disk access."""
    if not key:
        raise HTTPException(404, "not cached yet")
    try:
        rel = normalize_rel_dir(key)
    except ValueError as e:
        raise HTTPException(404, "bad cache key") from e
    if not rel:
        raise HTTPException(404, "bad cache key")
    etag = f'"{PurePosixPath(rel).stem}"'
    headers = {"ETag": etag, "Cache-Control": IMMUTABLE_CACHE}
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    path = Path(root).joinpath(*rel.split("/"))
    if not path.is_file():
        raise HTTPException(404, "cache file missing")
    media_type = _MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type, headers=headers)


def _web_file_response(root: Path, rel: str, cache_control: str) -> FileResponse:
    """root/rel, or 404 when it is not a regular file inside root: '..', absolute paths and
    symlinks that resolve outside root are all rejected."""
    try:
        root = root.resolve()
        target = (root / rel).resolve()
    except (OSError, ValueError) as e:
        raise HTTPException(404, "not found") from e
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(target, media_type=_WEB_MEDIA_TYPES.get(target.suffix.lower()),
                        headers={"Cache-Control": cache_control})


async def _enqueue_recorded_job(store: M0Store, broker: JobBroker, job: Job) -> None:
    """Hand a job whose row exists to the worker. A failed enqueue marks the row failed and
    answers 503; the 'queued' event is best effort."""
    try:
        await broker.enqueue(job)
    except Exception as e:
        log.exception("job %s: enqueue failed", job.job_id)
        await run_in_threadpool(store.update_job_progress, job.job_id, status="failed",
                                error=f"enqueue failed: {type(e).__name__}: {e}")
        raise HTTPException(503, f"job queue unavailable: {e}") from e
    try:
        await broker.publish(JobEvent(job.job_id, JobStatus.QUEUED, message="queued"))
    except Exception as e:      # progress is best effort; the job itself is queued
        log.warning("job %s: queued event not published: %s", job.job_id, e)


async def _publish_cancelled(broker: JobBroker, job_id: str) -> None:
    try:
        await broker.publish(JobEvent(job_id, JobStatus.CANCELLED, message="cancelled by user"))
    except Exception as e:
        log.warning("job %s: cancelled event not published: %s", job_id, e)


def _normalize_scan_target(raw: str | None, trash_dirname: str) -> str | None:
    """Normalize target_dir; 400 on bad path or any segment matching trash_dirname."""
    try:
        target = normalize_rel_dir(raw or "") or None
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if target is not None and trash_dirname in target.split("/"):
        raise HTTPException(400, f"{trash_dirname}/ is never scanned")
    return target


def _folder_status(file_count: int, indexed_count: int, culled_count: int) -> str:
    if file_count > 0 and culled_count >= file_count:
        return "culled"
    if file_count > 0 and indexed_count >= file_count:
        return "indexed"
    if indexed_count > 0:
        return "partial"
    return "new"


def _active_scan_jobs_by_dir(store: M0Store) -> dict[str, str]:
    """rel_dir -> 'running' | 'queued' for active scan jobs ('running' takes precedence)."""
    active: dict[str, str] = {}
    for status in ("queued", "running"):
        for j in store.list_jobs(10_000, status=status):
            if j["job_type"] not in SCAN_JOB_TYPES:
                continue
            try:
                rel = normalize_rel_dir(j["target_dir"] or "")
            except ValueError:
                continue
            active[rel] = status
    return active


def _has_child_dir(rel_dir: str, all_rel_dirs: set[str]) -> bool:
    if not rel_dir:
        return any(other != "" for other in all_rel_dirs)
    prefix = rel_dir + "/"
    return any(other.startswith(prefix) for other in all_rel_dirs)


# -- HDR (M4-B) ----------------------------------------------------------------------------

class _LinearRawCache:
    """A thread-safe LRU of half-size linear decodes, so slider moves on one photo re-render
    without a LibRaw decode. Concurrent misses on one key decode once; the others wait for
    that result. Entries are never modified (render_hdr_jpeg copies)."""

    def __init__(self, max_entries: int = HDR_LINEAR_CACHE_ENTRIES) -> None:
        self.max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[Hashable, DecodedLinearRaw] = OrderedDict()
        self._loading: dict[Hashable, threading.Lock] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _hit(self, key: Hashable) -> DecodedLinearRaw | None:
        value = self._entries.get(key)
        if value is not None:
            self._entries.move_to_end(key)
        return value

    def get_or_load(self, key: Hashable,
                    load: Callable[[], DecodedLinearRaw]) -> DecodedLinearRaw:
        with self._lock:
            if (value := self._hit(key)) is not None:
                return value
            key_lock = self._loading.setdefault(key, threading.Lock())
        with key_lock:
            with self._lock:
                if (value := self._hit(key)) is not None:
                    return value
            try:
                value = load()
                with self._lock:
                    self._entries[key] = value
                    self._entries.move_to_end(key)
                    while len(self._entries) > self.max_entries:
                        self._entries.popitem(last=False)
            finally:
                with self._lock:
                    self._loading.pop(key, None)
        return value

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def _resolve_pixel_path(store: M0Store, settings: Settings,
                        photo: dict) -> tuple[Path, str, float | None]:
    """(abs_path, pixel_rel_path, mean_prev) of the photo's RAW (DNG when there is no RAW);
    404 when it has none in the library or the path would leave the media root. mean_prev,
    the camera preview's mean, anchors the decode's 0 EV."""
    rel = photo.get("pixel_rel_path")
    if not rel:
        raise HTTPException(404, f"photo {photo['id']} has no RAW / DNG in the library")
    try:
        path = resolve_media_file(Path(settings.media_root), rel)
    except (OSError, ValueError) as e:
        raise HTTPException(404, f"pixel file not available: {e}") from e
    mean_prev = (store.get_quality_metrics(photo["id"]) or {}).get("mean_prev")
    try:
        mean = float(mean_prev) if mean_prev is not None else None
    except (TypeError, ValueError):
        mean = None
    return path, rel, mean if mean is not None and math.isfinite(mean) else None


def _hdr_recipe_response(photo_id: int, row: dict | None, settings: Settings) -> dict:
    row_ = row or {}
    return {"photo_id": photo_id, "saved": row is not None,
            "recipe": hdr_recipe_from_row(row).to_dict(),
            "presets": {name: r.to_dict() for name, r in HDR_PRESETS.items()},
            "updated_at": row_.get("updated_at"),
            "last_exported_at": row_.get("last_exported_at"),
            "last_export_relpath": row_.get("last_export_relpath"),
            "export_dir_configured": settings.hdr_export_dir is not None}


def _merged_recipe(row: dict | None, body: HdrRecipeBody) -> HdrRecipe:
    """body's fields over the stored (or default) recipe, clamped."""
    return HdrRecipe.from_dict({**hdr_recipe_from_row(row).to_dict(),
                                **body.model_dump(exclude_unset=True,
                                                  include=set(_RECIPE_FIELDS))})


def _render_http_error(e: Exception) -> HTTPException:
    if isinstance(e, FileNotFoundError):
        return HTTPException(404, f"pixel file not available: {e}")
    if isinstance(e, RawUnsupportedError | RawCorruptError):
        return HTTPException(422, f"cannot decode this RAW: {e}")
    return HTTPException(500, f"HDR render failed: {type(e).__name__}: {e}")


def _attachment(filename: str) -> str:
    """Content-Disposition for a download; RFC 5987 filename* when the name is not ASCII."""
    plain = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else "_" for c in filename)
    if plain == filename:
        return f'attachment; filename="{filename}"'
    return f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(filename)}"


def _sse(event: JobEvent) -> str:
    """One SSE message. `job_status` is the event status in jobs.status terms ('succeeded'
    -> 'done'), so a client can compare it with GET /api/v1/jobs directly."""
    data = {**event.to_dict(), "job_status": normalize_job_status(event.status)}
    return f"event: progress\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _event_stream(broker: JobBroker, job_id: str | None, max_events: int | None,
                        keepalive_s: float) -> AsyncIterator[str]:
    """Relay broker events until max_events were sent, or -- with job_id -- that job ended.
    A client that goes away cancels the generator; the subscription is closed either way."""
    sub = await broker.subscribe()
    sent = 0
    try:
        yield ": connected\n\n"
        while max_events is None or sent < max_events:
            event = await sub.get(timeout=keepalive_s)
            if event is None:
                yield ": keepalive\n\n"
                continue
            if job_id is not None and event.job_id != job_id:
                continue
            yield _sse(event)
            sent += 1
            if job_id is not None and event.status in _TERMINAL_EVENTS:
                break
    finally:
        await sub.close()


# ---------------------------------------------------------------------------
# app
# ---------------------------------------------------------------------------

def create_server_app(settings: Settings | None = None, store: M0Store | None = None,
                      broker: JobBroker | None = None, *,
                      ml_client: MlServiceClient | None = None,
                      sse_keepalive_s: float = SSE_KEEPALIVE_S,
                      web_dist_dir: Path | None = None) -> FastAPI:
    """The rawselect-server app. Without `store` / `broker`, a PostgreSQL store and a Valkey
    broker are built from settings when the app starts and closed when it stops -- and then,
    without `ml_client`, a client for settings.ml_service_url too; passed-in ones are used as
    they are and left open. Search answers 503 while there is no ML client.

    `web_dist_dir` (default settings.web_dist_dir) is the built web SPA: GET / serves its
    index.html and /assets/* its hashed bundles. Without it, or before it is built, GET / is
    the M0 control page, which GET /control always is."""
    settings = settings or get_settings()
    dist_dir = web_dist_dir if web_dist_dir is not None else settings.web_dist_dir

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_store: M0Store | None = None
        owned_broker: JobBroker | None = None
        owned_ml: MlServiceClient | None = None
        if app.state.store is None:
            from ..db import create_pool, migrate_database
            from ..worker.store import PostgresM0Store
            applied = await run_in_threadpool(migrate_database, settings.db_url)
            if applied:
                log.info("server: applied %d migration(s): %s", len(applied), ", ".join(applied))
            owned_store = PostgresM0Store(create_pool(settings.db_url), owns_pool=True)
            app.state.store = owned_store
            if app.state.ml_client is None and settings.ml_service_url:
                from ..ml_service.client import MlServiceClient
                owned_ml = MlServiceClient(settings.ml_service_url)
                app.state.ml_client = owned_ml
        if app.state.broker is None:
            from ..queue import ValkeyJobBroker
            owned_broker = ValkeyJobBroker(settings.valkey_url)
            app.state.broker = owned_broker
        try:
            yield
        finally:
            if owned_ml is not None:
                app.state.ml_client = None
                owned_ml.close()
            if owned_broker is not None:
                app.state.broker = None
                try:
                    await owned_broker.close()
                except Exception as e:
                    log.warning("server: broker close failed: %s", e)
            if owned_store is not None:
                app.state.store = None
                await run_in_threadpool(owned_store.close)

    app = FastAPI(title="rawselect-server", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.broker = broker
    app.state.ml_client = ml_client
    app.state.hdr_linear_cache = _LinearRawCache(HDR_LINEAR_CACHE_ENTRIES)
    app.state.hdr_preview_slots = threading.BoundedSemaphore(HDR_PREVIEW_SLOTS)
    # one full-resolution render at a time: a 42 MP linear float decode is ~0.5 GB
    app.state.hdr_full_render = threading.BoundedSemaphore(1)

    # -- service ---------------------------------------------------------------------

    @app.get("/api/v1/health")
    def health() -> dict:
        return {"status": "ok", "service": SERVICE_NAME}

    # -- web UI ----------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index() -> Response:
        """The SPA when it is built (no-cache: it names the current hashed bundles), else the
        M0 control page."""
        if dist_dir is not None and (dist_dir / "index.html").is_file():
            return FileResponse(dist_dir / "index.html", media_type="text/html; charset=utf-8",
                                headers={"Cache-Control": "no-cache"})
        return HTMLResponse(INDEX_HTML)

    @app.get("/control", response_class=HTMLResponse)
    def control() -> HTMLResponse:
        """The zero-JS-build M0 control page, kept as the operator's fallback."""
        return HTMLResponse(INDEX_HTML)

    @app.get("/assets/{asset_path:path}", include_in_schema=False)
    def web_asset(asset_path: str) -> FileResponse:
        """Vite puts a content hash in every file name under dist/assets/, so they never
        change: cache them for good."""
        if dist_dir is None:
            raise HTTPException(404, "web assets not built")
        return _web_file_response(dist_dir / "assets", asset_path, IMMUTABLE_CACHE)

    def _favicon(name: str) -> FileResponse:
        if dist_dir is None:
            raise HTTPException(404, "web assets not built")
        return _web_file_response(dist_dir, name, "no-cache")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon_ico() -> FileResponse:
        return _favicon("favicon.ico")

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon_svg() -> FileResponse:
        return _favicon("favicon.svg")

    @app.get("/apple-touch-icon.png", include_in_schema=False)
    def apple_touch_icon() -> FileResponse:
        return _favicon("apple-touch-icon.png")

    # -- library discovery -----------------------------------------------------------

    @app.get("/api/v1/library/folders")
    def list_library_folders(
            store: StoreDep, settings: SettingsDep,
            target_dir: str | None = None,
            order: Literal["asc", "desc"] = "desc") -> dict:
        """Fast directory-only shoot discovery grouped by year, with per-folder progress and
        active scan job status."""
        target = _normalize_scan_target(target_dir, settings.trash_dirname)
        try:
            dirs = discover_shoot_dirs(Path(settings.media_root), target,
                                       settings.trash_dirname, order=order)
        except NotADirectoryError as e:
            raise HTTPException(404, str(e)) from e
        counts_by_dir = store.folder_progress_counts(target)
        active_by_dir = _active_scan_jobs_by_dir(store)

        by_year: dict[str, list[dict[str, Any]]] = {}
        for d in dirs:
            counts = counts_by_dir.get(d.rel_dir) or {}
            indexed = int(counts.get("indexed_count", 0))
            culled = int(counts.get("culled_count", 0))
            by_year.setdefault(d.year, []).append({
                "rel_dir": d.rel_dir,
                "year": d.year,
                "shoot": d.shoot,
                "file_count": d.file_count,
                "raw_count": d.raw_count,
                "dng_count": d.dng_count,
                "indexed_count": indexed,
                "culled_count": culled,
                "status": _folder_status(d.file_count, indexed, culled),
                "active_job_status": active_by_dir.get(d.rel_dir),
            })

        years = [
            {
                "year": year,
                "folder_count": len(folders),
                "file_count": sum(f["file_count"] for f in folders),
                "pending_count": sum(1 for f in folders if f["status"] != "culled"),
                "folders": folders,
            }
            for year, folders in by_year.items()
        ]
        return {
            "target_dir": target,
            "order": order,
            "total_folders": len(dirs),
            "total_files": sum(d.file_count for d in dirs),
            "pending_folders": sum(y["pending_count"] for y in years),
            "years": years,
        }

    # -- jobs ------------------------------------------------------------------------

    @app.post("/api/v1/jobs/scan", status_code=202)
    async def start_scan(body: ScanRequest, store: StoreDep, broker: BrokerDep,
                         settings: SettingsDep) -> dict:
        """The manual "scan and process" button (§5.2): record a job (or one ordered job per
        discovered shoot folder when split_by_shoot=True), hand it to the worker."""
        target = _normalize_scan_target(body.target_dir, settings.trash_dirname)
        if not body.split_by_shoot:
            job = await run_in_threadpool(lambda: store.create_job("scan", target, mode=body.mode))
            params = {"target_dir": target, "retry_failed": body.retry_failed, "mode": body.mode}
            await _enqueue_recorded_job(store, broker, Job("scan", params, job_id=job["id"]))
            return {"job_id": job["id"], "status": "queued", "target_dir": target,
                    "retry_failed": body.retry_failed, "mode": body.mode}

        try:
            dirs = await run_in_threadpool(
                lambda: discover_shoot_dirs(Path(settings.media_root), target,
                                            settings.trash_dirname, order=body.order))
        except NotADirectoryError as e:
            raise HTTPException(404, str(e)) from e

        all_rel_dirs = {d.rel_dir for d in dirs}
        to_queue: list[DiscoveredShootDir] = dirs
        skipped_count = 0
        if body.skip_done and not body.retry_failed:
            counts_by_dir = await run_in_threadpool(store.folder_progress_counts, target)
            active_by_dir = await run_in_threadpool(_active_scan_jobs_by_dir, store)
            to_queue = []
            for d in dirs:
                if d.rel_dir in active_by_dir:
                    skipped_count += 1
                    continue
                counts = counts_by_dir.get(d.rel_dir) or {}
                status = _folder_status(
                    d.file_count, int(counts.get("indexed_count", 0)),
                    int(counts.get("culled_count", 0)))
                if (body.mode == "cull" and status == "culled") or (
                        body.mode == "ingest_only" and status in ("indexed", "culled")):
                    skipped_count += 1
                    continue
                to_queue.append(d)

        job_ids: list[str] = []
        queued_dirs: list[str] = []
        for d in to_queue:
            recursive = not _has_child_dir(d.rel_dir, all_rel_dirs)
            dir_target = d.rel_dir or None
            job = await run_in_threadpool(
                lambda dt=dir_target: store.create_job("scan", dt, mode=body.mode))
            params = {"target_dir": dir_target, "retry_failed": body.retry_failed,
                      "mode": body.mode, "recursive": recursive}
            await _enqueue_recorded_job(store, broker, Job("scan", params, job_id=job["id"]))
            job_ids.append(job["id"])
            queued_dirs.append(d.rel_dir)

        return {
            "job_id": job_ids[0] if job_ids else None,
            "job_ids": job_ids,
            "status": "queued" if job_ids else "skipped",
            "target_dir": target,
            "retry_failed": body.retry_failed,
            "mode": body.mode,
            "split_by_shoot": True,
            "order": body.order,
            "queued_count": len(job_ids),
            "skipped_count": skipped_count,
            "dirs": queued_dirs,
        }

    @app.post("/api/v1/jobs/cancel-queued")
    async def cancel_queued_jobs(store: StoreDep, broker: BrokerDep) -> dict:
        """Cancel every queued job; running and finished jobs are untouched."""
        ids = await run_in_threadpool(store.cancel_queued_jobs)
        for jid in ids:
            await _publish_cancelled(broker, jid)
        return {"cancelled_count": len(ids), "job_ids": ids}

    @app.post("/api/v1/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str, store: StoreDep, broker: BrokerDep) -> dict:
        """Cancel one queued job (404 if missing, 409 if already running or finished)."""
        try:
            job = await run_in_threadpool(store.cancel_job, job_id)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        await _publish_cancelled(broker, job["id"])
        return job

    @app.post("/api/v1/jobs/hdr-export", status_code=202)
    async def start_hdr_export(body: HdrExportRequest, store: StoreDep, broker: BrokerDep,
                               settings: SettingsDep) -> dict:
        """Batch full-resolution Ultra HDR export into RAWSELECT_HDR_EXPORT_DIR, each photo
        under its saved recipe; progress comes over the job SSE stream (stage hdr_export)."""
        try:
            hdr_export_root(settings)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        photo_ids = list(dict.fromkeys(body.photo_ids))
        job = await run_in_threadpool(lambda: store.create_job(HDR_EXPORT_JOB_TYPE, None))
        params = {"photo_ids": photo_ids, "quality": body.quality}
        await _enqueue_recorded_job(store, broker,
                                    Job(HDR_EXPORT_JOB_TYPE, params, job_id=job["id"]))
        return {"job_id": job["id"], "status": "queued", "photo_count": len(photo_ids)}

    @app.get("/api/v1/jobs")
    def list_jobs(store: StoreDep,
                  limit: Annotated[int, Query(ge=1, le=500)] = 50) -> list[dict]:
        return store.list_jobs(limit)

    @app.get("/api/v1/jobs/events")
    async def job_events(broker: BrokerDep, job_id: str | None = None,
                         max_events: Annotated[int | None, Query(ge=1)] = None
                         ) -> StreamingResponse:
        """Server-sent progress events. With job_id: only that job, and the stream ends with
        its last event. max_events bounds the stream (tests, one-shot clients)."""
        return StreamingResponse(
            _event_stream(broker, job_id, max_events, sse_keepalive_s),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str, store: StoreDep) -> dict:
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(404, f"no job {job_id}")
        return job

    # -- shoots and photos -----------------------------------------------------------

    @app.get("/api/v1/shoots")
    def list_shoots(store: StoreDep) -> list[dict]:
        return store.list_shoots()

    @app.get("/api/v1/shoots/{shoot}/options")
    def get_shoot_options(shoot: str, store: StoreDep) -> dict:
        _require_shoot(store, shoot)
        opts = store.get_shoot_opts(shoot)
        return {"shoot": shoot, "ignore_eyes": ignore_eyes_opt(opts), "options": opts}

    @app.post("/api/v1/shoots/{shoot}/options")
    def set_shoot_options(shoot: str, body: ShootOptionsRequest, store: StoreDep) -> dict:
        """ignore_eyes switches the closed-eye rules off for the shoot (a second camera's
        frames: averted eyes are normal there); the shoot is re-culled from stored metrics."""
        _require_shoot(store, shoot)
        store.set_shoot_opt(shoot, "ignore_eyes", "true" if body.ignore_eyes else "false")
        opts = store.get_shoot_opts(shoot)
        return {"shoot": shoot, "ignore_eyes": ignore_eyes_opt(opts), "options": opts,
                **_recull(store, shoot)}

    @app.post("/api/v1/shoots/{shoot}/scenes/{scene_id}/category")
    def set_scene_category(shoot: str, scene_id: str, body: SceneCategoryRequest,
                           store: StoreDep) -> dict:
        """The user's category for one scene (portrait gets the full cull, documentary and
        landscape only focus marks); the shoot is re-culled from stored metrics."""
        n = store.set_scene_manual_category(shoot, scene_id, body.category)
        if n == 0:
            raise HTTPException(404, f"no scene {scene_id!r} in shoot {shoot!r}")
        return {"shoot": shoot, "scene_id": scene_id, "category": body.category,
                "photos": n, **_recull(store, shoot)}

    @app.get("/api/v1/search")
    def search(store: StoreDep, ml: MlDep, q: Annotated[str, Query(min_length=1)],
               shoot: str | None = None, category: str | None = None, tier: str | None = None,
               limit: Annotated[int, Query(ge=1, le=500)] = 50) -> dict:
        """Natural-language search (zh / en) over the SigLIP 2 image vectors."""
        try:
            (vec,) = ml.embed_text([q], model=SIGLIP2_B16)
        except Exception as e:
            raise HTTPException(502, f"rawselect-ml text embedding failed: {e}") from e
        items = store.search_by_embedding(SIGLIP2_B16, vec, shoot=shoot, category=category,
                                          tier=tier, limit=limit)
        return {"query": q, "model": SIGLIP2_B16, "items": items}

    @app.get("/api/v1/photos")
    def list_photos(store: StoreDep, shoot: str | None = None, tier: str | None = None,
                    deletable: bool | None = None, has_companion_non_raw: bool | None = None,
                    has_redundant_arw_dng: bool | None = None, include_trashed: bool = False,
                    include_missing: bool = False,
                    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
                    offset: Annotated[int, Query(ge=0)] = 0) -> dict:
        items = store.list_photos(shoot=shoot, tier=tier, deletable=deletable,
                                  has_companion_non_raw=has_companion_non_raw,
                                  has_redundant_arw_dng=has_redundant_arw_dng,
                                  include_trashed=include_trashed,
                                  include_missing=include_missing, limit=limit, offset=offset)
        return {"items": items, "limit": limit, "offset": offset,
                "next_offset": offset + len(items) if len(items) == limit else None}

    @app.get("/api/v1/photos/{photo_id}")
    def get_photo(photo_id: int, store: StoreDep) -> dict:
        return _get_photo_or_404(store, photo_id)

    @app.get("/api/v1/photos/{photo_id}/thumb")
    def photo_thumb(photo_id: int, request: Request, store: StoreDep,
                    settings: SettingsDep) -> Response:
        photo = _get_photo_or_404(store, photo_id)
        return _cached_file_response(request, settings.thumbs_dir, photo["thumb_key"])

    @app.get("/api/v1/photos/{photo_id}/preview")
    def photo_preview(photo_id: int, request: Request, store: StoreDep,
                      settings: SettingsDep) -> Response:
        """The upright preview in its original colour space. The worker wrote it with the
        Adobe RGB (1998) or sRGB ICC profile already in the JPEG (§6.1), so the bytes go out
        untouched and the browser maps them to the display."""
        photo = _get_photo_or_404(store, photo_id)
        return _cached_file_response(request, settings.previews_dir, photo["preview_orig_key"])

    @app.get("/api/v1/photos/{photo_id}/focus-crop")
    def photo_focus_crop(photo_id: int, request: Request, store: StoreDep,
                         settings: SettingsDep) -> Response:
        photo = _get_photo_or_404(store, photo_id)
        return _cached_file_response(request, settings.previews_dir, photo["focus_crop_key"])

    @app.post("/api/v1/photos/{photo_id}/mark")
    def mark_photo(photo_id: int, body: MarkRequest, store: StoreDep) -> dict:
        if body.user_pick is None and body.user_stars is None and body.accepted_suggestion is None:
            raise HTTPException(
                400, "nothing to set: give user_pick, user_stars and/or accepted_suggestion")
        try:
            return store.set_mark(photo_id, user_pick=body.user_pick,
                                  user_stars=body.user_stars,
                                  accepted_suggestion=body.accepted_suggestion)
        except KeyError as e:
            raise HTTPException(404, f"no photo {photo_id}") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    # -- HDR (M4-B; docs/hdr-export-plan.md §3) -----------------------------------------

    @app.get("/api/v1/photos/{photo_id}/hdr/recipe")
    def get_hdr_recipe(photo_id: int, store: StoreDep, settings: SettingsDep) -> dict:
        _get_photo_or_404(store, photo_id)
        return _hdr_recipe_response(photo_id, store.get_hdr_recipe(photo_id), settings)

    @app.put("/api/v1/photos/{photo_id}/hdr/recipe")
    def put_hdr_recipe(photo_id: int, body: HdrRecipeBody, store: StoreDep,
                       settings: SettingsDep) -> dict:
        _get_photo_or_404(store, photo_id)
        recipe = _merged_recipe(store.get_hdr_recipe(photo_id), body)
        try:
            row = store.save_hdr_recipe(photo_id, recipe.to_dict(), recipe.preset)
        except KeyError as e:
            raise HTTPException(404, f"no photo {photo_id}") from e
        return _hdr_recipe_response(photo_id, row, settings)

    @app.delete("/api/v1/photos/{photo_id}/hdr/recipe")
    def delete_hdr_recipe(photo_id: int, store: StoreDep, settings: SettingsDep) -> dict:
        _get_photo_or_404(store, photo_id)
        store.delete_hdr_recipe(photo_id)
        return _hdr_recipe_response(photo_id, None, settings)

    @app.post("/api/v1/photos/{photo_id}/hdr/preview")
    def hdr_preview(photo_id: int, body: HdrPreviewRequest, request: Request,
                    store: StoreDep, settings: SettingsDep) -> Response:
        """An Ultra HDR gain-map JPEG of the photo under the posted recipe (fields left out
        come from the saved one), at most max_long_side px. The half-size linear decode is
        cached per photo, so a slider move only re-renders."""
        photo = _get_photo_or_404(store, photo_id)
        path, rel, mean_prev = _resolve_pixel_path(store, settings, photo)
        recipe = _merged_recipe(store.get_hdr_recipe(photo_id), body)
        state = request.app.state
        try:
            key = (photo_id, rel, body.max_long_side, path.stat().st_mtime_ns)
            with state.hdr_preview_slots:
                linear = state.hdr_linear_cache.get_or_load(
                    key, lambda: hdr_engine.decode_linear_raw(
                        path, half_size=True, max_long_side=body.max_long_side,
                        target_mean_srgb=mean_prev))
                jpeg, meta = hdr_engine.render_hdr_jpeg(linear, recipe, quality=body.quality)
        except (OSError, RawDecodeError) as e:
            raise _render_http_error(e) from e
        return Response(content=jpeg, media_type="image/jpeg", headers={
            "Cache-Control": "no-store",
            "X-HDR-Headroom-Max": f"{meta.gain_map_max:.3f}",
            "X-HDR-Peak-Linear": f"{linear.peak_linear:.3f}",
            "X-HDR-Base-Gain": f"{linear.base_gain:.3f}"})

    @app.get("/api/v1/photos/{photo_id}/hdr/download")
    def hdr_download(photo_id: int, request: Request, store: StoreDep, settings: SettingsDep,
                     quality: Annotated[int, Query(ge=60, le=100)] = HDR_EXPORT_QUALITY,
                     half_size: bool = False) -> Response:
        """The full-resolution Ultra HDR JPEG under the saved recipe, with the capture
        EXIF / GPS, as an attachment. Renders run one at a time (503 after waiting
        HDR_FULL_RENDER_WAIT_S)."""
        photo = _get_photo_or_404(store, photo_id)
        path, _rel, mean_prev = _resolve_pixel_path(store, settings, photo)
        recipe = hdr_recipe_from_row(store.get_hdr_recipe(photo_id))
        slot = request.app.state.hdr_full_render
        if not slot.acquire(timeout=HDR_FULL_RENDER_WAIT_S):
            raise HTTPException(503, "another full-resolution HDR render is running")
        fallback_exif = {**(photo.get("exif") or {}), "capture_time": photo.get("capture_time")}
        try:
            jpeg, meta = hdr_engine.render_hdr_from_path(
                path, recipe, half_size=half_size, target_mean_srgb=mean_prev,
                quality=quality, copy_exif=True, fallback_exif=fallback_exif)
        except (OSError, RawDecodeError) as e:
            raise _render_http_error(e) from e
        finally:
            slot.release()
        filename = hdr_export_relpath(photo).rsplit("/", 1)[-1]
        return Response(content=jpeg, media_type="image/jpeg", headers={
            "Content-Disposition": _attachment(filename),
            "Cache-Control": "no-store",
            "X-HDR-Headroom-Max": f"{meta.gain_map_max:.3f}"})

    # -- soft delete (§6.3 track 2) ----------------------------------------------------

    @app.post("/api/v1/trash/move")
    def trash_move(body: TrashRequest, store: StoreDep, settings: SettingsDep) -> dict:
        """os.replace the files into <media_root>/<trash>/<rel_path>. With photo_id, every
        path must be one of that photo's files currently in the library."""
        rel_paths = _rel_paths(body.rel_paths)
        if body.photo_id is not None:
            photo = _get_photo_or_404(store, body.photo_id)
            present = {f["rel_path"] for f in photo["files"]
                       if f["is_present"] and f["trash_orig_rel_path"] is None}
            stray = [p for p in rel_paths if p not in present]
            if stray:
                raise HTTPException(400, f"not files of photo {body.photo_id}: {stray}")
        try:
            pairs = move_files_to_trash(settings.media_root, rel_paths, settings.trash_dirname)
        except (OSError, ValueError) as e:
            raise _fs_http_error(e) from e
        try:
            store.record_trashed_files(body.photo_id, pairs)
        except Exception as e:
            log.exception("trash bookkeeping failed; moving %d file(s) back", len(pairs))
            restore_files_from_trash(settings.media_root, pairs, settings.trash_dirname)
            raise HTTPException(500, f"trash bookkeeping failed, files moved back: {e}") from e
        out: dict[str, Any] = {"moved": [{"rel_path": o, "trash_rel_path": t}
                                         for o, t in pairs]}
        if body.photo_id is not None:
            out["photo"] = store.get_photo(body.photo_id)
        return out

    @app.post("/api/v1/trash/restore")
    def trash_restore(body: TrashRequest, store: StoreDep, settings: SettingsDep) -> dict:
        """Move files back from the trash. rel_paths are the original library paths."""
        rel_paths = _rel_paths(body.rel_paths)
        if body.photo_id is not None:
            photo = _get_photo_or_404(store, body.photo_id)
            trashed = {f["trash_orig_rel_path"] for f in photo["files"]
                       if f["trash_orig_rel_path"] is not None}
            stray = [p for p in rel_paths if p not in trashed]
            if stray:
                raise HTTPException(400, f"not trashed files of photo {body.photo_id}: {stray}")
        pairs = [(p, f"{settings.trash_dirname}/{p}") for p in rel_paths]
        try:
            restored = restore_files_from_trash(settings.media_root, pairs,
                                                settings.trash_dirname)
        except (OSError, ValueError) as e:
            raise _fs_http_error(e) from e
        try:
            store.record_restored_files(restored)
        except Exception as e:
            log.exception("restore bookkeeping failed; moving %d file(s) back", len(restored))
            move_files_to_trash(settings.media_root, restored, settings.trash_dirname)
            raise HTTPException(500, f"restore bookkeeping failed, files moved back: {e}") from e
        out: dict[str, Any] = {"restored": restored}
        if body.photo_id is not None:
            out["photo"] = store.get_photo(body.photo_id)
        return out

    # -- Lightroom reject queue (§6.3 track 1; lrplugin/.../SyncRejects.lua) -------------

    @app.post("/api/v1/lightroom/enqueue-rejects")
    def lr_enqueue_rejects(body: LrEnqueueRequest, store: StoreDep) -> dict:
        queued = store.enqueue_lr_rejects(body.photo_ids)
        queued_ids = {q["photo_id"] for q in queued}
        return {"queued": queued,
                "skipped": [pid for pid in body.photo_ids if pid not in queued_ids]}

    @app.get("/api/v1/lightroom/pending-rejects")
    def lr_pending_rejects(store: StoreDep) -> list[dict]:
        """A bare JSON array of {id, photo_id, target_rel_path, action, queued_at, synced_at}:
        the shape SyncRejects.lua decodes."""
        return store.list_pending_lr_rejects()

    @app.post("/api/v1/lightroom/ack-rejects")
    def lr_ack_rejects(body: LrAckRequest, store: StoreDep) -> dict:
        return {"acked": store.ack_lr_rejects(body.ids)}

    return app


# ---------------------------------------------------------------------------
# the M0 control page
# ---------------------------------------------------------------------------

INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RawSelect · M0 控制台</title>
<style>
  body { font: 14px/1.5 system-ui, "Microsoft YaHei", sans-serif; margin: 2rem auto;
         max-width: 72rem; padding: 0 1rem; color: #222; }
  h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; margin-top: 2rem; }
  form { display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; }
  input[type=text] { width: 20rem; padding: .3rem .5rem; }
  button { padding: .4rem 1.2rem; font-size: 1rem; cursor: pointer; }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; padding: .25rem .6rem; border-bottom: 1px solid #ddd; }
  th { background: #f4f4f4; }
  .muted { color: #777; }
</style>
</head>
<body>
<h1>RawSelect · M0 控制台</h1>

<h2>扫描并开始处理</h2>
<form id="scan-form">
  <label>目录（相对 DSLR 根目录，留空 = 全库增量扫描）
    <input type="text" id="target-dir" placeholder="2026/2026-12-06"></label>
  <label>模式 <select id="mode">
    <option value="cull">完整废片初筛（cull）</option>
    <option value="ingest_only">仅归档索引（ingest_only）</option></select></label>
  <label><input type="checkbox" id="retry-failed"> 重跑失败的阶段</label>
  <button type="submit">扫描并开始处理</button>
</form>
<p id="scan-result" class="muted"></p>

<h2>任务进度</h2>
<table id="jobs">
  <thead><tr><th>任务</th><th>目录</th><th>状态</th><th>阶段</th><th>进度</th>
    <th>信息</th><th>创建时间</th></tr></thead>
  <tbody></tbody>
</table>

<h2>拍摄场次</h2>
<table id="shoots">
  <thead><tr><th>场次</th><th>照片数</th><th>已缓存预览</th></tr></thead>
  <tbody></tbody>
</table>

<script>
"use strict";
const live = {};          // job_id -> latest SSE event
async function api(path, options) {
  const r = await fetch(path, options);
  const body = await r.json().catch(() => null);
  if (!r.ok) throw new Error((body && body.detail) || ("HTTP " + r.status));
  return body;
}
function row(cells) {
  const tr = document.createElement("tr");
  for (const c of cells) {
    const td = document.createElement("td");
    td.textContent = c === null || c === undefined ? "" : String(c);
    tr.appendChild(td);
  }
  return tr;
}
function fill(id, rows) { document.querySelector("#" + id + " tbody").replaceChildren(...rows); }
async function loadShoots() {
  const shoots = await api("/api/v1/shoots");
  fill("shoots", shoots.map(s => row([s.shoot, s.photo_count, s.preview_count])));
}
async function loadJobs() {
  const jobs = await api("/api/v1/jobs?limit=20");
  fill("jobs", jobs.map(j => {
    const ev = live[j.id];
    const status = ev ? ev.job_status : j.status;
    const stage = ev ? ev.stage : j.stage_current;
    const done = ev ? ev.done : j.done_count, total = ev ? ev.total : j.total_count;
    const info = (ev && ev.message) || j.error || "";
    return row([j.id.slice(0, 8), j.target_dir || "（全库）", status, stage,
                done + " / " + total, info, j.created_at]);
  }));
}
let timer = null;
function refreshSoon() { clearTimeout(timer); timer = setTimeout(loadJobs, 200); }

document.getElementById("scan-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = document.getElementById("scan-result");
  const body = { target_dir: document.getElementById("target-dir").value.trim() || null,
                 retry_failed: document.getElementById("retry-failed").checked,
                 mode: document.getElementById("mode").value };
  try {
    const res = await api("/api/v1/jobs/scan", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) });
    out.textContent = "已排队：任务 " + res.job_id;
  } catch (err) {
    out.textContent = "提交失败：" + err.message;
  }
  refreshSoon();
});

const es = new EventSource("/api/v1/jobs/events");
es.addEventListener("progress", (e) => {
  const ev = JSON.parse(e.data);
  live[ev.job_id] = ev;
  refreshSoon();
  if (ev.job_status === "done" || ev.job_status === "failed") loadShoots().catch(() => {});
});

loadShoots().catch(err => {
  document.getElementById("scan-result").textContent = "加载失败：" + err.message; });
loadJobs().catch(() => {});
</script>
</body>
</html>
"""


__all__ = ["INDEX_HTML", "SERVICE_NAME", "create_server_app"]
