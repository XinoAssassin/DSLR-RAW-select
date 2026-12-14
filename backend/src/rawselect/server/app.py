"""rawselect-server: the FastAPI app (docs/architecture.md §4, §5.2, §6).

REST over the M0 store, the manual "scan and process" trigger (enqueued on the broker for
rawselect-worker, in `cull` or `ingest_only` mode), SSE relay of the worker's progress events,
the three cache tiers streamed with content-addressed ETags, the built web SPA (web/dist) with
the M0 control page as its fallback, soft delete into
<media_root>/_trash, and the queue the RawSelectBridge.lrplugin pulls Lightroom rejects from.
M2 adds the per-shoot cull switches (ignore_eyes, a scene's category), which re-cull the shoot
from stored metrics at once, and SigLIP 2 text search through rawselect-ml.

The store is synchronous (psycopg), so endpoints that touch it are plain `def` and run in the
thread pool; only the broker calls are awaited. No torch here: the server never does GPU work,
it only asks rawselect-ml for a query's text vector.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..common.config import Settings, get_settings
from ..common.paths import normalize_rel_dir
from ..queue import Job, JobBroker, JobEvent, JobStatus
from ..worker.runner import SIGLIP2_B16, cull_tier_counts, recull_shoot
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


class ShootOptionsRequest(BaseModel):
    ignore_eyes: bool


class SceneCategoryRequest(BaseModel):
    category: Literal["portrait", "documentary", "landscape"]


class MarkRequest(BaseModel):
    user_pick: int | None = Field(default=None, ge=-1, le=1, description="1 keep, -1 reject")
    user_stars: int | None = Field(default=None, ge=0, le=5)


class TrashRequest(BaseModel):
    photo_id: int | None = None
    rel_paths: list[str] = Field(min_length=1, description="paths relative to the media root")


class LrEnqueueRequest(BaseModel):
    photo_ids: list[int] = Field(min_length=1)


class LrAckRequest(BaseModel):
    ids: list[int] = Field(default_factory=list)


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

    # -- jobs ------------------------------------------------------------------------

    @app.post("/api/v1/jobs/scan", status_code=202)
    async def start_scan(body: ScanRequest, store: StoreDep, broker: BrokerDep,
                         settings: SettingsDep) -> dict:
        """The manual "scan and process" button (§5.2): record a job, hand it to the worker."""
        try:
            target = normalize_rel_dir(body.target_dir or "") or None
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if target is not None and target.split("/")[0] == settings.trash_dirname:
            raise HTTPException(400, f"{settings.trash_dirname}/ is never scanned")
        job = await run_in_threadpool(lambda: store.create_job("scan", target, mode=body.mode))
        params = {"target_dir": target, "retry_failed": body.retry_failed, "mode": body.mode}
        try:
            await broker.enqueue(Job("scan", params, job_id=job["id"]))
        except Exception as e:
            log.exception("job %s: enqueue failed", job["id"])
            await run_in_threadpool(store.update_job_progress, job["id"], status="failed",
                                    error=f"enqueue failed: {type(e).__name__}: {e}")
            raise HTTPException(503, f"job queue unavailable: {e}") from e
        try:
            await broker.publish(JobEvent(job["id"], JobStatus.QUEUED, message="queued"))
        except Exception as e:      # progress is best effort; the job itself is queued
            log.warning("job %s: queued event not published: %s", job["id"], e)
        return {"job_id": job["id"], "status": "queued", "target_dir": target,
                "retry_failed": body.retry_failed, "mode": body.mode}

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
                    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
                    offset: Annotated[int, Query(ge=0)] = 0) -> dict:
        items = store.list_photos(shoot=shoot, tier=tier, deletable=deletable,
                                  has_companion_non_raw=has_companion_non_raw,
                                  has_redundant_arw_dng=has_redundant_arw_dng,
                                  include_trashed=include_trashed, limit=limit, offset=offset)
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
        if body.user_pick is None and body.user_stars is None:
            raise HTTPException(400, "nothing to set: give user_pick and/or user_stars")
        try:
            return store.set_mark(photo_id, user_pick=body.user_pick,
                                  user_stars=body.user_stars)
        except KeyError as e:
            raise HTTPException(404, f"no photo {photo_id}") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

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
