"""End-to-end M0 (docs/architecture.md §8): rawselect-server <-> broker <-> rawselect-worker.

The FastAPI app runs under TestClient on InMemoryM0Store + InMemoryJobBroker; the worker is the
real IngestAndCacheJobRunner, fed the jobs the server enqueued. Only ExifTool is faked, to pin
the colour space to Adobe RGB."""
from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from rawselect.common import PreviewColorSpace, PreviewSourceKind, Settings, adobe_rgb_icc
from rawselect.common.types import CullTier
from rawselect.ingest import ExtractedExif
from rawselect.queue import InMemoryJobBroker, JobEvent, JobStatus
from rawselect.server.app import create_server_app
from rawselect.stages import CullFrameDecision
from rawselect.worker import IngestAndCacheJobRunner, InMemoryM0Store, PostgresM0Store

SHOOT = "2025-05-17"
REL_DIR = f"2025/{SHOOT}"
ARW_REL = f"{REL_DIR}/_NJS0001.ARW"
DNG_REL = f"{REL_DIR}/_NJS0001.DNG"
JPG_REL = f"{REL_DIR}/_NJS0001.JPG"

# the EXIF header fallback reads the synthetic files' fake TIFF header
pytestmark = pytest.mark.filterwarnings("ignore:Truncated File Read:UserWarning")


# ---------------------------------------------------------------------------
# synthetic files, fake ExifTool, a broker that says when someone subscribed
# ---------------------------------------------------------------------------

def _jpeg(w: int, h: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / w * 255, yy / h * 255, (xx + yy) / (w + h) * 255], axis=-1)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return buf.tobytes()


def _write_raw(path: Path, preview_w: int, preview_h: int, seed: int = 0) -> Path:
    """A TIFF-ish header with one embedded JPEG preview: enough for the preview extractor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"II*\x00" + b"\x00" * 4092 + _jpeg(preview_w, preview_h, seed)
                     + b"\x00" * 4096)
    return path


class _AdobeRgbExif:
    """Stands in for ExifToolPool: upright Sony previews in Adobe RGB, no subprocess."""

    def extract_many(self, paths):
        return [ExtractedExif(capture_epoch=1_747_450_000.0 + i, orient_flip=0,
                              colorspace=PreviewColorSpace.ADOBE_RGB, camera_model="ILCE-7RM3",
                              iso=100, raw_tags={"File:FileName": Path(p).name})
                for i, p in enumerate(paths)]

    def close(self) -> None:
        pass


class _SignalingBroker(InMemoryJobBroker):
    """Sets `subscribed` once a subscription exists, so a test can publish only after the
    SSE stream is listening (pub/sub has no replay)."""

    def __init__(self) -> None:
        super().__init__()
        self.subscribed = threading.Event()

    async def subscribe(self):
        sub = await super().subscribe()
        self.subscribed.set()
        return sub


class _SseReader:
    """GET an SSE URL on a thread. TestClient returns once the stream has ended, so the
    request has to run beside the code that produces the events."""

    def __init__(self, client: TestClient, broker: _SignalingBroker, url: str) -> None:
        self._client, self._url = client, url
        self.response = None
        broker.subscribed.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        assert broker.subscribed.wait(10), "SSE endpoint never subscribed"

    def _run(self) -> None:
        self.response = self._client.get(self._url)

    def events(self, timeout: float = 30) -> list[dict]:
        self._thread.join(timeout)
        assert not self._thread.is_alive(), "SSE stream did not end"
        assert self.response.status_code == 200
        assert self.response.headers["content-type"].startswith("text/event-stream")
        out = []
        for block in self.response.text.split("\n\n"):
            lines = block.splitlines()
            if "event: progress" in lines:
                (data,) = [ln.removeprefix("data: ") for ln in lines if ln.startswith("data: ")]
                out.append(json.loads(data))
        return out


def _work_one(runner: IngestAndCacheJobRunner, broker: InMemoryJobBroker) -> dict:
    """What run_worker_loop does for one job, with the runner's fake ExifTool."""
    job = runner.run_async(broker.dequeue(timeout=5))
    assert job is not None, "the server enqueued nothing"
    return runner.run_job(job)


def _image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    media = tmp_path / "dslr"
    media.mkdir()
    return Settings(media_root=media, thumbs_dir=tmp_path / "cache" / "thumbs",
                    previews_dir=tmp_path / "cache" / "previews", exiftool_pool_size=1)


@pytest.fixture
def store() -> InMemoryM0Store:
    return InMemoryM0Store()


@pytest.fixture
def broker() -> _SignalingBroker:
    return _SignalingBroker()


@pytest.fixture
def client(settings, store, broker):
    with TestClient(create_server_app(settings, store=store, broker=broker)) as c:
        yield c


@pytest.fixture
def runner(settings, store, broker):
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_AdobeRgbExif()) as r:
        yield r


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_server_import_does_not_load_torch():
    code = ("import sys, rawselect.server, rawselect.server.app; "
            "sys.exit(1 if 'torch' in sys.modules else 0)")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         encoding="utf-8", timeout=120)
    assert res.returncode == 0, res.stderr or "rawselect.server.app imported torch"


def test_health_and_control_page(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "service": "rawselect-server"}
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"] == "text/html; charset=utf-8"
    assert "扫描并开始处理" in page.text
    assert "/api/v1/jobs/scan" in page.text and "/api/v1/jobs/events" in page.text


def test_m0_end_to_end(settings, store, broker, client, runner):
    day = settings.media_root / "2025" / SHOOT
    arw = _write_raw(day / "_NJS0001.ARW", 1616, 1080)
    (day / "_NJS0001.JPG").write_bytes(_jpeg(400, 300, seed=1))
    (day / "clip.MOV").write_bytes(b"\x00" * 64)

    # -- 1. the manual trigger: job recorded and queued, the worker runs it ---------------
    r = client.post("/api/v1/jobs/scan", json={})
    assert r.status_code == 202, r.text
    started = r.json()
    job_id = started["job_id"]
    assert started["status"] == "queued" and started["target_dir"] is None
    assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "queued"

    sse = _SseReader(client, broker, f"/api/v1/jobs/events?job_id={job_id}&max_events=100")
    summary = _work_one(runner, broker)
    assert summary["status"] == "done", summary
    assert (summary["groups"], summary["photos_created"], summary["errors"]) == (1, 1, [])

    events = sse.events()
    assert {e["job_id"] for e in events} == {job_id}
    assert events[0]["status"] == "running" and events[0]["stage"] == "scan"
    assert {e["stage"] for e in events} >= {"scan", "ingest"}
    assert (events[-1]["status"], events[-1]["job_status"]) == ("succeeded", "done")
    assert set(events[-1]) >= {"job_id", "status", "stage", "done", "total", "message"}

    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert (job["status"], job["done_count"], job["total_count"]) == ("done", 1, 1)
    assert [j["id"] for j in client.get("/api/v1/jobs").json()] == [job_id]

    # -- 2. one photo; the MOV ignored, the JPG flagged as a companion ---------------------
    page = client.get("/api/v1/photos").json()
    assert (page["limit"], page["offset"], page["next_offset"]) == (200, 0, None)
    (photo,) = page["items"]
    pid = photo["id"]
    assert (photo["shoot"], photo["rel_dir"], photo["stem"]) == (SHOOT, REL_DIR, "_NJS0001")
    assert {f["rel_path"] for f in photo["files"]} == {ARW_REL, JPG_REL}
    assert photo["companion_non_raw"] == [JPG_REL] and photo["has_companion_non_raw"]
    assert photo["preview_source_kind"] == PreviewSourceKind.RAW_NATIVE
    assert photo["preview_cs"] == PreviewColorSpace.ADOBE_RGB
    assert client.get(f"/api/v1/photos/{pid}").json() == photo
    assert [p["id"] for p in client.get(
        "/api/v1/photos", params={"has_companion_non_raw": True}).json()["items"]] == [pid]
    assert client.get("/api/v1/photos", params={"has_companion_non_raw": False}
                      ).json()["items"] == []
    assert client.get("/api/v1/photos", params={"shoot": "nope"}).json()["items"] == []
    (shoot,) = client.get("/api/v1/shoots").json()
    assert (shoot["shoot"], shoot["photo_count"], shoot["preview_count"]) == (SHOOT, 1, 1)

    # -- 3. image streams: ETag, immutable caching, 304; the preview is Adobe RGB tagged ----
    thumb = client.get(f"/api/v1/photos/{pid}/thumb")
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/webp"
    assert thumb.headers["cache-control"] == "public, max-age=31536000, immutable"
    thumb_etag = thumb.headers["etag"]
    assert thumb_etag.startswith('"') and max(_image(thumb.content).size) == 360
    assert client.get(f"/api/v1/photos/{pid}/thumb",
                      headers={"If-None-Match": thumb_etag}).status_code == 304

    preview = client.get(f"/api/v1/photos/{pid}/preview")
    assert preview.status_code == 200 and preview.headers["content-type"] == "image/jpeg"
    assert preview.headers["cache-control"] == "public, max-age=31536000, immutable"
    preview_etag = preview.headers["etag"]
    img = _image(preview.content)
    assert img.size == (1616, 1080)
    assert img.info.get("icc_profile") == adobe_rgb_icc()
    not_modified = client.get(f"/api/v1/photos/{pid}/preview",
                              headers={"If-None-Match": f'W/{preview_etag}, "x"'})
    assert not_modified.status_code == 304 and not_modified.content == b""
    assert not_modified.headers["etag"] == preview_etag
    assert client.get(f"/api/v1/photos/{pid}/preview",
                      headers={"If-None-Match": '"stale"'}).status_code == 200
    assert client.get(f"/api/v1/photos/{pid}/focus-crop").status_code == 404   # M2 makes it
    assert client.get("/api/v1/photos/9999/preview").status_code == 404

    # -- 4. the user's mark --------------------------------------------------------------
    r = client.post(f"/api/v1/photos/{pid}/mark", json={"user_pick": 1, "user_stars": 5})
    assert r.status_code == 200, r.text
    assert (r.json()["user_pick"], r.json()["user_stars"]) == (1, 5)
    assert client.post("/api/v1/photos/9999/mark", json={"user_stars": 3}).status_code == 404
    assert client.post(f"/api/v1/photos/{pid}/mark", json={"user_stars": 6}).status_code == 422
    assert client.post(f"/api/v1/photos/{pid}/mark", json={"user_pick": 2}).status_code == 422
    assert client.post(f"/api/v1/photos/{pid}/mark", json={}).status_code == 400

    # -- 5. Lightroom converts to a lossless DNG, the ARW goes; rescan from the server ------
    arw.unlink()
    _write_raw(day / "_NJS0001.DNG", 1024, 683, seed=2)
    r = client.post("/api/v1/jobs/scan", json={"target_dir": "2025\\2025-05-17\\"})
    assert r.status_code == 202 and r.json()["target_dir"] == REL_DIR
    summary = _work_one(runner, broker)
    assert summary["status"] == "done" and summary["errors"] == [], summary
    assert (summary["photos_created"], summary["photos_changed"]) == (0, 1)
    assert client.get(f"/api/v1/jobs/{r.json()['job_id']}").json()["status"] == "done"

    after = client.get(f"/api/v1/photos/{pid}").json()
    assert [p["id"] for p in client.get("/api/v1/photos").json()["items"]] == [pid]
    assert (after["user_pick"], after["user_stars"]) == (1, 5)
    assert after["preview_source_kind"] == PreviewSourceKind.RAW_NATIVE
    assert (after["preview_orig_key"], after["thumb_key"]) == (
        photo["preview_orig_key"], photo["thumb_key"])
    assert {f["rel_path"]: f["is_present"] for f in after["files"]} == {
        ARW_REL: False, DNG_REL: True, JPG_REL: True}
    assert after["lr_sync_rel_path"] == DNG_REL
    again = client.get(f"/api/v1/photos/{pid}/preview")
    assert again.headers["etag"] == preview_etag and _image(again.content).size == (1616, 1080)

    # -- 6. the Lightroom reject queue, as RawSelectBridge.lrplugin drives it --------------
    r = client.post("/api/v1/lightroom/enqueue-rejects", json={"photo_ids": [pid, 9999]})
    assert r.status_code == 200, r.text
    assert [q["photo_id"] for q in r.json()["queued"]] == [pid]
    assert r.json()["skipped"] == [9999]
    pending = client.get("/api/v1/lightroom/pending-rejects")
    assert pending.status_code == 200
    (item,) = pending.json()                    # a bare JSON array, as SyncRejects.lua expects
    assert item["photo_id"] == pid and item["target_rel_path"] == DNG_REL
    assert isinstance(item["id"], int) and item["target_rel_path"].endswith(".DNG")
    r = client.post("/api/v1/lightroom/ack-rejects", json={"ids": [item["id"]]})
    assert r.status_code == 200 and r.json() == {"acked": 1}
    assert client.post("/api/v1/lightroom/ack-rejects",
                       json={"ids": [item["id"]]}).json() == {"acked": 0}
    assert client.get("/api/v1/lightroom/pending-rejects").json() == []

    # -- 7. soft delete of the companion JPG, then undo -------------------------------------
    jpg_path = settings.media_root / JPG_REL
    trash_path = settings.media_root / "_trash" / JPG_REL
    jpg_bytes = jpg_path.read_bytes()
    assert client.post("/api/v1/trash/move", json={
        "photo_id": pid, "rel_paths": [f"{REL_DIR}/other.JPG"]}).status_code == 400
    assert client.post("/api/v1/trash/move", json={
        "photo_id": None, "rel_paths": ["../outside.JPG"]}).status_code == 400
    assert client.post("/api/v1/trash/move", json={
        "photo_id": None, "rel_paths": [f"{REL_DIR}/gone.JPG"]}).status_code == 404

    r = client.post("/api/v1/trash/move", json={"photo_id": pid, "rel_paths": [JPG_REL]})
    assert r.status_code == 200, r.text
    assert r.json()["moved"] == [{"rel_path": JPG_REL, "trash_rel_path": f"_trash/{JPG_REL}"}]
    assert not jpg_path.exists() and trash_path.read_bytes() == jpg_bytes
    trashed = client.get(f"/api/v1/photos/{pid}").json()
    assert trashed["companion_non_raw"] == [] and not trashed["in_trash"]
    assert {f["rel_path"]: f["trash_orig_rel_path"] for f in trashed["files"]}[
        f"_trash/{JPG_REL}"] == JPG_REL

    r = client.post("/api/v1/trash/restore", json={"photo_id": pid, "rel_paths": [JPG_REL]})
    assert r.status_code == 200, r.text
    assert r.json()["restored"] == [JPG_REL]
    assert jpg_path.read_bytes() == jpg_bytes and not trash_path.exists()
    restored = client.get(f"/api/v1/photos/{pid}").json()
    assert restored["companion_non_raw"] == [JPG_REL] and restored["has_companion_non_raw"]
    assert client.post("/api/v1/trash/restore", json={
        "photo_id": pid, "rel_paths": [JPG_REL]}).status_code == 400   # not in the trash now


def test_sse_bounded_stream_and_job_filter(client, broker):
    sse = _SseReader(client, broker, "/api/v1/jobs/events?max_events=2")
    for i in range(3):
        asyncio.run(broker.publish(JobEvent(f"j{i}", JobStatus.RUNNING, "scan", i, 3)))
    assert [e["job_id"] for e in sse.events()] == ["j0", "j1"]

    sse = _SseReader(client, broker, "/api/v1/jobs/events?job_id=mine")
    for ev in (JobEvent("other", JobStatus.RUNNING, "scan"),
               JobEvent("mine", JobStatus.RUNNING, "ingest", 1, 2),
               JobEvent("mine", JobStatus.FAILED, message="boom")):
        asyncio.run(broker.publish(ev))
    events = sse.events()
    assert [(e["job_id"], e["job_status"]) for e in events] == [
        ("mine", "running"), ("mine", "failed")]


def test_request_validation_and_missing_rows(client, broker):
    assert client.post("/api/v1/jobs/scan", json={"target_dir": "../etc"}).status_code == 400
    assert client.post("/api/v1/jobs/scan", json={"target_dir": "_trash/2025"}).status_code == 400
    assert client.get("/api/v1/jobs/not-a-uuid").status_code == 404
    assert client.get("/api/v1/photos/1").status_code == 404
    assert client.get("/api/v1/photos/1/thumb").status_code == 404
    assert client.get("/api/v1/photos", params={"limit": 0}).status_code == 422
    assert client.post("/api/v1/lightroom/enqueue-rejects",
                       json={"photo_ids": []}).status_code == 422
    assert asyncio.run(broker.queue_length()) == 0


def test_without_store_or_broker_the_app_waits_for_its_lifespan(settings):
    app = create_server_app(settings)          # nothing connects until startup
    client = TestClient(app)                   # no `with`: the lifespan never runs
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/shoots").status_code == 503


def test_server_and_worker_auto_migrate_before_create_pool(settings, monkeypatch):
    import rawselect.db as db_mod
    from rawselect.queue import InMemoryJobBroker
    from rawselect.worker import store as store_mod
    from rawselect.worker.runner import run_worker_loop

    calls: list[str] = []

    class _DummyPool:
        def close(self) -> None:
            calls.append("pool_close")

    class _DummyPgStore:
        def __init__(self, pool, owns_pool: bool = False) -> None:
            self._pool = pool
            self._owns_pool = owns_pool

        def stage_state_store(self):
            return InMemoryM0Store().stage_state_store()

        def close(self) -> None:
            calls.append("store_close")
            if self._owns_pool:
                self._pool.close()

    def fake_migrate(db_url: str) -> list[str]:
        calls.append(f"migrate:{db_url}")
        return ["0001_init"]

    def fake_create_pool(db_url: str):
        calls.append(f"pool:{db_url}")
        return _DummyPool()

    monkeypatch.setattr(db_mod, "migrate_database", fake_migrate)
    monkeypatch.setattr(db_mod, "create_pool", fake_create_pool)
    monkeypatch.setattr(store_mod, "PostgresM0Store", _DummyPgStore)

    app = create_server_app(settings, broker=InMemoryJobBroker())
    with TestClient(app) as c:
        assert c.get("/api/v1/health").status_code == 200
    assert calls[:2] == [f"migrate:{settings.db_url}", f"pool:{settings.db_url}"]

    calls.clear()
    settings.ml_service_url = ""
    assert run_worker_loop(settings, store=None, broker=InMemoryJobBroker(),
                           poll_timeout_s=0.01, idle_timeout_s=0.02) == 0
    assert calls[:2] == [f"migrate:{settings.db_url}", f"pool:{settings.db_url}"]


def test_h3_empty_trash_reappear_and_retrash_succeeds(settings, store, broker, client, runner):
    """H3 regression: emptying _trash/ on NAS, recreating the same relative path, rescanning
    clears in_trash=False, and soft-deleting a second time returns HTTP 200 without collision."""
    day = settings.media_root / "2025" / SHOOT
    arw = _write_raw(day / "_NJS0001.ARW", 1616, 1080, seed=1)
    jpg = day / "_NJS0001.JPG"
    jpg.write_bytes(_jpeg(400, 300, seed=1))

    # 1. Initial scan
    r = client.post("/api/v1/jobs/scan", json={"mode": "ingest_only"})
    assert r.status_code == 202
    assert _work_one(runner, broker)["status"] == "done"
    (photo,) = client.get("/api/v1/photos").json()["items"]
    pid = photo["id"]
    assert photo["in_trash"] is False

    # 2. First soft-delete of ARW + companion JPG
    r = client.post("/api/v1/trash/move", json={"photo_id": pid, "rel_paths": [ARW_REL, JPG_REL]})
    assert r.status_code == 200, r.text
    assert r.json()["photo"]["in_trash"] is True
    assert client.get("/api/v1/photos").json()["items"] == []
    assert client.get("/api/v1/shoots").json() == []

    # 3. User externally empties _trash/ on NAS
    trash_arw = settings.media_root / "_trash" / ARW_REL
    trash_jpg = settings.media_root / "_trash" / JPG_REL
    assert trash_arw.is_file() and trash_jpg.is_file()
    trash_arw.unlink()
    trash_jpg.unlink()

    # 4. New files with the same relative path reappear on disk -> rescan
    _write_raw(arw, 1616, 1080, seed=2)
    jpg.write_bytes(_jpeg(400, 300, seed=2))
    r = client.post("/api/v1/jobs/scan", json={"target_dir": REL_DIR, "mode": "ingest_only"})
    assert r.status_code == 202
    assert _work_one(runner, broker)["status"] == "done"

    reappeared = client.get(f"/api/v1/photos/{pid}").json()
    assert reappeared["in_trash"] is False
    assert [p["id"] for p in client.get("/api/v1/photos").json()["items"]] == [pid]
    shoots = client.get("/api/v1/shoots").json()
    assert len(shoots) == 1 and shoots[0]["photo_count"] == 1

    # 5. Second soft-delete of the same relative paths succeeds cleanly (HTTP 200, no 500)
    r2 = client.post("/api/v1/trash/move", json={"photo_id": pid, "rel_paths": [ARW_REL, JPG_REL]})
    assert r2.status_code == 200, r2.text
    after2 = r2.json()["photo"]
    assert after2["in_trash"] is True
    assert {f["rel_path"]: f["trash_orig_rel_path"] for f in after2["files"]} == {
        f"_trash/{ARW_REL}": ARW_REL,
        f"_trash/{JPG_REL}": JPG_REL,
    }
    assert trash_arw.is_file() and trash_jpg.is_file()
    assert client.get("/api/v1/photos").json()["items"] == []


def test_h3_externally_unlinked_files_hidden_from_active_api_views(
    settings, store, broker, client, runner
):
    """H3 regression: externally deleted photos marked missing by a rescan disappear from
    GET /api/v1/photos, GET /api/v1/shoots, and GET /api/v1/library/folders counts, while
    GET /api/v1/photos?include_missing=true still exposes them."""
    day = settings.media_root / "2025" / SHOOT
    arw1 = _write_raw(day / "_NJS0001.ARW", 400, 300, seed=1)
    _write_raw(day / "_NJS0002.ARW", 400, 300, seed=2)

    assert client.post("/api/v1/jobs/scan", json={"mode": "ingest_only"}).status_code == 202
    assert _work_one(runner, broker)["status"] == "done"
    assert len(client.get("/api/v1/photos").json()["items"]) == 2

    # Unlink one file externally and rescan
    arw1.unlink()
    assert client.post(
        "/api/v1/jobs/scan", json={"target_dir": REL_DIR, "mode": "ingest_only"}
    ).status_code == 202
    summary = _work_one(runner, broker)
    assert summary["status"] == "done" and summary["missing_marked"] == 1

    active = client.get("/api/v1/photos").json()["items"]
    assert [p["stem"] for p in active] == ["_NJS0002"]
    all_including_missing = client.get(
        "/api/v1/photos", params={"include_missing": True}
    ).json()["items"]
    assert [p["stem"] for p in all_including_missing] == ["_NJS0001", "_NJS0002"]

    (shoot,) = client.get("/api/v1/shoots").json()
    assert shoot["photo_count"] == 1
    assert store.folder_progress_counts() == {REL_DIR: {"indexed_count": 1, "culled_count": 0}}
    folders = client.get("/api/v1/library/folders").json()
    folder = folders["years"][0]["folders"][0]
    assert folder["file_count"] == 1 and folder["indexed_count"] == 1


def test_unreject_mark_cancels_pending_lightroom_reject(settings, store, broker, client, runner):
    """M1: marking user_pick=1 (P) or user_pick=0 (U) cancels pending lr_sync_queue rejects,
    while star-only or user_pick=-1 marks leave them intact and acked rows stay untouched."""
    day = settings.media_root / "2025" / SHOOT
    _write_raw(day / "_NJS0001.ARW", 400, 300, seed=1)
    _write_raw(day / "_NJS0002.ARW", 400, 300, seed=2)

    assert client.post("/api/v1/jobs/scan", json={"mode": "ingest_only"}).status_code == 202
    assert _work_one(runner, broker)["status"] == "done"
    p1, p2 = (p["id"] for p in client.get("/api/v1/photos").json()["items"])

    enq = client.post("/api/v1/lightroom/enqueue-rejects", json={"photo_ids": [p1, p2]})
    assert enq.status_code == 200
    assert [q["photo_id"] for q in enq.json()["queued"]] == [p1, p2]
    pending = client.get("/api/v1/lightroom/pending-rejects").json()
    assert [q["photo_id"] for q in pending] == [p1, p2]
    p2_qid = next(q["id"] for q in pending if q["photo_id"] == p2)

    # Updating stars only keeps p1 pending
    assert client.post(f"/api/v1/photos/{p1}/mark", json={"user_stars": 3}).status_code == 200
    pending_ids = [q["photo_id"] for q in client.get("/api/v1/lightroom/pending-rejects").json()]
    assert pending_ids == [p1, p2]

    # Marking p1 as user_pick=1 (P) cancels p1 while p2 remains pending
    assert client.post(f"/api/v1/photos/{p1}/mark", json={"user_pick": 1}).status_code == 200
    assert [q["photo_id"] for q in client.get("/api/v1/lightroom/pending-rejects").json()] == [p2]

    # Re-enqueueing p1 and marking user_pick=0 (U) also cancels p1
    re_enq = client.post("/api/v1/lightroom/enqueue-rejects", json={"photo_ids": [p1]})
    assert re_enq.status_code == 200
    pending_set = {q["photo_id"] for q in client.get("/api/v1/lightroom/pending-rejects").json()}
    assert pending_set == {p1, p2}
    assert client.post(f"/api/v1/photos/{p1}/mark", json={"user_pick": 0}).status_code == 200
    assert [q["photo_id"] for q in client.get("/api/v1/lightroom/pending-rejects").json()] == [p2]

    # Acking p2 then marking p2 as user_pick=1 succeeds cleanly and leaves the acked row intact
    ack = client.post("/api/v1/lightroom/ack-rejects", json={"ids": [p2_qid]})
    assert ack.status_code == 200 and ack.json() == {"acked": 1}
    assert client.post(f"/api/v1/photos/{p2}/mark", json={"user_pick": 1}).status_code == 200
    assert client.get("/api/v1/lightroom/pending-rejects").json() == []
    assert store._lr_queue[p2_qid]["synced_at"] is not None

    # Verify PostgresM0Store.set_mark SQL behavior on a fake connection pool
    executed: list[tuple[str, object]] = []

    class _FakeCursor:
        def __init__(self) -> None:
            self._one: dict | None = None
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=None) -> None:
            executed.append((sql, params))
            if "SELECT id FROM photos" in sql:
                self._one = {"id": 1}
            elif "INSERT INTO marks" in sql:
                pick = params["pick"] if params["pick"] is not None else 0
                self._one = {
                    "user_pick": pick,
                    "user_stars": params["stars"],
                    "accepted_suggestion": False,
                    "updated_at": None,
                }
            elif "DELETE FROM lr_sync_queue" in sql:
                self.rowcount = 1

        def fetchone(self):
            return self._one

    class _FakeConn:
        def cursor(self, **kwargs):
            return _FakeCursor()

    class _FakePool:
        def __init__(self) -> None:
            self.connections = 0

        def connection(self):
            pool = self

            class _Ctx:
                def __enter__(self):
                    pool.connections += 1
                    return _FakeConn()

                def __exit__(self, *args):
                    return False

            return _Ctx()

    pool = _FakePool()
    pg_store = PostgresM0Store(pool)

    executed.clear()
    pg_store.set_mark(1, user_pick=1)
    assert pool.connections == 1
    assert any("DELETE FROM lr_sync_queue" in sql for sql, _ in executed)

    executed.clear()
    pg_store.set_mark(1, user_pick=0)
    assert pool.connections == 2
    assert any("DELETE FROM lr_sync_queue" in sql for sql, _ in executed)

    executed.clear()
    pg_store.set_mark(1, user_stars=4)
    assert pool.connections == 3
    assert not any("DELETE FROM lr_sync_queue" in sql for sql, _ in executed)

    executed.clear()
    pg_store.set_mark(1, user_pick=-1)
    assert pool.connections == 4
    assert not any("DELETE FROM lr_sync_queue" in sql for sql, _ in executed)


def test_m4_star_reset_clears_user_stars_to_null(settings, store, broker, client, runner):
    """M4: user_stars=0 clears user_stars back to NULL/None so model_stars is shown again."""
    day = settings.media_root / "2025" / SHOOT
    _write_raw(day / "_NJS0001.ARW", 400, 300, seed=1)

    assert client.post("/api/v1/jobs/scan", json={"mode": "ingest_only"}).status_code == 202
    assert _work_one(runner, broker)["status"] == "done"
    (photo,) = client.get("/api/v1/photos").json()["items"]
    pid = photo["id"]

    store.save_cull_decisions([
        CullFrameDecision(
            photo_id=pid, scene_id="s1", scene_category="portrait", category_manual=False,
            group_id=None, tier=CullTier.KEEP, deletable=False, stars=3,
            quality_pct=0.75, reasons=[],
        ),
    ])

    r = client.post(f"/api/v1/photos/{pid}/mark", json={"user_stars": 4})
    assert r.status_code == 200 and r.json()["user_stars"] == 4
    cur = client.get(f"/api/v1/photos/{pid}").json()
    assert cur["user_stars"] == 4 and cur["model_stars"] == 3

    r0 = client.post(f"/api/v1/photos/{pid}/mark", json={"user_stars": 0})
    assert r0.status_code == 200 and r0.json()["user_stars"] is None
    after = client.get(f"/api/v1/photos/{pid}").json()
    assert after["user_stars"] is None and after["model_stars"] == 3

    # Verify PostgresM0Store.set_mark SQL resets 0 -> NULL and handles eff_acc
    executed: list[tuple[str, object]] = []

    class _FakeCursor:
        def __init__(self) -> None:
            self._one: dict | None = None
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=None) -> None:
            executed.append((sql, params))
            if "SELECT id FROM photos" in sql:
                self._one = {"id": 1}
            elif "INSERT INTO marks" in sql:
                stars = None if params["stars"] == 0 else params["stars"]
                acc = bool(params["acc"]) if params["acc"] is not None else False
                self._one = {
                    "user_pick": params["pick"] if params["pick"] is not None else 0,
                    "user_stars": stars,
                    "accepted_suggestion": acc,
                    "updated_at": None,
                }

        def fetchone(self):
            return self._one

    class _FakeConn:
        def cursor(self, **kwargs):
            return _FakeCursor()

    class _FakePool:
        def connection(self):
            class _Ctx:
                def __enter__(self):
                    return _FakeConn()

                def __exit__(self, *args):
                    return False

            return _Ctx()

    pg_store = PostgresM0Store(_FakePool())

    res = pg_store.set_mark(1, user_stars=0)
    assert res["user_stars"] is None
    insert_sql, insert_params = next((s, p) for s, p in executed if "INSERT INTO marks" in s)
    assert "NULLIF(%(stars)s::smallint, 0)" in insert_sql
    assert "WHEN %(stars)s::smallint = 0 THEN NULL" in insert_sql
    assert insert_params == {"id": 1, "pick": None, "stars": 0, "acc": None}

    executed.clear()
    res_acc = pg_store.set_mark(1, user_pick=-1, accepted_suggestion=True)
    assert res_acc["accepted_suggestion"] is True
    _, params_acc = next((s, p) for s, p in executed if "INSERT INTO marks" in s)
    assert params_acc["acc"] is True

    executed.clear()
    res_manual = pg_store.set_mark(1, user_pick=-1)
    assert res_manual["accepted_suggestion"] is False
    _, params_manual = next((s, p) for s, p in executed if "INSERT INTO marks" in s)
    assert params_manual["acc"] is False


def test_m4_accepted_suggestion_and_recull_release(settings, store, broker, client, runner):
    """M4: accepted_suggestion flows through /mark; save_cull_decisions releases AI-accepted
    rejects (and cancels their pending LR rejects) when deletable becomes False, while manual
    rejects, AI-accepted keeps, and still-deletable frames stay untouched."""
    day = settings.media_root / "2025" / SHOOT
    _write_raw(day / "_NJS0001.ARW", 400, 300, seed=1)
    _write_raw(day / "_NJS0002.ARW", 400, 300, seed=2)
    _write_raw(day / "_NJS0003.ARW", 400, 300, seed=3)

    assert client.post("/api/v1/jobs/scan", json={"mode": "ingest_only"}).status_code == 202
    assert _work_one(runner, broker)["status"] == "done"
    p1, p2, p3 = (p["id"] for p in client.get("/api/v1/photos").json()["items"])

    def _decision(pid: int, *, deletable: bool) -> CullFrameDecision:
        return CullFrameDecision(
            photo_id=pid,
            scene_id="s1",
            scene_category="portrait" if deletable else "documentary",
            category_manual=not deletable,
            group_id=None,
            tier=CullTier.REJECT_HARD if deletable else CullTier.KEEP,
            deletable=deletable,
            stars=2 if deletable else 4,
            quality_pct=0.2 if deletable else 0.8,
            reasons=["eyes_closed"] if deletable else [],
        )

    store.save_cull_decisions([
        _decision(p1, deletable=True),
        _decision(p2, deletable=True),
        _decision(p3, deletable=False),
    ])

    # p1: AI-accepted reject; p2: manual reject; p3: AI-accepted keep
    r1 = client.post(
        f"/api/v1/photos/{p1}/mark", json={"user_pick": -1, "accepted_suggestion": True}
    )
    assert r1.status_code == 200
    assert (r1.json()["user_pick"], r1.json()["accepted_suggestion"]) == (-1, True)

    # Changing stars alone preserves accepted_suggestion=True
    r1_stars = client.post(f"/api/v1/photos/{p1}/mark", json={"user_stars": 4})
    assert r1_stars.status_code == 200
    assert (r1_stars.json()["user_stars"], r1_stars.json()["accepted_suggestion"]) == (4, True)

    r2 = client.post(f"/api/v1/photos/{p2}/mark", json={"user_pick": -1})
    assert r2.status_code == 200
    assert (r2.json()["user_pick"], r2.json()["accepted_suggestion"]) == (-1, False)

    r3 = client.post(
        f"/api/v1/photos/{p3}/mark", json={"user_pick": 1, "accepted_suggestion": True}
    )
    assert r3.status_code == 200
    assert (r3.json()["user_pick"], r3.json()["accepted_suggestion"]) == (1, True)

    # Enqueue LR rejects for p1 and p2
    enq = client.post("/api/v1/lightroom/enqueue-rejects", json={"photo_ids": [p1, p2]})
    assert enq.status_code == 200
    assert [q["photo_id"] for q in client.get("/api/v1/lightroom/pending-rejects").json()] == [
        p1, p2
    ]

    # Re-cull where p1 still deletable: nothing released
    store.save_cull_decisions([
        _decision(p1, deletable=True),
        _decision(p2, deletable=True),
        _decision(p3, deletable=False),
    ])
    p1_view = client.get(f"/api/v1/photos/{p1}").json()
    assert (p1_view["user_pick"], p1_view["accepted_suggestion"]) == (-1, True)
    assert [q["photo_id"] for q in client.get("/api/v1/lightroom/pending-rejects").json()] == [
        p1, p2
    ]

    # Re-cull where p1 and p2 are no longer deletable:
    # p1 released & LR reject cancelled; p2 manual reject & LR reject preserved; p3 keep untouched
    store.save_cull_decisions([
        _decision(p1, deletable=False),
        _decision(p2, deletable=False),
        _decision(p3, deletable=False),
    ])
    p1_after = client.get(f"/api/v1/photos/{p1}").json()
    p2_after = client.get(f"/api/v1/photos/{p2}").json()
    p3_after = client.get(f"/api/v1/photos/{p3}").json()
    assert (p1_after["user_pick"], p1_after["accepted_suggestion"], p1_after["user_stars"]) == (
        0, False, 4
    )
    assert (p2_after["user_pick"], p2_after["accepted_suggestion"]) == (-1, False)
    assert (p3_after["user_pick"], p3_after["accepted_suggestion"]) == (1, True)
    assert [q["photo_id"] for q in client.get("/api/v1/lightroom/pending-rejects").json()] == [p2]

    # Manual pick supersedes an earlier AI-accepted suggestion
    r3_manual = client.post(f"/api/v1/photos/{p3}/mark", json={"user_pick": 1})
    assert r3_manual.status_code == 200 and r3_manual.json()["accepted_suggestion"] is False

    # Verify PostgresM0Store.save_cull_decisions runs the release UPDATE + LR cancel in one tx
    executed: list[tuple[str, object]] = []

    class _FakeCursor:
        def __init__(self) -> None:
            self._rows: list[dict] = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def executemany(self, sql: str, seq) -> None:
            rows = list(seq)
            executed.append((sql, rows))
            self.rowcount = len(rows)

        def execute(self, sql: str, params=None) -> None:
            executed.append((sql, params))
            if "UPDATE marks" in sql:
                self._rows = [{"photo_id": p1}]
                self.rowcount = 1
            elif "DELETE FROM lr_sync_queue" in sql:
                self.rowcount = 1

        def fetchall(self):
            return self._rows

    class _FakeConn:
        def cursor(self, **kwargs):
            return _FakeCursor()

    class _FakePool:
        def __init__(self) -> None:
            self.connections = 0

        def connection(self):
            pool = self

            class _Ctx:
                def __enter__(self):
                    pool.connections += 1
                    return _FakeConn()

                def __exit__(self, *args):
                    return False

            return _Ctx()

    pool = _FakePool()
    pg_store = PostgresM0Store(pool)

    # All deletable -> no UPDATE marks query
    pg_store.save_cull_decisions([_decision(p1, deletable=True)])
    assert pool.connections == 1
    assert not any("UPDATE marks" in sql for sql, _ in executed)

    # Non-deletable -> UPDATE marks + DELETE FROM lr_sync_queue for released photo_ids in same tx
    executed.clear()
    pg_store.save_cull_decisions([_decision(p1, deletable=False), _decision(p2, deletable=True)])
    assert pool.connections == 2
    update_sql, update_params = next((s, p) for s, p in executed if "UPDATE marks" in s)
    assert "accepted_suggestion AND user_pick = -1" in update_sql
    assert update_params == ([p1],)
    cancel_calls = [(s, p) for s, p in executed if "DELETE FROM lr_sync_queue" in s]
    assert len(cancel_calls) == 1 and cancel_calls[0][1][0] == p1
