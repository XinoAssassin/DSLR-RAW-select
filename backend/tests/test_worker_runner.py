"""rawselect.worker: the M0 store pair and the scan/ingest/cache runner.

The lifecycle tests run against InMemoryM0Store always, and against PostgresM0Store as well when
RAWSELECT_TEST_DB_URL points at a scratch PostgreSQL 17 + pgvector database."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest

from rawselect.common import (
    FileKind,
    PreviewColorSpace,
    PreviewSourceKind,
    Settings,
    StageStatus,
)
from rawselect.imaging import DecodedHalf
from rawselect.ingest import ExtractedExif, LogicalPhotoGroup, ScannedFile
from rawselect.pipeline import Stage, StageRegistry, StageResult
from rawselect.queue import InMemoryJobBroker, Job, JobStatus
from rawselect.worker import (
    IngestAndCacheJobRunner,
    InMemoryM0Store,
    M0Store,
    PostgresM0Store,
    run_worker_loop,
)
from rawselect.worker import runner as runner_mod

SHOOT = "2025-05-17"
REL_DIR = f"2025/{SHOOT}"
LIVE_DB_URL = os.environ.get("RAWSELECT_TEST_DB_URL")

# the EXIF header fallback reads the synthetic files' fake TIFF header
pytestmark = pytest.mark.filterwarnings("ignore:Truncated File Read:UserWarning")


# ---------------------------------------------------------------------------
# synthetic RAW / DNG files: a TIFF-ish header with one embedded JPEG preview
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"II*\x00" + b"\x00" * 4092 + _jpeg(preview_w, preview_h, seed)
                     + b"\x00" * 4096)
    return path


def _dims(path: Path) -> tuple[int, int]:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    assert img is not None, path
    return img.shape[1], img.shape[0]


class _FakeExif:
    """Stands in for ExifToolPool: fixed orientation / colour space, no subprocess."""

    def __init__(self, orient_flip: int = 0,
                 colorspace: PreviewColorSpace = PreviewColorSpace.SRGB) -> None:
        self.orient_flip, self.colorspace = orient_flip, colorspace
        self.calls: list[list[Path]] = []

    def extract_many(self, paths):
        self.calls.append(list(paths))
        return [ExtractedExif(capture_epoch=1_747_450_000.0 + i, orient_flip=self.orient_flip,
                              colorspace=self.colorspace, camera_model="ILCE-7RM3", iso=100,
                              raw_tags={"File:FileName": Path(p).name})
                for i, p in enumerate(paths)]

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    media = tmp_path / "dslr"
    media.mkdir()
    return Settings(media_root=media, thumbs_dir=tmp_path / "cache" / "thumbs",
                    previews_dir=tmp_path / "cache" / "previews", exiftool_pool_size=1)


def _postgres_store() -> Iterator[PostgresM0Store]:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    from rawselect.db import apply_migrations

    schema = f"rawselect_worker_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(LIVE_DB_URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        conn.execute(f'SET search_path TO "{schema}", public')
        apply_migrations(conn)
    pool = ConnectionPool(LIVE_DB_URL, min_size=1, max_size=4, open=True,
                          kwargs={"row_factory": dict_row,
                                  "options": f"-c search_path={schema},public"})
    try:
        yield PostgresM0Store(pool, owns_pool=True)
    finally:
        pool.close()
        with psycopg.connect(LIVE_DB_URL, autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture(params=[
    "memory",
    pytest.param("postgres", marks=pytest.mark.skipif(
        not LIVE_DB_URL, reason="set RAWSELECT_TEST_DB_URL to a scratch database")),
])
def store(request) -> Iterator[M0Store]:
    if request.param == "memory":
        yield InMemoryM0Store()
    else:
        yield from _postgres_store()


@pytest.fixture
def broker() -> InMemoryJobBroker:
    return InMemoryJobBroker()


def _events(sub) -> list:
    async def drain():
        out = []
        while (ev := await sub.get(timeout=0.05)) is not None:
            out.append(ev)
        return out
    return asyncio.run(drain())


# ---------------------------------------------------------------------------
# the §5.1 lifecycle
# ---------------------------------------------------------------------------

def test_arw_to_dng_lifecycle_keeps_id_marks_and_high_res_preview(settings, store, broker):
    day = settings.media_root / "2025" / SHOOT
    arw = _write_raw(day / "_NJS0001.ARW", 1616, 1080)
    (day / "_NJS0001.JPG").write_bytes(_jpeg(400, 300, seed=1))
    (day / "clip.MOV").write_bytes(b"\x00" * 64)
    sub = asyncio.run(broker.subscribe())

    with IngestAndCacheJobRunner(settings, store, broker) as runner:
        # -- first scan: ARW + companion JPG, the MOV is ignored --------------------------
        job = store.create_job("scan", None)
        summary = runner.run_scan_job(job["id"])
        assert summary["status"] == "done", summary
        assert (summary["groups"], summary["photos_created"]) == (1, 1)
        assert summary["previews_built"] == 1
        assert summary["errors"] == []
        done_job = store.get_job(job["id"])
        assert (done_job["status"], done_job["done_count"]) == ("done", 1)
        assert done_job["total_count"] == 1
        assert done_job["started_at"] and done_job["finished_at"]

        events = _events(sub)
        assert events[0].status is JobStatus.RUNNING and events[0].stage == "scan"
        assert events[-1].status is JobStatus.SUCCEEDED and events[-1].job_id == job["id"]
        assert {e.stage for e in events} >= {"scan", "ingest"}

        (photo,) = store.list_photos()
        pid = photo["id"]
        assert (photo["shoot"], photo["rel_dir"], photo["stem"]) == (SHOOT, REL_DIR, "_NJS0001")
        assert photo["status"] == "ingested"
        assert photo["preview_source_kind"] == PreviewSourceKind.RAW_NATIVE
        assert {f["rel_path"] for f in photo["files"]} == {
            f"{REL_DIR}/_NJS0001.ARW", f"{REL_DIR}/_NJS0001.JPG"}
        assert photo["companion_non_raw"] == [f"{REL_DIR}/_NJS0001.JPG"]
        assert photo["has_companion_non_raw"] and not photo["has_redundant_arw_dng_pair"]
        assert photo["pixel_rel_path"] == photo["lr_sync_rel_path"] == f"{REL_DIR}/_NJS0001.ARW"
        assert photo["exif"] is not None
        orig_key, thumb_key = photo["preview_orig_key"], photo["thumb_key"]
        assert _dims(settings.previews_dir / orig_key) == (1616, 1080)
        assert max(_dims(settings.thumbs_dir / thumb_key)) == 360
        assert [p["id"] for p in store.list_photos(has_companion_non_raw=True)] == [pid]
        assert store.list_shoots() == [{"shoot": SHOOT, "photo_count": 1, "preview_count": 1,
                                        "first_capture_epoch": photo["capture_epoch"],
                                        "last_capture_epoch": photo["capture_epoch"]}]

        # -- the user marks it; a reject is queued against the ARW -------------------------
        mark = store.set_mark(pid, user_pick=1, user_stars=5)
        assert (mark["user_pick"], mark["user_stars"]) == (1, 5)
        (queued,) = store.enqueue_lr_rejects([pid])
        assert queued["target_rel_path"] == f"{REL_DIR}/_NJS0001.ARW"

        # -- Lightroom converts to a lossless DNG and the ARW goes away -------------------
        arw.unlink()
        _write_raw(day / "_NJS0001.DNG", 1024, 683, seed=2)
        job2 = store.create_job("scan", REL_DIR)
        summary2 = runner.run_scan_job(job2["id"], REL_DIR)
        assert summary2["status"] == "done", summary2
        assert (summary2["photos_created"], summary2["photos_changed"]) == (0, 1)
        assert summary2["previews_built"] == 0 and summary2["errors"] == []

        after = store.get_photo(pid)
        assert [p["id"] for p in store.list_photos()] == [pid]
        assert (after["user_pick"], after["user_stars"]) == (1, 5)
        assert after["preview_source_kind"] == PreviewSourceKind.RAW_NATIVE
        assert (after["preview_orig_key"], after["thumb_key"]) == (orig_key, thumb_key)
        assert _dims(settings.previews_dir / after["preview_orig_key"]) == (1616, 1080)
        assert {f["rel_path"]: f["is_present"] for f in after["files"]} == {
            f"{REL_DIR}/_NJS0001.ARW": False, f"{REL_DIR}/_NJS0001.DNG": True,
            f"{REL_DIR}/_NJS0001.JPG": True}
        assert after["pixel_rel_path"] == after["lr_sync_rel_path"] == f"{REL_DIR}/_NJS0001.DNG"

        (pending,) = store.list_pending_lr_rejects()
        assert pending["id"] == queued["id"] and pending["photo_id"] == pid
        assert pending["target_rel_path"].endswith(".DNG")

        # -- the store itself refuses a downgrade too ---------------------------------------
        dng_artifacts = runner.build_preview(day / "_NJS0001.DNG", ExtractedExif())
        assert dng_artifacts.source_kind is PreviewSourceKind.DNG_EMBEDDED
        assert not store.save_preview_artifacts(pid, dng_artifacts)
        assert store.get_photo(pid)["preview_orig_key"] == orig_key

        # -- the ARW comes back beside the DNG: flagged as a redundant pair -----------------
        _write_raw(arw, 1616, 1080)
        assert runner.run_scan_job(store.create_job("scan", None)["id"])["status"] == "done"
        both = store.get_photo(pid)
        assert both["has_redundant_arw_dng_pair"]
        assert both["pixel_rel_path"].endswith(".ARW")
        assert both["lr_sync_rel_path"].endswith(".DNG")
        assert [p["id"] for p in store.list_photos(has_redundant_arw_dng=True)] == [pid]
        assert store.list_photos(has_redundant_arw_dng=False) == []

        assert store.ack_lr_rejects([pending["id"]]) == 1
        assert store.ack_lr_rejects([pending["id"]]) == 0
        assert store.list_pending_lr_rejects() == []
    asyncio.run(sub.close())


def test_dng_only_photo_falls_back_to_embedded_when_half_decode_fails(settings, store, broker):
    _write_raw(settings.media_root / "2026" / "a" / "_DSC0002.dng", 1024, 683)
    with IngestAndCacheJobRunner(settings, store, broker) as runner:
        summary = runner.run_scan_job(store.create_job("scan", None)["id"])
    assert summary["status"] == "done" and summary["errors"] == []
    (photo,) = store.list_photos()
    assert photo["preview_source_kind"] == PreviewSourceKind.DNG_EMBEDDED
    assert _dims(settings.previews_dir / photo["preview_orig_key"]) == (1024, 683)


def test_dng_only_photo_gets_an_upright_half_rendered_preview(settings, store, broker,
                                                              monkeypatch):
    dng = _write_raw(settings.media_root / "2026" / "b" / "_DSC0003.DNG", 1024, 683)
    half = np.full((1200, 1800, 3), 128, np.uint8)          # landscape, already upright
    monkeypatch.setattr(runner_mod, "decode_raw_half",
                        lambda p: DecodedHalf(half, 1800, 1200, raw_flip=6))
    exif = _FakeExif(orient_flip=6, colorspace=PreviewColorSpace.ADOBE_RGB)
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=exif) as runner:
        summary = runner.run_scan_job(store.create_job("scan", None)["id"])
    assert summary["previews_half_rendered"] == 1 and exif.calls == [[dng]]
    (photo,) = store.list_photos()
    assert photo["preview_source_kind"] == PreviewSourceKind.HALF_RENDERED
    assert photo["preview_cs"] == PreviewColorSpace.SRGB
    assert photo["preview_orig_key"] == photo["preview_srgb_key"]
    # orient_flip=0 for a half render: 1800x1200 scaled to 1616, not turned on its side
    assert _dims(settings.previews_dir / photo["preview_orig_key"]) == (1616, 1077)
    assert photo["orient"] == 6 and photo["exif"]["camera_model"] == "ILCE-7RM3"


def test_embedded_arw_preview_is_rotated_by_the_exif_flip(settings, store, broker):
    _write_raw(settings.media_root / REL_DIR / "_NJS0005.ARW", 1616, 1080)
    exif = _FakeExif(orient_flip=6, colorspace=PreviewColorSpace.ADOBE_RGB)
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=exif) as runner:
        runner.run_scan_job(store.create_job("scan", None)["id"])
    (photo,) = store.list_photos()
    assert photo["preview_cs"] == PreviewColorSpace.ADOBE_RGB
    assert photo["preview_orig_key"] != photo["preview_srgb_key"]
    assert _dims(settings.previews_dir / photo["preview_orig_key"]) == (1080, 1616)
    assert _dims(settings.previews_dir / photo["preview_srgb_key"]) == (1080, 1616)


def test_unreadable_file_fails_the_photo_not_the_job(settings, store, broker):
    _write_raw(settings.media_root / REL_DIR / "_NJS0001.ARW", 1616, 1080)
    (settings.media_root / REL_DIR / "_NJS0002.ARW").write_bytes(b"not a raw at all")
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        summary = runner.run_scan_job(store.create_job("scan", None)["id"])
    assert summary["status"] == "done"
    assert [e["rel_path"] for e in summary["errors"]] == [f"{REL_DIR}/_NJS0002.ARW"]
    status = {p["stem"]: (p["status"], p["preview_orig_key"] is not None)
              for p in store.list_photos()}
    assert status == {"_NJS0001": ("ingested", True), "_NJS0002": ("ingest_failed", False)}


def test_missing_scan_root_fails_the_job(settings, store, broker):
    job = store.create_job("scan", "2030/nowhere")
    sub = asyncio.run(broker.subscribe())
    with IngestAndCacheJobRunner(settings, store, broker) as runner:
        summary = runner.run_scan_job(job["id"], "2030/nowhere")
    assert summary["status"] == "failed" and "NotADirectoryError" in summary["error"]
    row = store.get_job(job["id"])
    assert row["status"] == "failed" and "NotADirectoryError" in row["error"]
    assert _events(sub)[-1].status is JobStatus.FAILED
    asyncio.run(sub.close())


def test_rescan_of_a_subdir_marks_only_files_gone_from_it(settings, store, broker):
    a = _write_raw(settings.media_root / "2025" / "a" / "_X0001.ARW", 400, 300)
    _write_raw(settings.media_root / "2025" / "b" / "_X0001.ARW", 400, 300)
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        runner.run_scan_job(store.create_job("scan", None)["id"])
        a.unlink()
        summary = runner.run_scan_job(store.create_job("scan", "2025/b")["id"], "2025/b")
        assert summary["missing_marked"] == 0
        summary = runner.run_scan_job(store.create_job("scan", "2025/a")["id"], "2025/a")
        assert summary["missing_marked"] == 1 and summary["groups"] == 0
    active = {p["rel_dir"]: [f["is_present"] for f in p["files"]] for p in store.list_photos()}
    assert active == {"2025/b": [True]}
    assert [s["shoot"] for s in store.list_shoots()] == ["2025_b"]
    assert store.folder_progress_counts() == {"2025/b": {"indexed_count": 1, "culled_count": 1}}
    with_missing = {
        p["rel_dir"]: [f["is_present"] for f in p["files"]]
        for p in store.list_photos(include_missing=True)
    }
    assert with_missing == {"2025/a": [False], "2025/b": [True]}


# ---------------------------------------------------------------------------
# stages and the worker loop
# ---------------------------------------------------------------------------

class _CountingStage(Stage):
    name = "count"
    version = 1

    def __init__(self) -> None:
        self.seen: list[list[int]] = []

    def run(self, photo_ids, ctx):
        assert ctx.extras["store"] is not None and ctx.extras["job_id"]
        self.seen.append(list(photo_ids))
        return [StageResult(pid, StageStatus.OK, "cpu", 1) for pid in photo_ids]


def test_registered_stages_run_once_per_photo(settings, store, broker):
    _write_raw(settings.media_root / REL_DIR / "_NJS0001.ARW", 400, 300)
    stage = _CountingStage()
    registry = StageRegistry(store.stage_state_store())
    registry.register(stage)
    with IngestAndCacheJobRunner(settings, store, broker, registry,
                                 exif_pool=_FakeExif()) as runner:
        s1 = runner.run_scan_job(store.create_job("scan", None)["id"])
        s2 = runner.run_scan_job(store.create_job("scan", None)["id"])
    (pid,) = [p["id"] for p in store.list_photos()]
    assert stage.seen == [[pid]]
    assert s1["stages"] == {"count": {"ran": 1, "ok": 1, "failed": 0}}
    assert s2["stages"] == {"count": {"ran": 0, "ok": 0, "failed": 0}}
    assert store.stage_state_store().get(pid, "count").status == StageStatus.OK


def test_worker_loop_runs_a_job_from_the_broker(settings, store, broker):
    _write_raw(settings.media_root / REL_DIR / "_NJS0001.ARW", 400, 300)
    job = store.create_job("scan", REL_DIR)
    asyncio.run(broker.enqueue(Job("scan", {"target_dir": REL_DIR}, job_id=job["id"])))
    stray = Job("scan_and_process", {})                    # never recorded by a server
    asyncio.run(broker.enqueue(stray))
    asyncio.run(broker.enqueue(Job("defrag", {})))
    assert run_worker_loop(settings, store, broker, max_jobs=3, poll_timeout_s=0.1) == 3
    assert store.get_job(job["id"])["status"] == "done"
    assert store.get_job(stray.job_id)["status"] == "done"
    assert [j["status"] for j in store.list_jobs()][0] == "failed"
    assert len(store.list_photos()) == 1


def test_worker_loop_stops_when_idle(settings, store, broker):
    assert run_worker_loop(settings, store, broker, poll_timeout_s=0.05,
                           idle_timeout_s=0.1) == 0


# ---------------------------------------------------------------------------
# store: marks, trash bookkeeping, jobs
# ---------------------------------------------------------------------------

def test_store_trash_and_restore_bookkeeping(settings, store, broker):
    day = settings.media_root / REL_DIR
    _write_raw(day / "_NJS0001.ARW", 400, 300)
    (day / "_NJS0001.JPG").write_bytes(_jpeg(64, 48))
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        runner.run_scan_job(store.create_job("scan", None)["id"])
        (pid,) = [p["id"] for p in store.list_photos()]
        jpg, arw = f"{REL_DIR}/_NJS0001.JPG", f"{REL_DIR}/_NJS0001.ARW"

        store.record_trashed_files(pid, [(jpg, f"_trash/{jpg}")])
        photo = store.get_photo(pid)
        assert not photo["has_companion_non_raw"] and not photo["in_trash"]
        assert {f["rel_path"]: f["trash_orig_rel_path"] for f in photo["files"]} == {
            arw: None, f"_trash/{jpg}": jpg}

        # moving the file on disk too: a rescan must not resurrect or re-flag the trashed row
        (settings.media_root / "_trash" / REL_DIR).mkdir(parents=True)
        (day / "_NJS0001.JPG").replace(settings.media_root / "_trash" / jpg)
        assert runner.run_scan_job(store.create_job("scan", None)["id"])["missing_marked"] == 0

        store.record_trashed_files(None, [(arw, f"_trash/{arw}")])
        assert store.get_photo(pid)["in_trash"]
        assert store.list_photos() == [] and len(store.list_photos(include_trashed=True)) == 1
        assert store.list_shoots() == []

        store.record_restored_files([jpg, arw])
        photo = store.get_photo(pid)
        assert not photo["in_trash"] and photo["has_companion_non_raw"]
        assert {f["rel_path"]: f["is_present"] for f in photo["files"]} == {arw: True, jpg: True}


def test_store_marks_validate_and_merge(store):
    with pytest.raises(KeyError):
        store.set_mark(12345, user_stars=3)
    group = LogicalPhotoGroup(shoot="s", rel_dir="s", stem="x")
    group.raw_files.append(ScannedFile("s", "x", "arw", "s/x.ARW", Path("/m/s/x.ARW"),
                                       FileKind.RAW_NATIVE, 10, 1.0))
    pid, plan = store.reconcile_scanned_group(group)
    assert plan.creates_photo and store.get_photo(pid)["user_pick"] == 0
    with pytest.raises(ValueError):
        store.set_mark(pid, user_pick=2)
    with pytest.raises(ValueError):
        store.set_mark(pid, user_stars=6)
    store.set_mark(pid, user_stars=4)
    assert store.set_mark(pid, user_pick=-1)["user_stars"] == 4
    assert (store.get_photo(pid)["user_pick"], store.get_photo(pid)["user_stars"]) == (-1, 4)


def test_store_jobs_status_aliases_and_ordering(store):
    a = store.create_job("scan", None)
    b = store.create_job("scan", "2025")
    assert [j["id"] for j in store.list_jobs()] == [b["id"], a["id"]]
    assert store.list_jobs(limit=1)[0]["id"] == b["id"]
    assert store.get_job("not-a-uuid") is None and store.get_job(str(uuid.uuid4())) is None
    store.update_job_progress(a["id"], status="running", stage_current="scan", total_count=3)
    store.update_job_progress(a["id"], done_count=2)
    store.update_job_progress(a["id"], status="succeeded")
    row = store.get_job(a["id"])
    assert (row["status"], row["stage_current"], row["done_count"], row["total_count"]) == (
        "done", "scan", 2, 3)
    with pytest.raises(ValueError):
        store.update_job_progress(a["id"], status="exploded")


def test_worker_import_does_not_load_torch():
    code = ("import sys, rawselect.worker, rawselect.worker.runner, rawselect.worker.store; "
            "sys.exit(1 if 'torch' in sys.modules else 0)")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         encoding="utf-8", timeout=120)
    assert res.returncode == 0, res.stderr


def test_parallel_ingest_builds_tracks_concurrently_and_isolates_errors(
    settings, store, broker, monkeypatch
):
    """_ingest runs _build_tracks across worker threads when raw_decode_workers > 1 while keeping
    all store writes on the main thread and isolating per-photo errors."""
    import threading

    day = settings.media_root / REL_DIR
    for i in range(6):
        _write_raw(day / f"_NJS00{i:02d}.ARW", 800, 600)
    # One broken file with no embedded preview and corrupt RAW body
    bad = day / "_NJS0099.ARW"
    bad.write_bytes(b"II*\0not-a-raw-file")

    settings = settings.model_copy(update={"raw_decode_workers": 4})
    main_tid = threading.get_ident()
    worker_tids: set[int] = set()
    store_tids: set[int] = set()
    lock = threading.Lock()

    orig_save = store.save_preview_artifacts

    def spy_save(*args, **kwargs):
        store_tids.add(threading.get_ident())
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(store, "save_preview_artifacts", spy_save)

    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        orig_build = runner._build_tracks

        def spy_build(path, exif, *, defer_half):
            with lock:
                worker_tids.add(threading.get_ident())
            return orig_build(path, exif, defer_half=defer_half)

        monkeypatch.setattr(runner, "_build_tracks", spy_build)
        job = store.create_job("scan", REL_DIR)
        summary = runner.run_scan_job(job["id"], REL_DIR, mode="ingest_only")

    assert summary["status"] == "done"
    assert summary["previews_built"] == 6
    assert len(summary["errors"]) == 1
    assert summary["errors"][0]["rel_path"].endswith("_NJS0099.ARW")
    assert store_tids == {main_tid}
    assert any(tid != main_tid for tid in worker_tids)


def test_worker_pools_are_reused_across_cull_jobs_and_shut_down_on_close(
    settings, store, broker, monkeypatch
):
    """The half-decode pool outlives a job, so the thread-local YuNet / FaceLandmarker of each
    of its threads stays warm for the next shoot; runner.close() joins it."""
    import threading
    import time

    from rawselect.imaging import RawCorruptError

    shoots = ("2025-05-17", "2025-05-18")
    for n, shoot in enumerate(shoots):
        for i in range(4):
            _write_raw(settings.media_root / "2025" / shoot / f"_NJS01{i:02d}.ARW", 1616, 1080,
                       seed=10 * n + i)

    def corrupt(_data):
        raise RawCorruptError("synthetic")

    monkeypatch.setattr(runner_mod, "decode_raw_half", corrupt)
    settings = settings.model_copy(update={"raw_decode_workers": 2})
    diag_tids: list[set[int]] = []
    diag_pools, ingest_pools, pool_threads = [], [], []

    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        assert runner.hw_profile.raw_decode_workers == 2
        orig = runner._diagnose_one

        def spy(item, data, yunet, landmarker):
            diag_tids[-1].add(threading.get_ident())
            # a real decode takes a while: without this the first consumer drains all four
            # files before the second is submitted and the pool only grows to 2 in job 2
            time.sleep(0.05)
            return orig(item, data, yunet, landmarker)

        monkeypatch.setattr(runner, "_diagnose_one", spy)
        for shoot in shoots:
            diag_tids.append(set())
            rel = f"2025/{shoot}"
            summary = runner.run_scan_job(store.create_job("scan", rel)["id"], rel)
            assert summary["status"] == "done", summary
            assert summary["previews_built"] == 4
            assert summary["diagnostic"]["ran"] == summary["diagnostic"]["corrupt_raw"] == 4
            diag_pools.append(runner._diag_pool)
            ingest_pools.append(runner._ingest_pool)
            pool_threads.append({t.ident for t in runner._diag_pool._threads})
        pool = runner._diag_pool

    assert diag_pools[0] is not None and diag_pools[0] is diag_pools[1]
    assert ingest_pools[0] is not None and ingest_pools[0] is ingest_pools[1]
    assert pool_threads[0] == pool_threads[1] and len(pool_threads[0]) == 2
    assert diag_tids[0] and diag_tids[1]
    assert diag_tids[0] | diag_tids[1] <= pool_threads[0]          # job 2 ran on job 1's threads
    assert threading.get_ident() not in pool_threads[0]
    assert runner._diag_pool is None and runner._ingest_pool is None
    assert not any(t.is_alive() for t in pool._threads)
    assert not any(t.is_alive() for t in ingest_pools[0]._threads)


def test_worker_loop_releases_idle_pools_and_recreates_on_next_job(
    settings, store, broker, monkeypatch
):
    """After worker_idle_release_s without a job the loop shuts the ingest / half-decode pools
    and the owned ExifTool pool down; the next job creates fresh ones."""
    import threading

    from rawselect.imaging import RawCorruptError

    shoots = ("2025-05-17", "2025-05-18")
    for n, shoot in enumerate(shoots):
        for i in range(2):
            _write_raw(settings.media_root / "2025" / shoot / f"_NJS02{i:02d}.ARW", 800, 600,
                       seed=10 * n + i)

    def corrupt(_data):
        raise RawCorruptError("synthetic")

    monkeypatch.setattr(runner_mod, "decode_raw_half", corrupt)
    monkeypatch.setattr(runner_mod, "ExifToolPool", lambda size: _FakeExif())
    settings = Settings(media_root=settings.media_root, thumbs_dir=settings.thumbs_dir,
                        previews_dir=settings.previews_dir, exiftool_pool_size=1,
                        raw_decode_workers=2, worker_idle_release_s=0.1)

    after_job: list[tuple] = []             # (diag pool, ingest pool, exif pool) after each job
    released_from: list[tuple] = []
    released = threading.Event()
    orig_run_job = IngestAndCacheJobRunner.run_job
    orig_release = IngestAndCacheJobRunner.release_idle_resources

    def spy_run_job(self, job):
        out = orig_run_job(self, job)
        after_job.append((self._diag_pool, self._ingest_pool, self._exif_pool))
        return out

    def spy_release(self):
        before = (self._diag_pool, self._ingest_pool, self._exif_pool)
        ok = orig_release(self)
        if ok:
            assert self._diag_pool is None and self._ingest_pool is None
            assert self._exif_pool is None
            released_from.append(before)
            released.set()
        return ok

    monkeypatch.setattr(IngestAndCacheJobRunner, "run_job", spy_run_job)
    monkeypatch.setattr(IngestAndCacheJobRunner, "release_idle_resources", spy_release)

    def enqueue(shoot: str) -> str:
        rel = f"2025/{shoot}"
        job = store.create_job("scan", rel)
        asyncio.run(broker.enqueue(Job("scan", {"target_dir": rel}, job_id=job["id"])))
        return job["id"]

    job_ids = [enqueue(shoots[0])]
    outcome: dict = {}

    def work():
        try:
            outcome["handled"] = run_worker_loop(settings, store, broker, max_jobs=2,
                                                 poll_timeout_s=0.05)
        except Exception as e:              # surfaced on the test thread below
            outcome["error"] = e

    worker = threading.Thread(target=work, name="test-worker-loop", daemon=True)
    worker.start()
    assert released.wait(timeout=60), outcome.get("error") or "no idle release"
    job_ids.append(enqueue(shoots[1]))
    worker.join(timeout=60)
    assert not worker.is_alive()
    assert "error" not in outcome, outcome.get("error")

    assert outcome["handled"] == 2
    assert [store.get_job(j)["status"] for j in job_ids] == ["done", "done"]
    assert len(after_job) == 2 and len(released_from) == 1
    job1, job2 = after_job
    assert all(p is not None for p in job1) and released_from[0] == job1
    assert all(p is not None for p in job2)
    assert all(new is not old for new, old in zip(job2, job1, strict=True))     # recreated
    assert not any(t.is_alive() for t in job1[0]._threads)
    assert not any(t.is_alive() for t in job1[1]._threads)


def test_release_idle_resources_without_open_pools_keeps_an_injected_exif_pool(
    settings, store, broker
):
    class _ClosingExif(_FakeExif):
        closed = 0

        def close(self) -> None:
            self.closed += 1

    exif = _ClosingExif()
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=exif) as runner:
        assert runner.release_idle_resources() is False
        runner._exif()                              # the injected source, not a new pool
        assert runner.release_idle_resources() is False
        assert runner._exif_pool is exif and exif.closed == 0


def test_capture_wall_time_preserved_across_utc_postgres_and_legacy_raw_tags():
    """H2 regression: PostgreSQL TIMESTAMPTZ normalizes capture_time to UTC in Docker containers;
    capture_wall_time (and exif_meta.raw_tags fallback for legacy pre-0004 rows) must keep the
    camera's original wall-clock digits and UTC offset in photo['capture_time']."""
    import contextlib
    from datetime import UTC, datetime

    from rawselect.worker.store import PHOTO_COLUMNS, _photo_view

    utc_dt = datetime(2025, 5, 17, 6, 3, 22, tzinfo=UTC)
    wall_iso = "2025-05-17T14:03:22+08:00"
    legacy_raw_tags = {
        "ExifIFD:DateTimeOriginal": "2025:05:17 14:03:22",
        "ExifIFD:OffsetTimeOriginal": "+08:00",
    }

    def _base_pg_photo(pid: int, stem: str, capture_wall_time: str | None) -> dict:
        row = {c: None for c in PHOTO_COLUMNS}
        row.update(
            id=pid,
            shoot=SHOOT,
            rel_dir=REL_DIR,
            stem=stem,
            capture_time=utc_dt,
            capture_wall_time=capture_wall_time,
            capture_epoch=utc_dt.timestamp(),
            orient=0,
            status="ingested",
            in_trash=False,
            raw_health="ok",
            preview_pipeline_ver=2,
        )
        return row

    # Direct _photo_view checks: populated capture_wall_time, legacy raw_tags fallback, and
    # fallback to TIMESTAMPTZ ISO when neither exists.
    v_populated = _photo_view(_base_pg_photo(1, "_NJS0001", wall_iso), [], None, None, None)
    assert v_populated["capture_time"] == wall_iso
    assert "capture_wall_time" not in v_populated

    v_legacy = _photo_view(
        _base_pg_photo(2, "_NJS0002", None),
        [],
        None,
        None,
        {"camera_model": "ILCE-7RM3", "raw_tags": legacy_raw_tags},
    )
    assert v_legacy["capture_time"] == wall_iso
    assert v_legacy["exif"] is not None and "raw_tags" not in v_legacy["exif"]

    v_utc_only = _photo_view(_base_pg_photo(3, "_NJS0003", None), [], None, None, None)
    assert v_utc_only["capture_time"] == "2025-05-17T06:03:22+00:00"

    # Simulated PostgresM0Store over a fake UTC connection pool
    photos_table = {
        1: _base_pg_photo(1, "_NJS0001", wall_iso),
        2: _base_pg_photo(2, "_NJS0002", None),
    }
    raw_tags_table = {1: legacy_raw_tags, 2: legacy_raw_tags}
    queries: list[tuple[str, tuple | dict]] = []

    class _FakeCursor:
        def __init__(self):
            self._rows: list[dict] = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def execute(self, sql, params=()):
            flat = " ".join(sql.split())
            queries.append((flat, params))
            self._rows = []
            if flat.startswith("SELECT ") and " FROM photos WHERE id = %s" in flat:
                row = photos_table.get(params[0])
                self._rows = [dict(row)] if row else []
            elif flat.startswith("SELECT ") and " FROM photos p LEFT JOIN cull_results" in flat:
                self._rows = [dict(photos_table[i]) for i in sorted(photos_table)]
            elif "FROM exif_meta WHERE photo_id = ANY(%s)" in flat and "raw_tags" in flat:
                self._rows = [
                    {"photo_id": pid, "raw_tags": raw_tags_table[pid]}
                    for pid in params[0]
                    if pid in raw_tags_table
                ]
            elif "FROM exif_meta WHERE photo_id = ANY(%s)" in flat:
                self._rows = [
                    {"photo_id": pid, "camera_model": "ILCE-7RM3"}
                    for pid in params[0]
                    if pid in photos_table
                ]
            elif flat.startswith("UPDATE photos SET capture_time = %s, capture_wall_time = %s"):
                self.rowcount = 1
            elif flat.startswith("INSERT INTO exif_meta"):
                self.rowcount = 1
            self.rowcount = self.rowcount or len(self._rows)

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return self._rows

    class _FakeConn:
        def cursor(self, **_kw):
            return _FakeCursor()

    class _FakePool:
        @contextlib.contextmanager
        def connection(self):
            yield _FakeConn()

    pg_store = PostgresM0Store(_FakePool())

    # 1. Populated photo: returns wall-clock time and skips querying exif_meta.raw_tags
    p1 = pg_store.get_photo(1)
    assert p1 is not None and p1["capture_time"] == wall_iso
    assert not any("raw_tags" in sql for sql, _ in queries)

    # 2. Legacy pre-0004 photo: queries raw_tags ONLY for missing id [2] and recovers +08:00
    queries.clear()
    both = pg_store.list_photos()
    assert [p["capture_time"] for p in both] == [wall_iso, wall_iso]
    assert all("raw_tags" not in (p["exif"] or {}) for p in both)
    raw_tag_queries = [params for sql, params in queries if "raw_tags" in sql]
    assert raw_tag_queries == [([2],)]

    # 3. PostgresM0Store.save_exif persists capture_wall_time = exif.capture_time_iso
    queries.clear()
    exif = ExtractedExif(
        capture_time_iso="2025-05-17T14:03:22.450000+08:00",
        capture_epoch=1_747_461_802.45,
        orient_flip=6,
        camera_model="ILCE-7RM3",
        raw_tags=legacy_raw_tags,
    )
    pg_store.save_exif(1, exif)
    set_cap = [
        params
        for sql, params in queries
        if sql.startswith("UPDATE photos SET capture_time = %s, capture_wall_time = %s")
    ]
    assert len(set_cap) == 1
    assert set_cap[0][1] == "2025-05-17T14:03:22.450000+08:00"

    # 4. InMemoryM0Store mirrors capture_wall_time cleanly
    mem = InMemoryM0Store()
    arw = ScannedFile(
        rel_dir=REL_DIR,
        stem="_NJS0001",
        ext="arw",
        rel_path=f"{REL_DIR}/_NJS0001.ARW",
        abs_path=Path(f"{REL_DIR}/_NJS0001.ARW"),
        file_kind=FileKind.RAW_NATIVE,
        size_bytes=100,
        mtime_epoch=1_747_461_802.0,
    )
    pid, _ = mem.reconcile_scanned_group(
        LogicalPhotoGroup(shoot=SHOOT, rel_dir=REL_DIR, stem="_NJS0001", raw_files=(arw,))
    )
    mem.save_exif(pid, exif)
    assert mem.get_photo(pid)["capture_time"] == "2025-05-17T14:03:22.450000+08:00"
    assert mem._photos[pid]["capture_wall_time"] == "2025-05-17T14:03:22.450000+08:00"


def test_postgres_record_trashed_files_clears_stale_trash_row_before_update():
    """H3 regression: PostgresM0Store.record_trashed_files deletes any stale trashed row
    occupying `trash` before updating `orig -> trash`, preventing UniqueViolation after _trash/
    is emptied externally on the NAS."""
    import contextlib

    queries: list[tuple[str, tuple | dict]] = []

    class _FakeCursor:
        def __init__(self):
            self._rows: list[dict] = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def execute(self, sql, params=()):
            flat = " ".join(sql.split())
            queries.append((flat, params))
            self._rows = []
            if flat.startswith("DELETE FROM photo_files WHERE rel_path = %(trash)s"):
                self._rows = [{"photo_id": 7}]
            elif flat.startswith("UPDATE photo_files SET rel_path = %(trash)s"):
                self._rows = [{"photo_id": 7}]
            elif flat.startswith("UPDATE photos p SET updated_at = now(), in_trash ="):
                self.rowcount = 1
            self.rowcount = self.rowcount or len(self._rows)

        def fetchall(self):
            return self._rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _FakeConn:
        def cursor(self, **_kw):
            return _FakeCursor()

    class _FakePool:
        @contextlib.contextmanager
        def connection(self):
            yield _FakeConn()

    pg_store = PostgresM0Store(_FakePool())
    orig = f"{REL_DIR}/_NJS0001.ARW"
    trash = f"_trash/{orig}"
    pg_store.record_trashed_files(7, [(orig, trash)])

    assert len(queries) == 3
    del_sql, del_params = queries[0]
    upd_sql, upd_params = queries[1]
    ref_sql, ref_params = queries[2]
    assert del_sql == (
        "DELETE FROM photo_files "
        "WHERE rel_path = %(trash)s AND trash_orig_rel_path IS NOT NULL RETURNING photo_id"
    )
    assert del_params == {"trash": trash}
    assert upd_sql.startswith("UPDATE photo_files SET rel_path = %(trash)s")
    assert upd_params == {"trash": trash, "orig": orig, "pid": 7}
    assert ref_sql.startswith("UPDATE photos p SET updated_at = now(), in_trash =")
    assert ref_params == ([7],)


def test_store_missing_photos_hidden_from_cull_and_search(settings, store, broker):
    """H3 regression: all-missing photos are excluded from active views (list_photos,
    list_shoots, folder_progress_counts, list_cull_frames, search_by_embedding) while
    remaining queryable via get_photo and list_photos(include_missing=True)."""
    a = _write_raw(settings.media_root / REL_DIR / "_NJS0001.ARW", 400, 300, seed=1)
    _write_raw(settings.media_root / REL_DIR / "_NJS0002.ARW", 400, 300, seed=2)
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        runner.run_scan_job(store.create_job("scan", None)["id"], mode="ingest_only")
        by_stem = {p["stem"]: p["id"] for p in store.list_photos()}
        pid1, pid2 = by_stem["_NJS0001"], by_stem["_NJS0002"]
        store.save_embeddings("siglip2_b16", "1", "cpu_cv2", 2,
                              [(pid1, [1.0, 0.0]), (pid2, [0.9, 0.1])])

        a.unlink()
        runner.run_scan_job(store.create_job("scan", REL_DIR)["id"], REL_DIR, mode="ingest_only")

    assert [p["id"] for p in store.list_photos()] == [pid2]
    assert [p["id"] for p in store.list_photos(include_missing=True)] == [pid1, pid2]
    assert store.get_photo(pid1) is not None
    assert [s["photo_count"] for s in store.list_shoots()] == [1]
    assert store.folder_progress_counts() == {REL_DIR: {"indexed_count": 1, "culled_count": 0}}
    assert [f["id"] for f in store.list_cull_frames(SHOOT)] == [pid2]
    assert [h["id"] for h in store.search_by_embedding("siglip2_b16", [1.0, 0.0])] == [pid2]


def test_cross_year_generic_subfolders_get_distinct_shoots(settings, store, broker):
    """M5 regression: generic subfolder names under distinct parent folders keep distinct
    disambiguated shoot names and distinct HDR export paths."""
    _write_raw(settings.media_root / "2024" / "misc" / "_A0001.ARW", 400, 300, seed=1)
    _write_raw(settings.media_root / "2025" / "misc" / "_A0001.ARW", 400, 300, seed=2)
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        runner.run_scan_job(store.create_job("scan", None)["id"], mode="ingest_only")

    shoots = {(s["shoot"], s["photo_count"]) for s in store.list_shoots()}
    assert shoots == {("2024_misc", 1), ("2025_misc", 1)}

    photos = {p["rel_dir"]: p for p in store.list_photos()}
    assert photos["2024/misc"]["shoot"] == "2024_misc"
    assert photos["2025/misc"]["shoot"] == "2025_misc"
    hdr_paths = {rel: runner_mod.hdr_export_relpath(p) for rel, p in photos.items()}
    assert hdr_paths == {
        "2024/misc": "2024_misc/_A0001_hdr.jpg",
        "2025/misc": "2025_misc/_A0001_hdr.jpg",
    }
