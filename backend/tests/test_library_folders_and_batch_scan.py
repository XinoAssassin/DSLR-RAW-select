"""Library folder discovery, shoot-by-shoot batch scan, cancellation, and multi-dir runner."""
from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rawselect.common import PreviewColorSpace, Settings
from rawselect.imaging import DecodedHalf
from rawselect.ingest import (
    OTHER_YEAR,
    ExtractedExif,
    discover_shoot_dirs,
    scan_directory,
)
from rawselect.pipeline import Stage, StageRegistry, StageResult
from rawselect.queue import InMemoryJobBroker, Job, JobStatus
from rawselect.server.app import create_server_app
from rawselect.stages import CullFrameDecision
from rawselect.worker import IngestAndCacheJobRunner, InMemoryM0Store
from rawselect.worker import runner as runner_mod

# the EXIF header fallback reads the synthetic files' fake TIFF header
pytestmark = pytest.mark.filterwarnings("ignore:Truncated File Read:UserWarning")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _jpeg(w: int = 160, h: int = 120, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / w * 255, yy / h * 255, (xx + yy) / (w + h) * 255], axis=-1)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return buf.tobytes()


def _write_raw(path: Path, preview_w: int = 160, preview_h: int = 120, seed: int = 0) -> Path:
    """Minimal TIFF-ish file with an embedded JPEG preview."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"II*\x00" + b"\x00" * 4092 + _jpeg(preview_w, preview_h, seed)
                     + b"\x00" * 4096)
    return path


def _touch(path: Path, data: bytes = b"raw") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class _FakeExif:
    def extract_many(self, paths):
        return [
            ExtractedExif(
                capture_epoch=1_747_450_000.0 + i,
                orient_flip=0,
                colorspace=PreviewColorSpace.SRGB,
                camera_model="ILCE-7RM3",
                iso=100,
                raw_tags={"File:FileName": Path(p).name},
            )
            for i, p in enumerate(paths)
        ]

    def close(self) -> None:
        pass


def _fake_half(source, **kwargs) -> DecodedHalf:
    del source, kwargs
    rgb = np.full((120, 160, 3), 128, dtype=np.uint8)
    rgb[20:100, 30:130] = np.arange(80 * 100 * 3, dtype=np.uint8).reshape(80, 100, 3)
    return DecodedHalf(rgb=rgb, width=160, height=120, diagnostic_source="raw_half")


def _drain_broker_jobs(broker: InMemoryJobBroker) -> list[Job]:
    async def _all() -> list[Job]:
        out: list[Job] = []
        while (j := await broker.dequeue(timeout=0.01)) is not None:
            out.append(j)
        return out

    return asyncio.run(_all())


def _drain_events(sub) -> list:
    async def _all():
        out = []
        while (ev := await sub.get(timeout=0.05)) is not None:
            out.append(ev)
        return out

    return asyncio.run(_all())


def _seed_photo(store: InMemoryM0Store, media_root: Path, rel_path: str, *,
                indexed: bool = False, culled: bool = False) -> int:
    """Create a real file on disk and reconcile it into `store` with optional progress."""
    _touch(media_root / rel_path)
    rel_dir = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
    groups = scan_directory(media_root, rel_dir or None, recursive=False)
    stem = Path(rel_path).stem
    (group,) = [g for g in groups if g.stem == stem]
    pid, _ = store.reconcile_scanned_group(group)
    if indexed or culled:
        store.set_photo_status(pid, "ingested")
    if culled:
        store.save_cull_decisions([
            CullFrameDecision(
                photo_id=pid,
                scene_id="S00",
                scene_category="portrait",
                category_manual=False,
                group_id="G00",
                tier="keep",
                deletable=False,
                stars=4,
                quality_pct=85.0,
                reasons=[],
            )
        ])
    return pid


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    media = tmp_path / "dslr"
    media.mkdir()
    return Settings(
        media_root=media,
        thumbs_dir=tmp_path / "cache" / "thumbs",
        previews_dir=tmp_path / "cache" / "previews",
        exiftool_pool_size=1,
    )


@pytest.fixture
def store() -> InMemoryM0Store:
    return InMemoryM0Store()


@pytest.fixture
def broker() -> InMemoryJobBroker:
    return InMemoryJobBroker()


@pytest.fixture
def client(settings: Settings, store: InMemoryM0Store, broker: InMemoryJobBroker):
    with TestClient(create_server_app(settings, store=store, broker=broker)) as c:
        yield c


# ---------------------------------------------------------------------------
# 1. discover_shoot_dirs
# ---------------------------------------------------------------------------

def test_discover_shoot_dirs_pairing_filtering_and_ordering(tmp_path: Path):
    root = tmp_path / "dslr"
    # 2024 & 2026 nested date folders
    _touch(root / "2024" / "2024-03-01" / "_NJS0001.ARW")
    _touch(root / "2024" / "2024-03-01" / "_NJS0001.DNG")   # paired -> 1 logical stem
    _touch(root / "2024" / "2024-03-01" / "_NJS0001.JPG")   # companion ignored in counts
    _touch(root / "2024" / "2024-03-01" / "_NJS0002.DNG")
    _touch(root / "2024" / "2024-03-01" / "._NJS0003.ARW")  # dot-file skipped
    _touch(root / "2026" / "2026-07-12" / "_NJS0010.ARW")
    _touch(root / "2026" / "2026-01-05" / "_NJS0011.ARW")
    # non-year named folder & year-prefixed folder under named parent
    _touch(root / "Trips" / "Japan" / "_NJS0020.ARW")
    _touch(root / "Trips" / "2025-05-01 Kyoto" / "_NJS0021.ARW")
    # root-level RAW -> OTHER_YEAR ("其他")
    _touch(root / "_ROOT001.ARW")
    # ignored: JPG-only folder, _trash, dot-dir
    _touch(root / "2025" / "jpg-only" / "IMG_0001.JPG")
    _touch(root / "_trash" / "2025" / "2025-01-01" / "_DEL.ARW")
    _touch(root / "2025" / ".hidden" / "_HID.ARW")

    asc = discover_shoot_dirs(root, order="asc")
    assert [d.rel_dir for d in asc] == [
        "2024/2024-03-01",
        "Trips/2025-05-01 Kyoto",
        "2026/2026-01-05",
        "2026/2026-07-12",
        "Trips/Japan",
        "",
    ]
    assert [d.year for d in asc] == ["2024", "2025", "2026", "2026", "Trips", OTHER_YEAR]

    # Paired ARW+DNG counts as 1 logical photo stem, while raw_count & dng_count track files
    d2024 = asc[0]
    assert d2024.file_count == 2
    assert d2024.raw_count == 1
    assert d2024.dng_count == 2
    assert d2024.shoot == "2024-03-01"

    desc = discover_shoot_dirs(root, order="desc")
    assert [d.rel_dir for d in desc] == [
        "2026/2026-07-12",
        "2026/2026-01-05",
        "Trips/2025-05-01 Kyoto",
        "2024/2024-03-01",
        "Trips/Japan",
        "",
    ]

    # Missing target raises NotADirectoryError; invalid order raises ValueError
    with pytest.raises(NotADirectoryError):
        discover_shoot_dirs(root, "does-not-exist")
    with pytest.raises(ValueError):
        discover_shoot_dirs(root, order="newest")


# ---------------------------------------------------------------------------
# 2. non-recursive scan_directory and mark_missing_under
# ---------------------------------------------------------------------------

def test_non_recursive_scan_and_mark_missing_leave_children_untouched(tmp_path: Path):
    root = tmp_path / "dslr"
    _touch(root / "2025" / "PARENT_1.ARW")
    _touch(root / "2025" / "PARENT_2.ARW")
    _touch(root / "2025" / "2025-05-17" / "CHILD_1.ARW")

    non_rec = scan_directory(root, "2025", recursive=False)
    assert [(g.rel_dir, g.stem) for g in non_rec] == [
        ("2025", "PARENT_1"),
        ("2025", "PARENT_2"),
    ]

    full = scan_directory(root, "2025", recursive=True)
    assert len(full) == 3

    store = InMemoryM0Store()
    pids = {}
    for g in full:
        pid, _ = store.reconcile_scanned_group(g)
        pids[g.stem] = pid

    # Non-recursive mark_missing_under on "2025" sees only PARENT_1 -> marks PARENT_2 missing,
    # NEVER touches CHILD_1 under 2025/2025-05-17.
    marked = store.mark_missing_under("2025", {"2025/PARENT_1.ARW"}, recursive=False)
    assert marked == 1
    assert store.get_photo(pids["PARENT_1"])["files"][0]["is_present"] is True
    assert store.get_photo(pids["PARENT_2"])["files"][0]["is_present"] is False
    assert store.get_photo(pids["CHILD_1"])["files"][0]["is_present"] is True

    # Recursive mark_missing_under DOES mark CHILD_1 when omitted.
    marked_rec = store.mark_missing_under("2025", {"2025/PARENT_1.ARW"}, recursive=True)
    assert marked_rec == 1
    assert store.get_photo(pids["CHILD_1"])["files"][0]["is_present"] is False


# ---------------------------------------------------------------------------
# 3. GET /api/v1/library/folders
# ---------------------------------------------------------------------------

def test_library_folders_grouping_statuses_jobs_sorting_and_errors(
    client: TestClient, settings: Settings, store: InMemoryM0Store
):
    media = settings.media_root
    # 2026/2026-07-12: 2 files, both culled -> "culled"
    _seed_photo(store, media, "2026/2026-07-12/A1.DNG", indexed=True, culled=True)
    _seed_photo(store, media, "2026/2026-07-12/A2.DNG", indexed=True, culled=True)

    # 2026/2026-06-01: 2 files, both indexed, 1 culled -> "indexed"
    _seed_photo(store, media, "2026/2026-06-01/B1.ARW", indexed=True, culled=True)
    _seed_photo(store, media, "2026/2026-06-01/B2.ARW", indexed=True, culled=False)

    # 2025/2025-05-17: 2 files, 1 indexed -> "partial"
    _seed_photo(store, media, "2025/2025-05-17/C1.ARW", indexed=True, culled=False)
    _touch(media / "2025/2025-05-17/C2.ARW")

    # 2024/2024-01-01: 1 file, untouched -> "new"
    _touch(media / "2024/2024-01-01/D1.ARW")

    # Non-year folder
    _touch(media / "Trips/Japan/E1.ARW")

    # Active scan jobs: running takes precedence over queued on 2025/2025-05-17;
    # queued on 2024/2024-01-01; done job on 2026/2026-07-12 ignored.
    j_q1 = store.create_job("scan", "2025/2025-05-17", mode="cull")
    j_r1 = store.create_job("scan", "2025/2025-05-17", mode="cull")
    store.update_job_progress(j_r1["id"], status="running")
    store.create_job("scan", "2024/2024-01-01", mode="cull")
    j_done = store.create_job("scan", "2026/2026-07-12", mode="cull")
    store.update_job_progress(j_done["id"], status="done")
    assert j_q1["status"] == "queued"

    # Default order is desc
    r = client.get("/api/v1/library/folders")
    assert r.status_code == 200
    body = r.json()
    assert body["target_dir"] is None
    assert body["order"] == "desc"
    assert body["total_folders"] == 5
    assert body["total_files"] == 8
    assert body["pending_folders"] == 4
    assert [y["year"] for y in body["years"]] == ["2026", "2025", "2024", "Trips"]

    y2026 = body["years"][0]
    assert y2026["folder_count"] == 2
    assert y2026["file_count"] == 4
    assert y2026["pending_count"] == 1
    assert [f["rel_dir"] for f in y2026["folders"]] == ["2026/2026-07-12", "2026/2026-06-01"]

    by_rel = {f["rel_dir"]: f for y in body["years"] for f in y["folders"]}
    assert by_rel["2026/2026-07-12"]["status"] == "culled"
    assert by_rel["2026/2026-07-12"]["active_job_status"] is None
    assert by_rel["2026/2026-06-01"]["status"] == "indexed"
    assert by_rel["2025/2025-05-17"]["status"] == "partial"
    assert by_rel["2025/2025-05-17"]["active_job_status"] == "running"
    assert by_rel["2024/2024-01-01"]["status"] == "new"
    assert by_rel["2024/2024-01-01"]["active_job_status"] == "queued"
    assert by_rel["Trips/Japan"]["status"] == "new"

    # asc ordering reverses numeric years and folders within each year, non-year still last
    r_asc = client.get("/api/v1/library/folders", params={"order": "asc"})
    assert r_asc.status_code == 200
    asc_body = r_asc.json()
    assert [y["year"] for y in asc_body["years"]] == ["2024", "2025", "2026", "Trips"]
    assert [f["rel_dir"] for f in asc_body["years"][2]["folders"]] == [
        "2026/2026-06-01",
        "2026/2026-07-12",
    ]

    # Scoped to a single year
    r_2026 = client.get("/api/v1/library/folders", params={"target_dir": "2026"})
    assert r_2026.status_code == 200
    assert r_2026.json()["target_dir"] == "2026"
    assert r_2026.json()["total_folders"] == 2

    # Errors: 404 on missing dir, 400 on _trash and path traversal
    assert client.get("/api/v1/library/folders", params={"target_dir": "2099"}).status_code == 404
    assert client.get("/api/v1/library/folders", params={"target_dir": "_trash"}).status_code == 400
    assert client.get("/api/v1/library/folders", params={"target_dir": "../etc"}).status_code == 400


# ---------------------------------------------------------------------------
# 4. POST /api/v1/jobs/scan (split_by_shoot + legacy behavior)
# ---------------------------------------------------------------------------

def test_batch_scan_fanout_ordering_skip_done_and_retry(
    client: TestClient, settings: Settings, store: InMemoryM0Store, broker: InMemoryJobBroker
):
    media = settings.media_root
    _seed_photo(store, media, "2024/2024-01-01/A1.ARW", indexed=True, culled=True)   # culled
    _seed_photo(store, media, "2024/2024-02-02/B1.ARW", indexed=True, culled=False)  # indexed
    _touch(media / "2024/2024-03-03/C1.ARW")                                         # new
    _touch(media / "2024/2024-04-04/D1.ARW")                                         # new (active)

    # Mark 2024-04-04 as already running
    j_run = store.create_job("scan", "2024/2024-04-04", mode="cull")
    store.update_job_progress(j_run["id"], status="running")

    # 1) cull mode + skip_done=True, order=asc: skips culled (01-01) and running (04-04);
    # queues indexed (02-02) and new (03-03) in asc order.
    r = client.post("/api/v1/jobs/scan", json={
        "target_dir": "2024",
        "mode": "cull",
        "split_by_shoot": True,
        "order": "asc",
        "skip_done": True,
    })
    assert r.status_code == 202
    data = r.json()
    assert data["status"] == "queued"
    assert data["split_by_shoot"] is True
    assert data["order"] == "asc"
    assert data["queued_count"] == 2
    assert data["skipped_count"] == 2
    assert data["dirs"] == ["2024/2024-02-02", "2024/2024-03-03"]
    assert data["job_id"] == data["job_ids"][0]
    assert len(data["job_ids"]) == 2

    queued_jobs = _drain_broker_jobs(broker)
    assert [j.params["target_dir"] for j in queued_jobs] == [
        "2024/2024-02-02",
        "2024/2024-03-03",
    ]
    assert all(j.params["recursive"] is True for j in queued_jobs)

    # 2) Re-submitting while those two are still queued skips ALL 4 folders -> status="skipped"
    r_again = client.post("/api/v1/jobs/scan", json={
        "target_dir": "2024",
        "mode": "cull",
        "split_by_shoot": True,
        "skip_done": True,
    })
    assert r_again.status_code == 202
    again = r_again.json()
    assert again["status"] == "skipped"
    assert again["job_id"] is None
    assert again["job_ids"] == []
    assert again["queued_count"] == 0
    assert again["skipped_count"] == 4
    assert again["dirs"] == []

    # Cancel queued jobs before next scenario
    store.cancel_queued_jobs()

    # 3) ingest_only mode + skip_done=True, order=desc:
    # skips culled (01-01), indexed (02-02), and running (04-04); only queues new (03-03)!
    r_ing = client.post("/api/v1/jobs/scan", json={
        "target_dir": "2024",
        "mode": "ingest_only",
        "split_by_shoot": True,
        "order": "desc",
        "skip_done": True,
    })
    assert r_ing.status_code == 202
    ing = r_ing.json()
    assert ing["dirs"] == ["2024/2024-03-03"]
    assert ing["queued_count"] == 1
    assert ing["skipped_count"] == 3
    _drain_broker_jobs(broker)
    store.cancel_queued_jobs()

    # 4) retry_failed=True does NOT skip done folders, respects desc order
    r_retry = client.post("/api/v1/jobs/scan", json={
        "target_dir": "2024",
        "mode": "cull",
        "split_by_shoot": True,
        "order": "desc",
        "skip_done": True,
        "retry_failed": True,
    })
    assert r_retry.status_code == 202
    retry = r_retry.json()
    assert retry["queued_count"] == 4
    assert retry["skipped_count"] == 0
    assert retry["dirs"] == [
        "2024/2024-04-04",
        "2024/2024-03-03",
        "2024/2024-02-02",
        "2024/2024-01-01",
    ]
    _drain_broker_jobs(broker)

    # 5) Legacy split_by_shoot=False keeps exact legacy response keys
    r_legacy = client.post("/api/v1/jobs/scan", json={"target_dir": "2024", "mode": "ingest_only"})
    assert r_legacy.status_code == 202
    legacy = r_legacy.json()
    assert set(legacy.keys()) == {"job_id", "status", "target_dir", "retry_failed", "mode"}
    assert legacy["status"] == "queued"
    assert legacy["target_dir"] == "2024"
    assert legacy["mode"] == "ingest_only"

    # 6) Errors on split_by_shoot=True
    assert client.post("/api/v1/jobs/scan", json={
        "target_dir": "missing-dir", "split_by_shoot": True,
    }).status_code == 404
    assert client.post("/api/v1/jobs/scan", json={
        "target_dir": "_trash", "split_by_shoot": True,
    }).status_code == 400


def test_batch_scan_nested_parent_child_uses_non_recursive_and_no_double_scan(
    client: TestClient, settings: Settings, store: InMemoryM0Store, broker: InMemoryJobBroker
):
    media = settings.media_root
    _write_raw(media / "2025" / "PARENT_1.ARW", seed=1)
    _write_raw(media / "2025" / "2025-05-17" / "CHILD_1.ARW", seed=2)

    r = client.post("/api/v1/jobs/scan", json={
        "target_dir": "2025",
        "mode": "ingest_only",
        "split_by_shoot": True,
        "order": "asc",
    })
    assert r.status_code == 202
    assert r.json()["dirs"] == ["2025", "2025/2025-05-17"]

    jobs = _drain_broker_jobs(broker)
    assert len(jobs) == 2
    assert jobs[0].params["target_dir"] == "2025"
    assert jobs[0].params["recursive"] is False
    assert jobs[1].params["target_dir"] == "2025/2025-05-17"
    assert jobs[1].params["recursive"] is True

    # Run child first, then parent (non-recursive) -> parent must NOT scan child or mark it missing
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        s_child = runner.run_job(jobs[1])
        s_parent = runner.run_job(jobs[0])

    assert s_child["status"] == "done" and s_child["groups"] == 1
    assert s_parent["status"] == "done" and s_parent["groups"] == 1
    assert s_parent["missing_marked"] == 0
    photos = store.list_photos()
    assert len(photos) == 2
    assert all(p["files"][0]["is_present"] for p in photos)


# ---------------------------------------------------------------------------
# 5. Job cancellation endpoints & worker skipping cancelled jobs
# ---------------------------------------------------------------------------

def test_cancel_single_and_bulk_and_worker_skips_cancelled(
    client: TestClient, settings: Settings, store: InMemoryM0Store, broker: InMemoryJobBroker
):
    media = settings.media_root
    _write_raw(media / "2025/2025-01-01/A1.ARW", seed=1)
    _write_raw(media / "2025/2025-01-02/B1.ARW", seed=2)
    _write_raw(media / "2025/2025-01-03/C1.ARW", seed=3)

    # Subscribe to verify CANCELLED events are published
    sub = asyncio.run(broker.subscribe())

    # Enqueue 3 jobs via batch scan
    r = client.post("/api/v1/jobs/scan", json={
        "target_dir": "2025", "mode": "ingest_only", "split_by_shoot": True, "order": "asc",
    })
    assert r.status_code == 202
    j1, j2, j3 = r.json()["job_ids"]

    # Cancel j1 individually -> 200
    rc = client.post(f"/api/v1/jobs/{j1}/cancel")
    assert rc.status_code == 200
    assert rc.json()["id"] == j1
    assert rc.json()["status"] == "cancelled"
    assert rc.json()["finished_at"] is not None

    # Cancelling j1 again -> 409 (already cancelled)
    assert client.post(f"/api/v1/jobs/{j1}/cancel").status_code == 409

    # Mark j2 running -> 409 on cancel
    store.update_job_progress(j2, status="running")
    assert client.post(f"/api/v1/jobs/{j2}/cancel").status_code == 409

    # Missing job -> 404 (valid UUID and non-UUID)
    assert client.post(f"/api/v1/jobs/{uuid.uuid4()}/cancel").status_code == 404
    assert client.post("/api/v1/jobs/not-a-uuid/cancel").status_code == 404

    # Bulk cancel-queued -> cancels only j3 (j1 is cancelled, j2 is running)
    rb = client.post("/api/v1/jobs/cancel-queued")
    assert rb.status_code == 200
    assert rb.json() == {"cancelled_count": 1, "job_ids": [j3]}
    assert store.get_job(j2)["status"] == "running"
    assert store.get_job(j3)["status"] == "cancelled"

    # Verify CANCELLED events were published for j1 and j3
    events = _drain_events(sub)
    asyncio.run(sub.close())
    cancelled_event_ids = [ev.job_id for ev in events if ev.status == JobStatus.CANCELLED]
    assert cancelled_event_ids == [j1, j3]

    # Worker dequeues j1 (cancelled) -> skips cleanly without indexing A1.ARW
    dequeued = _drain_broker_jobs(broker)
    assert [j.job_id for j in dequeued] == [j1, j2, j3]
    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        res1 = runner.run_job(dequeued[0])
        res3 = runner.run_job(dequeued[2])
    assert res1 == {"job_id": j1, "status": "cancelled"}
    assert res3 == {"job_id": j3, "status": "cancelled"}
    assert store.list_photos() == []


# ---------------------------------------------------------------------------
# 6. Multi-folder run_scan_job runs shoot-by-shoot
# ---------------------------------------------------------------------------

def test_multi_folder_scan_runs_shoot_by_shoot(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    store: InMemoryM0Store,
    broker: InMemoryJobBroker,
):
    media = settings.media_root
    _write_raw(media / "2025/2025-01-01/S1_001.ARW", seed=10)
    _write_raw(media / "2025/2025-01-01/S1_002.ARW", seed=11)
    _write_raw(media / "2025/2025-01-02/S2_001.ARW", seed=20)

    monkeypatch.setattr(runner_mod, "decode_raw_half", _fake_half)

    stage_seen: list[list[int]] = []

    class _RecorderStage(Stage):
        name = "record_all"
        version = "1"

        def run(self, photo_ids, ctx):
            del ctx
            stage_seen.append(list(photo_ids))
            return [StageResult(photo_id=pid, status="ok") for pid in photo_ids]

    registry = StageRegistry(store.stage_state_store())
    registry.register(_RecorderStage())

    sub = asyncio.run(broker.subscribe())
    trace: list[tuple[str, list[str]]] = []

    with IngestAndCacheJobRunner(
        settings, store, broker, stage_registry=registry, exif_pool=_FakeExif()
    ) as runner:
        orig_ingest = runner._ingest
        orig_cull = runner._cull_pass

        def wrapped_ingest(groups, summary, progress):
            trace.append(("ingest", sorted({g.rel_dir for g in groups})))
            return orig_ingest(groups, summary, progress)

        def wrapped_cull(shoots, summary, progress):
            trace.append(("cull", list(shoots)))
            return orig_cull(shoots, summary, progress)

        monkeypatch.setattr(runner, "_ingest", wrapped_ingest)
        monkeypatch.setattr(runner, "_cull_pass", wrapped_cull)

        job = store.create_job("scan", "2025", mode="cull")
        summary = runner.run_scan_job(job["id"], "2025", mode="cull")

    events = _drain_events(sub)
    asyncio.run(sub.close())

    assert summary["status"] == "done"
    assert summary["groups"] == 3
    assert set(summary["cull"].keys()) == {"2025-01-01", "2025-01-02"}

    # Shoot 1 must finish _cull_pass BEFORE Shoot 2 starts _ingest!
    assert trace == [
        ("ingest", ["2025/2025-01-01"]),
        ("cull", ["2025-01-01"]),
        ("ingest", ["2025/2025-01-02"]),
        ("cull", ["2025-01-02"]),
    ]

    # Registered stages run once at the end over all 3 photos across both shoots
    assert len(stage_seen) == 1
    assert len(stage_seen[0]) == 3

    # Progress messages include shoot context '[1/2] 2025/2025-01-01' and '[2/2] 2025/2025-01-02'
    messages = [ev.message for ev in events if ev.message]
    assert any("[1/2] 2025/2025-01-01" in m for m in messages)
    assert any("[2/2] 2025/2025-01-02" in m for m in messages)


def test_list_jobs_surfaces_running_and_queued_ahead_of_history_for_large_batches(
    client: TestClient, settings: Settings, store: InMemoryM0Store, broker: InMemoryJobBroker
):
    media = settings.media_root
    for i in range(1, 46):
        _touch(media / "2025" / f"shoot-{i:02d}" / f"IMG_{i:04d}.ARW")

    r = client.post("/api/v1/jobs/scan", json={
        "target_dir": "2025",
        "mode": "ingest_only",
        "split_by_shoot": True,
        "order": "asc",
    })
    assert r.status_code == 202
    job_ids = r.json()["job_ids"]
    assert len(job_ids) == 45
    _drain_broker_jobs(broker)

    def both_views() -> tuple[list[dict], list[dict]]:
        return (
            store.list_jobs(limit=30),
            client.get("/api/v1/jobs", params={"limit": 30}).json(),
        )

    # Oldest job (#1) starts running while #2..#45 remain queued
    store.update_job_progress(job_ids[0], status="running")
    for fetched in both_views():
        assert len(fetched) == 30
        assert fetched[0]["id"] == job_ids[0]
        assert fetched[0]["status"] == "running"
        assert all(j["status"] == "queued" for j in fetched[1:])

    # #1 finishes done and #2 starts running
    store.update_job_progress(job_ids[0], status="done")
    store.update_job_progress(job_ids[1], status="running")
    for fetched in both_views():
        assert len(fetched) == 30
        assert fetched[0]["id"] == job_ids[1]
        assert fetched[0]["status"] == "running"
        assert all(j["status"] == "queued" for j in fetched[1:])
        assert job_ids[0] not in [j["id"] for j in fetched]

    # Even when newer jobs become terminal (done/cancelled/failed), queued jobs still come first
    store.cancel_job(job_ids[20])
    store.update_job_progress(job_ids[21], status="failed", error="synthetic")
    for jid in job_ids[22:]:
        store.update_job_progress(jid, status="done")

    for fetched in both_views():
        assert len(fetched) == 30
        assert fetched[0]["id"] == job_ids[1]
        assert fetched[0]["status"] == "running"
        queued_slice = fetched[1:19]
        assert [j["id"] for j in queued_slice] == list(reversed(job_ids[2:20]))
        assert all(j["status"] == "queued" for j in queued_slice)
        terminal_slice = fetched[19:]
        assert all(j["status"] in ("done", "cancelled", "failed") for j in terminal_slice)
        assert [j["id"] for j in terminal_slice] == list(reversed(job_ids[34:45]))


def test_cancelled_job_cannot_be_resurrected_by_toctou_start(
    settings: Settings, store: InMemoryM0Store, broker: InMemoryJobBroker
):
    """If cancel_job wins right before run_scan_job tries to transition queued -> running,
    update_job_progress refuses to overwrite 'cancelled' and run_scan_job exits cleanly."""
    _write_raw(settings.media_root / "2025/2025-05-17/A1.ARW", seed=1)
    job = store.create_job("scan", "2025/2025-05-17", mode="ingest_only")
    store.cancel_job(job["id"])
    assert store.update_job_progress(job["id"], status="running") is False
    assert store.get_job(job["id"])["status"] == "cancelled"

    with IngestAndCacheJobRunner(settings, store, broker, exif_pool=_FakeExif()) as runner:
        summary = runner.run_scan_job(job["id"], "2025/2025-05-17", mode="ingest_only")
    assert summary["status"] == "cancelled"
    assert store.get_job(job["id"])["status"] == "cancelled"
    assert store.list_photos() == []
