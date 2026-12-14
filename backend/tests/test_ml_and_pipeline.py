"""Tests for rawselect.queue, rawselect.pipeline and rawselect.ml_service.

GPU tests run when CUDA is available (RTX 5080 on the workstation) and skip otherwise; the
Valkey test runs only when a server answers at RAWSELECT_VALKEY_URL."""
from __future__ import annotations

import asyncio
import gc
import os
import threading
import weakref
from collections.abc import Sequence

import cv2
import numpy as np
import pytest
import torch

from rawselect.common import Settings, StageStatus
from rawselect.ml_service import (
    BACKEND_CPU,
    BACKEND_NVJPEG,
    GpuModelManager,
    InferContext,
    InferenceHandler,
    JpegDecodeError,
    MlServiceClient,
    MlServiceError,
    cap_long_side_for_iqa,
    create_ml_app,
    decode_jpegs_gpu,
    lanczos4_resize_gpu,
    probe_compute_environment,
    register_inference_handler,
    unregister_inference_handler,
)
from rawselect.pipeline import (
    Stage,
    StageContext,
    StageDependencyError,
    StageRegistry,
    StageResult,
)
from rawselect.queue import (
    InMemoryJobBroker,
    Job,
    JobBroker,
    JobEvent,
    JobStatus,
    ValkeyJobBroker,
)

HAS_CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda)]


def _test_image(h: int, w: int, seed: int = 0) -> np.ndarray:
    """RGB uint8 with smooth gradients, hard edges and noise: exercises ringing and rounding."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / w * 255, yy / h * 255, (xx + yy) / (w + h) * 255], axis=-1)
    img[h // 4: h // 2, w // 3: w // 2] = (250, 10, 40)
    img[(yy.astype(int) // 16 + xx.astype(int) // 16) % 2 == 0, 1] *= 0.5
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


# ===========================================================================
# queue
# ===========================================================================

async def test_inmemory_broker_is_a_job_broker_and_fifo():
    broker = InMemoryJobBroker()
    assert isinstance(broker, JobBroker)
    a = Job("scan_and_process", {"target_dir": "2026/2026-12-06", "retry_failed": False})
    b = Job("scan_and_process", {"target_dir": "2025/2025-05-17"})
    assert await broker.enqueue(a) == a.job_id
    await broker.enqueue(b)
    assert await broker.queue_length() == 2
    got_a = await broker.dequeue(timeout=0.1)
    got_b = await broker.dequeue(timeout=0.1)
    assert (got_a, got_b) == (a, b)
    assert got_a is not a                   # a copy, as if it crossed the wire
    assert await broker.dequeue(timeout=0.05) is None
    await broker.close()


async def test_inmemory_dequeue_waits_for_a_later_enqueue():
    broker = InMemoryJobBroker()
    waiter = asyncio.create_task(broker.dequeue(timeout=2.0))
    await asyncio.sleep(0.02)
    assert not waiter.done()
    job = Job("scan_and_process")
    await broker.enqueue(job)
    assert await asyncio.wait_for(waiter, 1.0) == job


async def test_inmemory_enqueue_from_another_thread_wakes_the_loop():
    broker = InMemoryJobBroker()
    job = Job("scan_and_process", {"target_dir": "中文/目录"})
    t = threading.Timer(0.05, lambda: asyncio.run(broker.enqueue(job)))
    t.start()
    got = await broker.dequeue(timeout=2.0)
    t.join()
    assert got == job and got.params["target_dir"] == "中文/目录"


async def test_inmemory_each_job_goes_to_exactly_one_consumer():
    broker = InMemoryJobBroker()
    consumers = [asyncio.create_task(broker.dequeue(timeout=0.5)) for _ in range(4)]
    await asyncio.sleep(0.01)
    jobs = [Job("j", {"i": i}) for i in range(3)]
    for j in jobs:
        await broker.enqueue(j)
    got = await asyncio.gather(*consumers)
    assert sorted(g.params["i"] for g in got if g is not None) == [0, 1, 2]
    assert sum(g is None for g in got) == 1


async def test_inmemory_progress_events_reach_every_subscriber():
    broker = InMemoryJobBroker()
    early = await broker.subscribe()
    await broker.publish(JobEvent("j1", JobStatus.QUEUED))
    late = await broker.subscribe()           # pub/sub: no replay of earlier events
    events = [JobEvent("j1", JobStatus.RUNNING, "embed", d, 3, f"{d}/3") for d in range(1, 4)]
    for ev in events:
        await broker.publish(ev)
    await broker.publish(JobEvent("j1", JobStatus.SUCCEEDED, None, 3, 3, "完成"))

    assert (await early.get(0.1)).status == JobStatus.QUEUED
    for sub in (early, late):
        got = [await sub.get(0.1) for _ in range(4)]
        assert got[:3] == events
        assert got[3].status == JobStatus.SUCCEEDED and got[3].message == "完成"
        assert await sub.get(0.02) is None

    await late.close()
    await broker.publish(JobEvent("j2", JobStatus.QUEUED))
    assert await late.get(0.02) is None
    assert (await early.get(0.1)).job_id == "j2"
    await early.close()


async def test_inmemory_subscription_iterates_until_close():
    broker = InMemoryJobBroker()
    received: list[JobEvent] = []

    async def listen():
        async with await broker.subscribe() as sub:
            async for ev in sub:
                received.append(ev)
                if ev.status in (JobStatus.SUCCEEDED, JobStatus.FAILED):
                    return

    task = asyncio.create_task(listen())
    await asyncio.sleep(0.01)
    await broker.publish(JobEvent("j", JobStatus.RUNNING, "scan", 1, 2))
    await broker.publish(JobEvent("j", JobStatus.FAILED, "scan", 1, 2, "boom"))
    await asyncio.wait_for(task, 1.0)
    assert [e.status for e in received] == [JobStatus.RUNNING, JobStatus.FAILED]


def test_job_and_event_json_round_trip():
    job = Job("scan_and_process", {"dirs": ["2026/2026-12-06"], "retry_failed": True})
    assert Job.from_json(job.to_json()) == job
    ev = JobEvent("x", JobStatus.RUNNING, "faces", 5, 9, "人脸")
    assert JobEvent.from_json(ev.to_json()) == ev
    assert ev.to_dict() == {"job_id": "x", "status": "running", "stage": "faces",
                            "done": 5, "total": 9, "message": "人脸"}
    assert "人脸" in ev.to_json()            # ensure_ascii=False: readable in valkey-cli


async def test_valkey_broker_round_trip():
    url = os.environ.get("RAWSELECT_VALKEY_URL", "redis://localhost:6379/15")
    broker = ValkeyJobBroker(url)
    try:
        await asyncio.wait_for(broker.ping(), 0.5)
    except Exception:
        await broker.close()
        pytest.skip(f"no Valkey at {url}")
    queue_key = f"rawselect:test:{os.getpid()}:queue"
    channel = f"rawselect:test:{os.getpid()}:events"
    broker = ValkeyJobBroker(url, queue_key=queue_key, events_channel=channel)
    try:
        sub = await broker.subscribe()
        job = Job("scan_and_process", {"target_dir": "2026/2026-12-06"})
        await broker.enqueue(job)
        assert await broker.queue_length() == 1
        assert await broker.dequeue(timeout=1) == job
        assert await broker.dequeue(timeout=0) is None
        ev = JobEvent(job.job_id, JobStatus.RUNNING, "scan", 1, 10, "扫描")
        await broker.publish(ev)
        assert await sub.get(2.0) == ev
        await sub.close()
    finally:
        await broker.close()


# ===========================================================================
# pipeline
# ===========================================================================

class _FakeStage(Stage):
    def __init__(self, name: str, requires: Sequence[str] = (), version: int = 1,
                 fail_ids: Sequence[int] = (), raise_exc: bool = False, skip_ids=()) -> None:
        self.name = name
        self.requires_stages = tuple(requires)
        self.version = version
        self.fail_ids = set(fail_ids)
        self.raise_exc = raise_exc
        self.skip_ids = set(skip_ids)
        self.calls: list[list[int]] = []

    def run(self, photo_ids, ctx):
        self.calls.append(list(photo_ids))
        if self.raise_exc:
            raise RuntimeError("model exploded")
        return [StageResult(pid, StageStatus.FAILED if pid in self.fail_ids else StageStatus.OK,
                            "cpu", 3, {"v": pid}, "bad" if pid in self.fail_ids else None)
                for pid in photo_ids if pid not in self.skip_ids]


def _names(stages):
    return [s.name for s in stages]


def test_registry_orders_by_dependencies_stably():
    reg = StageRegistry()
    reg.register(_FakeStage("cull", ["faces", "embed", "blur"]))
    reg.register(_FakeStage("embed", ["preview"]))
    reg.register(_FakeStage("faces", ["preview"]))
    reg.register(_FakeStage("preview", ["scan"]))
    reg.register(_FakeStage("blur", ["preview"]))
    reg.register(_FakeStage("scan"))
    order = _names(reg.ordered_stages())
    assert order == ["scan", "preview", "embed", "faces", "blur", "cull"]
    for s in reg.ordered_stages():
        assert all(order.index(r) < order.index(s.name) for r in s.requires_stages)
    assert reg.get("blur").name == "blur" and "blur" in reg and len(reg) == 6
    with pytest.raises(KeyError):
        reg.get("nope")


def test_registry_rejects_missing_cyclic_and_duplicate_dependencies():
    reg = StageRegistry()
    reg.register(_FakeStage("embed", ["preview"]))
    with pytest.raises(StageDependencyError, match="unregistered"):
        reg.ordered_stages()

    reg = StageRegistry()
    reg.register(_FakeStage("a", ["c"]))
    reg.register(_FakeStage("b", ["a"]))
    reg.register(_FakeStage("c", ["b"]))
    reg.register(_FakeStage("free"))
    with pytest.raises(StageDependencyError, match="cycle") as ei:
        reg.validate()
    assert "'a'" in str(ei.value) and "free" not in str(ei.value)

    with pytest.raises(StageDependencyError, match="itself"):
        StageRegistry().register(_FakeStage("loop", ["loop"]))
    reg = StageRegistry()
    reg.register(_FakeStage("x"))
    with pytest.raises(ValueError, match="already"):
        reg.register(_FakeStage("x"))


def test_failed_photos_are_skipped_unless_retry_failed():
    reg = StageRegistry()
    blur = reg.register(_FakeStage("blur", fail_ids=[2]))
    ctx = StageContext()
    res = reg.run_stage("blur", [1, 2, 3], ctx)
    assert {r.photo_id: r.status for r in res} == {1: "ok", 2: "failed", 3: "ok"}
    st = reg.state_store.get(2, "blur")
    assert st.status == StageStatus.FAILED and st.error == "bad" and st.version == 1

    assert reg.run_stage("blur", [1, 2, 3, 4], ctx)[0].photo_id == 4   # incremental: only new
    assert blur.calls[-1] == [4]
    assert reg.pending_photo_ids("blur", [1, 2, 3, 4]) == []
    assert reg.pending_photo_ids("blur", [1, 2, 3, 4], retry_failed=True) == [2]

    blur.fail_ids.clear()
    res = reg.run_stage("blur", [1, 2, 3, 4], ctx, retry_failed=True)
    assert [(r.photo_id, r.status) for r in res] == [(2, StageStatus.OK)]
    assert reg.state_store.get(2, "blur").error is None


def test_version_bump_reruns_and_dependents_wait_for_ok():
    reg = StageRegistry()
    reg.register(_FakeStage("preview", fail_ids=[2]))
    embed = reg.register(_FakeStage("embed", ["preview"]))
    out = reg.run_all([1, 2, 3], StageContext())
    assert embed.calls == [[1, 3]]                       # photo 2 has no preview to embed
    assert [r.photo_id for r in out["embed"]] == [1, 3]

    reg2 = StageRegistry(reg.state_store)                # same states, embed bumped to v2
    reg2.register(_FakeStage("preview"))
    embed2 = reg2.register(_FakeStage("embed", ["preview"], version=2))
    assert reg2.pending_photo_ids("embed", [1, 2, 3]) == [1, 3]
    reg2.run_all([1, 2, 3], StageContext(), retry_failed=True)
    assert embed2.calls == [[1, 2, 3]]                   # preview retried, then all embedded
    assert reg2.state_store.get(1, "embed").version == 2


def test_stage_exception_and_missing_results_are_recorded_as_failed():
    reg = StageRegistry()
    reg.register(_FakeStage("boom", raise_exc=True))
    res = reg.run_stage("boom", [7, 8], StageContext())
    assert [r.status for r in res] == [StageStatus.FAILED] * 2
    assert "model exploded" in reg.state_store.get(7, "boom").error
    assert reg.pending_photo_ids("boom", [7, 8]) == []

    reg.register(_FakeStage("partial", skip_ids=[5]))
    res = {r.photo_id: r for r in reg.run_stage("partial", [4, 5], StageContext())}
    assert res[4].status == StageStatus.OK
    assert res[5].status == StageStatus.FAILED and "no result" in res[5].error


# ===========================================================================
# GpuModelManager
# ===========================================================================

class _Model:
    def __init__(self, key: str, device: str, mib: int = 0) -> None:
        self.key, self.device = key, device
        self.weights = torch.zeros(mib * 2**18, device=device) if mib else None


def test_manager_keeps_one_model_resident_and_frees_it_before_loading_the_next(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
    mgr = GpuModelManager(device="cpu")
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512,expandable_segments:True"
    refs: dict[str, weakref.ref] = {}
    seen_at_load: list[tuple[str, str | None, bool]] = []

    def loader(key):
        def load(device):
            prev_alive = any(r() is not None for r in refs.values())
            seen_at_load.append((key, mgr.active_model, prev_alive))
            m = _Model(key, device)
            refs[key] = weakref.ref(m)
            return m
        return load

    a = mgr.acquire("blur", loader("blur"))
    assert mgr.acquire("blur", loader("blur")) is a          # resident: no reload
    assert mgr.status()["active_model"] == "blur" and mgr.load_count == 1
    del a
    b = mgr.acquire("dinov2", loader("dinov2"))
    assert b.key == "dinov2" and refs["blur"]() is None
    assert seen_at_load == [("blur", None, False), ("dinov2", None, False)]
    assert mgr.status() == {
        "active_model": "dinov2", "device": "cpu", "memory_fraction": 0.8,
        "vram_allocated_mib": None, "vram_reserved_mib": None, "load_count": 2,
        "unload_count": 1}
    del b
    assert mgr.unload_all() == "dinov2"
    assert mgr.active_model is None and refs["dinov2"]() is None
    assert mgr.unload_all() is None


def test_manager_failed_load_leaves_nothing_resident():
    mgr = GpuModelManager(device="cpu")
    mgr.acquire("a", lambda d: _Model("a", d))

    def bad(device):
        raise RuntimeError("weights missing")

    with pytest.raises(RuntimeError, match="weights missing"):
        mgr.acquire("b", bad)
    assert mgr.active_model is None
    with pytest.raises(ValueError):
        GpuModelManager(memory_fraction=1.5)


def test_manager_co_resident_wide_models_and_heavy_eviction():
    refs: dict[str, weakref.ref] = {}
    mgr = GpuModelManager(
        device="cpu",
        co_resident_groups=(frozenset({"dinov2_s", "siglip2_b16"}),),
    )

    def loader(key: str):
        def load(device: str):
            m = _Model(key, device)
            refs[key] = weakref.ref(m)
            return m
        return load

    d = mgr.acquire("dinov2_s", loader("dinov2_s"))
    s = mgr.acquire("siglip2_b16", loader("siglip2_b16"))
    assert mgr.resident_models == ("dinov2_s", "siglip2_b16")
    assert mgr.active_model == "siglip2_b16"
    assert mgr.load_count == 2 and mgr.unload_count == 0
    # Alternating calls reuse both resident models with zero reloads
    assert mgr.acquire("dinov2_s", loader("dinov2_s")) is d
    assert mgr.acquire("siglip2_b16", loader("siglip2_b16")) is s
    assert mgr.load_count == 2 and mgr.unload_count == 0

    del d, s
    # Heavy model outside the group evicts BOTH before loading
    c = mgr.acquire("crop_blur_iqa", loader("crop_blur_iqa"))
    assert c.key == "crop_blur_iqa"
    assert mgr.resident_models == ("crop_blur_iqa",)
    assert refs["dinov2_s"]() is None and refs["siglip2_b16"]() is None
    assert mgr.load_count == 3 and mgr.unload_count == 2
    del c
    assert mgr.unload_all() == "crop_blur_iqa"
    assert mgr.resident_models == () and mgr.active_model is None


@needs_cuda
def test_manager_releases_vram_before_loading_the_next_model_on_cuda():
    mgr = GpuModelManager(memory_fraction=0.80, device="cuda")
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    alloc_at_b_load: list[int] = []

    mgr.acquire("siglip2", lambda d: _Model("siglip2", d, mib=256))
    assert torch.cuda.memory_allocated() - base >= 256 * 2**20
    assert mgr.status()["vram_allocated_mib"] >= 256

    def load_b(device):
        alloc_at_b_load.append(torch.cuda.memory_allocated() - base)
        return _Model("dinov2", device, mib=128)

    mgr.acquire("dinov2", load_b)
    assert alloc_at_b_load == [0]                       # A was gone before B started loading
    assert mgr.status()["device"] == "cuda:0" and mgr.active_model == "dinov2"
    mgr.unload_all()
    assert torch.cuda.memory_allocated() == base
    assert mgr.status()["vram_reserved_mib"] is not None


# ===========================================================================
# probe and imaging primitives
# ===========================================================================

def test_probe_compute_environment_reports_the_stack():
    info = probe_compute_environment()
    for k in ("python", "platform", "opencv", "torch", "cuda_available", "device_name",
              "vram_total_mib", "arch_list", "sm_86_supported", "sm_120_supported",
              "nvjpeg_available", "onnxruntime_providers"):
        assert k in info, k
    assert info["torch"] == torch.__version__
    assert info["opencv"]["cpu_features"]
    assert "CPUExecutionProvider" in info["onnxruntime_providers"]
    if HAS_CUDA:
        assert info["sm_120_supported"] and info["sm_86_supported"]   # 5080 and 3060 Ti
        assert info["device_arch_supported"] is True
        assert info["vram_total_mib"] > 4000
        assert info["nvjpeg_available"] is True, info["nvjpeg_error"]
    else:
        assert info["nvjpeg_available"] is False


def test_decode_cpu_matches_cv2_and_applies_flips():
    rgb = _test_image(120, 180)
    blob = _jpeg(rgb)
    imgs, backend = decode_jpegs_gpu([blob, blob, blob], flips=[0, 6, 3], device="cpu")
    assert backend == BACKEND_CPU
    ref = cv2.cvtColor(cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR),
                       cv2.COLOR_BGR2RGB)
    assert imgs[0].dtype == torch.uint8 and tuple(imgs[0].shape) == (3, 120, 180)
    assert np.array_equal(imgs[0].permute(1, 2, 0).numpy(), ref)
    assert tuple(imgs[1].shape) == (3, 180, 120)                     # 90 CW
    cw = np.rot90(ref, -1)
    assert np.array_equal(imgs[1].permute(1, 2, 0).numpy(), cw)
    assert np.array_equal(imgs[2].permute(1, 2, 0).numpy(), ref[::-1, ::-1])
    with pytest.raises(ValueError, match="flips"):
        decode_jpegs_gpu([blob], flips=[0, 0], device="cpu")
    with pytest.raises(JpegDecodeError) as ei:
        decode_jpegs_gpu([blob, b"not a jpeg"], device="cpu")
    assert ei.value.indices == [1]


@needs_cuda
def test_decode_nvjpeg_is_close_to_cv2_and_tagged():
    rgb = _test_image(1080, 1616)
    blobs = [_jpeg(rgb), _jpeg(_test_image(683, 1024, seed=1))]
    imgs, backend = decode_jpegs_gpu(blobs, flips=[0, 5], device="cuda")
    assert backend == BACKEND_NVJPEG
    assert all(im.is_cuda and im.dtype == torch.uint8 for im in imgs)
    assert tuple(imgs[0].shape) == (3, 1080, 1616) and tuple(imgs[1].shape) == (3, 1024, 683)
    # HANDOVER §8.12: 0.19 levels mean on real previews, the gap sits at chroma edges, so the
    # noisy checkerboard above would overstate it (2.0); compare on a smooth photo-like image
    yy, xx = np.mgrid[0:540, 0:808].astype(np.float32)
    smooth = np.stack([xx / 808 * 255, yy / 540 * 255, (xx + yy) / 1348 * 200 + 20], -1)
    smooth_blob = _jpeg(smooth.astype(np.uint8))
    gpu, _ = decode_jpegs_gpu([smooth_blob], device="cuda")
    cpu, _ = decode_jpegs_gpu([smooth_blob], device="cpu")
    diff = (gpu[0].cpu().int() - cpu[0].int()).abs().float()
    assert diff.mean() < 0.19 and diff.max() <= 8

    cpu_imgs, tag = decode_jpegs_gpu(blobs, device="cuda", prefer_nvjpeg=False)
    assert tag == BACKEND_CPU and cpu_imgs[0].is_cuda
    with pytest.raises(JpegDecodeError):        # nvJPEG rejects it, cv2 too: never a mixed batch
        decode_jpegs_gpu([blobs[0], b"\xff\xd8garbage"], device="cuda")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("src,dst", [((1080, 1616), (346, 518)), ((683, 1024), (224, 224)),
                                     ((120, 90), (200, 150))])
def test_lanczos4_resize_matches_cv2_within_one_grey_level(device, src, dst):
    rgb = _test_image(*src, seed=src[0])
    t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().to(device)
    out = lanczos4_resize_gpu(t, dst[1], dst[0])
    assert out.dtype == torch.float32 and out.device.type == device
    assert tuple(out.shape) == (3, *dst) and 0.0 <= float(out.min()) <= float(out.max()) <= 1.0
    ref = cv2.resize(rgb, (dst[1], dst[0]), interpolation=cv2.INTER_LANCZOS4)
    got = (out * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    diff = np.abs(got.astype(int) - ref.astype(int))
    assert diff.max() <= 1, diff.max()
    assert (diff == 0).mean() > 0.9
    batch = lanczos4_resize_gpu(t.unsqueeze(0).repeat(2, 1, 1, 1), dst[1], dst[0])
    assert torch.equal(batch[1], out)


def test_cap_long_side_for_iqa_numpy_and_tensor():
    big = np.zeros((5320, 8000, 3), np.uint8)
    capped = cap_long_side_for_iqa(big)
    assert capped.shape == (680, 1024, 3) and capped.dtype == np.uint8
    portrait = cap_long_side_for_iqa(np.zeros((8000, 5320), np.float32), 1024)
    assert portrait.shape == (1024, 680) and portrait.dtype == np.float32
    small = np.zeros((683, 1024, 3), np.uint8)
    assert cap_long_side_for_iqa(small) is small

    t = torch.full((3, 5320, 8000), 200, dtype=torch.uint8)
    ct = cap_long_side_for_iqa(t)
    assert tuple(ct.shape) == (3, 680, 1024) and ct.dtype == torch.uint8
    assert int(ct.min()) == int(ct.max()) == 200
    nchw = cap_long_side_for_iqa(torch.rand(2, 3, 2000, 1000), 1024)
    assert tuple(nchw.shape) == (2, 3, 1024, 512) and nchw.dtype == torch.float32
    with pytest.raises(TypeError):
        cap_long_side_for_iqa([1, 2, 3])


# ===========================================================================
# rawselect-ml app and client
# ===========================================================================

@pytest.fixture
def previews(tmp_path):
    root = tmp_path / "previews"
    (root / "ab" / "cd").mkdir(parents=True)
    rgb = _test_image(1080, 1616)
    (root / "ab" / "cd" / "p1.jpg").write_bytes(_jpeg(rgb))
    (root / "ab" / "cd" / "p2.jpg").write_bytes(_jpeg(np.full((683, 1024, 3), 128, np.uint8)))
    (tmp_path / "secret.jpg").write_bytes(_jpeg(rgb))
    return root


@pytest.fixture
def ml(previews):
    settings = Settings(previews_dir=previews)
    mgr = GpuModelManager(memory_fraction=settings.gpu_memory_fraction)
    app = create_ml_app(settings, manager=mgr, allow_inline_jpeg=True)
    with MlServiceClient.for_app(app) as client:
        yield app, mgr, client
    mgr.unload_all()


def test_ml_health_probe_and_unload(ml):
    _, mgr, client = ml
    h = client.health()
    assert h == {"status": "ok", "active_model": None,
                 "device": "cuda:0" if HAS_CUDA else "cpu"}
    p = client.probe()
    assert p["cuda_available"] is HAS_CUDA and p["manager"]["active_model"] is None
    mgr.acquire("x", lambda d: object())
    assert client.health()["active_model"] == "x"
    u = client.unload()
    assert u["unloaded"] == "x" and u["active_model"] is None


def test_ml_decode_check_from_previews_dir_and_inline(ml):
    _, _, client = ml
    r = client.decode_check(["ab/cd/p1.jpg", "ab/cd/p2.jpg"], flips=[6, 0], resize_long_side=518)
    assert r["backend"] == (BACKEND_NVJPEG if HAS_CUDA else BACKEND_CPU)
    assert r["count"] == 2
    p1, p2 = r["items"]
    assert p1["decoded_shape"] == [3, 1616, 1080] and p1["resized_shape"] == [3, 518, 346]
    assert p2["decoded_shape"] == [3, 683, 1024] and p2["resized_shape"] == [3, 346, 518]
    assert abs(p2["mean_luminance"] - 128) < 1.0
    assert 0 < p1["mean_luminance"] < 255

    inline = client.decode_check(jpeg_blobs=[_jpeg(np.full((64, 96, 3), 30, np.uint8))],
                                 resize_long_side=48)
    assert inline["items"][0]["key"] == "inline[0]"
    assert inline["items"][0]["resized_shape"] == [3, 32, 48]
    assert abs(inline["items"][0]["mean_luminance"] - 30) < 1.0


@pytest.mark.parametrize("key,status", [("../secret.jpg", 400), ("ab/../../secret.jpg", 400),
                                        ("C:/Windows/win.ini", 400), ("/etc/passwd", 400),
                                        ("ab/cd/missing.jpg", 404)])
def test_ml_decode_check_rejects_keys_outside_previews_dir(ml, key, status):
    _, _, client = ml
    with pytest.raises(MlServiceError) as ei:
        client.decode_check([key])
    assert ei.value.status_code == status


def test_ml_decode_check_input_errors(previews):
    app = create_ml_app(Settings(previews_dir=previews), manager=GpuModelManager(device="cpu"))
    with MlServiceClient.for_app(app) as client:
        with pytest.raises(MlServiceError) as ei:          # inline JPEGs are test-mode only
            client.decode_check(jpeg_blobs=[b"\xff\xd8"])
        assert ei.value.status_code == 400
        with pytest.raises(MlServiceError) as ei:
            client.decode_check(["ab/cd/p1.jpg"], flips=[0, 6])
        assert ei.value.status_code == 400
        assert client.decode_check(["ab/cd/p1.jpg"])["backend"] == BACKEND_CPU


def test_ml_infer_handler_lifecycle(ml):
    app, mgr, client = ml
    events: list[str] = []

    def make(key: str) -> InferenceHandler:
        def load(device):
            events.append(f"load {key} (resident: {mgr.active_model})")
            return _Model(key, device)

        def infer(model, ctx: InferContext):
            imgs, backend = ctx.decode()
            capped = [ctx.cap_for_iqa(im) for im in imgs]
            return {"model": model.key, "backend": backend, "scale": ctx.request.params.get("s"),
                    "shapes": [list(c.shape) for c in capped]}
        return InferenceHandler(load=load, infer=infer)

    app.state.runtime.register_inference_handler("blur", make("blur"))
    register_inference_handler("dinov2", make("dinov2"))
    try:
        r = client.infer("blur", ["ab/cd/p1.jpg"], params={"s": 2})
        assert r["model_key"] == "blur" and r["result"]["model"] == "blur"
        assert r["result"]["scale"] == 2 and r["result"]["shapes"] == [[3, 684, 1024]]
        assert r["result"]["backend"] == (BACKEND_NVJPEG if HAS_CUDA else BACKEND_CPU)
        client.infer("blur", jpeg_blobs=[_jpeg(_test_image(40, 60))])
        assert client.status()["models"] == ["blur", "dinov2"]

        r = client.infer("dinov2", jpeg_blobs=[_jpeg(_test_image(40, 60))])
        assert r["result"]["model"] == "dinov2" and r["result"]["shapes"] == [[3, 40, 60]]
        assert events == ["load blur (resident: None)", "load dinov2 (resident: None)"]
        st = client.status()
        assert st["active_model"] == "dinov2" and st["load_count"] == 2
        assert st["unload_count"] == 1

        with pytest.raises(MlServiceError) as ei:
            client.infer("musiq")
        assert ei.value.status_code == 404

        def broken(model, ctx):
            raise RuntimeError("bad tensor")
        app.state.runtime.register_inference_handler(
            "broken", InferenceHandler(load=lambda d: object(), infer=broken))
        with pytest.raises(MlServiceError) as ei:
            client.infer("broken")
        assert ei.value.status_code == 500 and "bad tensor" in str(ei.value.detail)

        assert client.unload()["unloaded"] == "broken"
    finally:
        unregister_inference_handler("dinov2")
    with pytest.raises(MlServiceError):
        client.infer("dinov2")


def test_ml_client_requires_a_target():
    with pytest.raises(ValueError):
        MlServiceClient()
