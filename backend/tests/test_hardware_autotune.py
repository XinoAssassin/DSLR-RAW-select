"""common.hardware (CPU / RAM detection, the worker profile) and the rawselect-ml VRAM residency
tiers. cgroup and /proc files are fakes under tmp_path, so nothing here depends on the host."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from rawselect.common import (
    Settings,
    WorkerHardwareProfile,
    advise_dontneed_fd,
    detect_available_memory_gib,
    detect_effective_cpus,
    evict_path_page_cache,
    recommend_worker_profile,
    resolve_worker_profile,
    trim_process_memory,
)
from rawselect.ml_service import (
    ALL_RESIDENT_GROUP,
    ML_RESIDENCY_MODES,
    WIDE_CO_RESIDENT_GROUP,
    GpuModelManager,
    MlServiceClient,
    create_ml_app,
    select_ml_residency_policy,
)
from rawselect.ml_service import app as app_mod
from rawselect.ml_service.app import WIDE_CO_RESIDENT_GROUPS

GIB = 1 << 30


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CPUs
# ---------------------------------------------------------------------------

def test_cpus_cgroup_v2_quota(tmp_path: Path) -> None:
    _write(tmp_path, "cpu.max", "800000 100000")
    assert detect_effective_cpus(cgroup_root=tmp_path, host_cpus=16) == 8


def test_cpus_cgroup_v2_unlimited_is_the_host(tmp_path: Path) -> None:
    _write(tmp_path, "cpu.max", "max 100000")
    assert detect_effective_cpus(cgroup_root=tmp_path, host_cpus=16) == 16


def test_cpus_cgroup_v2_fractional_quota_rounds_down_to_at_least_one(tmp_path: Path) -> None:
    _write(tmp_path, "cpu.max", "150000 100000")
    assert detect_effective_cpus(cgroup_root=tmp_path, host_cpus=16) == 1
    _write(tmp_path, "cpu.max", "50000 100000")
    assert detect_effective_cpus(cgroup_root=tmp_path, host_cpus=16) == 1


def test_cpus_cgroup_v1_quota(tmp_path: Path) -> None:
    _write(tmp_path, "cpu/cpu.cfs_quota_us", "400000")
    _write(tmp_path, "cpu/cpu.cfs_period_us", "100000")
    assert detect_effective_cpus(cgroup_root=tmp_path, host_cpus=16) == 4


def test_cpus_cgroup_v1_unlimited_quota(tmp_path: Path) -> None:
    _write(tmp_path, "cpu/cpu.cfs_quota_us", "-1")
    _write(tmp_path, "cpu/cpu.cfs_period_us", "100000")
    assert detect_effective_cpus(cgroup_root=tmp_path, host_cpus=16) == 16


def test_cpus_minimum_of_all_limits(tmp_path: Path) -> None:
    _write(tmp_path, "cpu.max", "800000 100000")
    _write(tmp_path, "cpu/cpu.cfs_quota_us", "600000")
    _write(tmp_path, "cpu/cpu.cfs_period_us", "100000")
    assert detect_effective_cpus(cgroup_root=tmp_path, host_cpus=16) == 6
    assert detect_effective_cpus(cgroup_root=tmp_path, host_cpus=4) == 4   # affinity smaller


def test_cpus_without_cgroup_files_is_the_host(tmp_path: Path) -> None:
    """Windows / macOS, or a Linux host outside any limited cgroup."""
    assert detect_effective_cpus(cgroup_root=tmp_path / "absent", host_cpus=12) == 12
    _write(tmp_path, "cpu.max", "garbage")
    assert detect_effective_cpus(cgroup_root=tmp_path, host_cpus=12) == 12


def test_cpus_on_this_machine() -> None:
    assert detect_effective_cpus() >= 1


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------

MEMINFO_64G = ("MemTotal:       65777564 kB\nMemFree:        12345678 kB\n"
               "MemAvailable:   40000000 kB")


def test_memory_from_proc_meminfo(tmp_path: Path) -> None:
    _write(tmp_path, "meminfo", MEMINFO_64G)
    mem = detect_available_memory_gib(cgroup_root=tmp_path / "absent",
                                      meminfo_path=tmp_path / "meminfo")
    assert mem == pytest.approx(65777564 * 1024 / GIB, abs=0.01)


def test_memory_cgroup_v2_limit_caps_the_host(tmp_path: Path) -> None:
    _write(tmp_path, "meminfo", MEMINFO_64G)
    _write(tmp_path, "cg/memory.max", str(4 * GIB))
    assert detect_available_memory_gib(cgroup_root=tmp_path / "cg",
                                       meminfo_path=tmp_path / "meminfo") == 4.0


def test_memory_cgroup_v2_max_sentinel_is_ignored(tmp_path: Path) -> None:
    _write(tmp_path, "meminfo", MEMINFO_64G)
    _write(tmp_path, "cg/memory.max", "max")
    assert detect_available_memory_gib(cgroup_root=tmp_path / "cg",
                                       meminfo_path=tmp_path / "meminfo") == pytest.approx(
        62.73, abs=0.01)


def test_memory_cgroup_v1_huge_sentinel_is_ignored(tmp_path: Path) -> None:
    _write(tmp_path, "meminfo", MEMINFO_64G)
    _write(tmp_path, "cg/memory/memory.limit_in_bytes", "9223372036854771712")  # 2**63 - 4096
    assert detect_available_memory_gib(cgroup_root=tmp_path / "cg",
                                       meminfo_path=tmp_path / "meminfo") == pytest.approx(
        62.73, abs=0.01)
    _write(tmp_path, "cg/memory.max", str(1 << 50))                            # v2, huge too
    assert detect_available_memory_gib(cgroup_root=tmp_path / "cg",
                                       meminfo_path=tmp_path / "meminfo") == pytest.approx(
        62.73, abs=0.01)


def test_memory_cgroup_v1_limit_and_minimum_of_limits(tmp_path: Path) -> None:
    _write(tmp_path, "meminfo", MEMINFO_64G)
    _write(tmp_path, "cg/memory/memory.limit_in_bytes", str(16 * GIB))
    assert detect_available_memory_gib(cgroup_root=tmp_path / "cg",
                                       meminfo_path=tmp_path / "meminfo") == 16.0
    _write(tmp_path, "cg/memory.max", str(8 * GIB))
    assert detect_available_memory_gib(cgroup_root=tmp_path / "cg",
                                       meminfo_path=tmp_path / "meminfo") == 8.0


def test_memory_cgroup_limit_alone(tmp_path: Path) -> None:
    _write(tmp_path, "cg/memory.max", str(6 * GIB))
    assert detect_available_memory_gib(cgroup_root=tmp_path / "cg",
                                       meminfo_path=tmp_path / "absent") == 6.0


def test_memory_unknown_is_none(tmp_path: Path) -> None:
    _write(tmp_path, "meminfo", "MemFree: 1 kB")
    assert detect_available_memory_gib(cgroup_root=tmp_path / "absent",
                                       meminfo_path=tmp_path / "meminfo") is None
    assert detect_available_memory_gib(cgroup_root=tmp_path / "absent",
                                       meminfo_path=tmp_path / "absent") is None


@pytest.mark.skipif(not sys.platform.startswith(("linux", "win32")),
                    reason="host RAM probe: /proc/meminfo or GlobalMemoryStatusEx")
def test_memory_on_this_machine() -> None:
    mem = detect_available_memory_gib()
    assert mem is not None and mem > 0.5


# ---------------------------------------------------------------------------
# worker profile
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cpus,mem,workers,exif,prefetch", [
    (4, 8.0, 2, 2, 4),          # Intel N100 NAS
    (16, 64.0, 8, 4, 24),       # Ryzen 7 5800 TrueNAS (measured sweet spot: cpus // 2)
    (16, 4.0, 2, 2, 2),         # tight-RAM container: decode workers capped by RAM
    (64, 128.0, 16, 6, 24),     # high-core workstation
    (8, 32.0, 4, 2, 16),
    (2, 16.0, 2, 2, 8),
    (1, 2.0, 1, 1, 2),          # one CPU, 2 GiB: one of everything
])
def test_recommend_worker_profile(cpus, mem, workers, exif, prefetch) -> None:
    prof = recommend_worker_profile(cpus=cpus, memory_gib=mem)
    assert prof == WorkerHardwareProfile(effective_cpus=cpus, memory_gib=mem,
                                         raw_decode_workers=workers, exiftool_pool_size=exif,
                                         prefetch_queue=prefetch)


@pytest.mark.parametrize("cpus,workers", [(1, 1), (2, 2), (4, 2), (8, 4), (16, 8), (32, 16),
                                          (64, 16)])
def test_decode_workers_follow_half_the_cpus(cpus, workers) -> None:
    assert recommend_worker_profile(cpus=cpus, memory_gib=256.0).raw_decode_workers == workers


@pytest.mark.parametrize("mem,prefetch", [(2.0, 2), (4.0, 2), (8.0, 4), (16.0, 8),
                                          (32.0, 16), (48.0, 24), (64.0, 24), (256.0, 24)])
def test_prefetch_follows_ram(mem, prefetch) -> None:
    assert recommend_worker_profile(cpus=16, memory_gib=mem).prefetch_queue == prefetch


def test_recommend_with_unknown_memory(monkeypatch) -> None:
    from rawselect.common import hardware
    monkeypatch.setattr(hardware, "detect_available_memory_gib", lambda: None)
    prof = recommend_worker_profile(cpus=16)
    assert prof.memory_gib is None
    assert (prof.raw_decode_workers, prof.exiftool_pool_size, prof.prefetch_queue) == (8, 4, 6)


def test_recommend_detects_when_not_given() -> None:
    prof = recommend_worker_profile()
    assert prof.effective_cpus == detect_effective_cpus()
    assert prof.raw_decode_workers >= 1 and prof.exiftool_pool_size >= 1
    assert prof.exiftool_pool_size <= prof.raw_decode_workers
    assert 2 <= prof.prefetch_queue <= 24


def test_settings_default_to_auto(monkeypatch) -> None:
    for k in ("RAWSELECT_RAW_DECODE_WORKERS", "RAWSELECT_EXIFTOOL_POOL_SIZE",
              "RAWSELECT_PREFETCH_QUEUE", "RAWSELECT_ML_RESIDENCY_MODE"):
        monkeypatch.delenv(k, raising=False)
    s = Settings()
    assert (s.raw_decode_workers, s.exiftool_pool_size, s.prefetch_queue) == (0, 0, 0)
    assert s.ml_residency_mode == "auto"
    monkeypatch.setenv("RAWSELECT_PREFETCH_QUEUE", "3")
    monkeypatch.setenv("RAWSELECT_ML_RESIDENCY_MODE", "single")
    s = Settings()
    assert s.prefetch_queue == 3 and s.ml_residency_mode == "single"


def test_settings_idle_release_defaults_and_env(monkeypatch) -> None:
    for k in ("RAWSELECT_WORKER_IDLE_RELEASE_S", "RAWSELECT_ML_IDLE_UNLOAD_S"):
        monkeypatch.delenv(k, raising=False)
    s = Settings()
    assert s.worker_idle_release_s == 60.0 and s.ml_idle_unload_s == 300.0
    monkeypatch.setenv("RAWSELECT_WORKER_IDLE_RELEASE_S", "0")
    monkeypatch.setenv("RAWSELECT_ML_IDLE_UNLOAD_S", "120.5")
    s = Settings()
    assert s.worker_idle_release_s == 0.0 and s.ml_idle_unload_s == 120.5


def test_resolve_falls_back_to_recommended_when_zero() -> None:
    s = Settings(raw_decode_workers=0, exiftool_pool_size=0, prefetch_queue=0)
    assert resolve_worker_profile(s, cpus=16, memory_gib=64.0) == recommend_worker_profile(
        cpus=16, memory_gib=64.0)


def test_resolve_respects_explicit_overrides() -> None:
    s = Settings(raw_decode_workers=12, exiftool_pool_size=3, prefetch_queue=5)
    prof = resolve_worker_profile(s, cpus=4, memory_gib=8.0)
    assert prof == WorkerHardwareProfile(effective_cpus=4, memory_gib=8.0, raw_decode_workers=12,
                                         exiftool_pool_size=3, prefetch_queue=5)


def test_resolve_overrides_field_by_field() -> None:
    prof = resolve_worker_profile(Settings(raw_decode_workers=1), cpus=16, memory_gib=64.0)
    assert (prof.raw_decode_workers, prof.exiftool_pool_size, prof.prefetch_queue) == (1, 4, 24)
    prof = resolve_worker_profile(Settings(prefetch_queue=1), cpus=16, memory_gib=64.0)
    assert (prof.raw_decode_workers, prof.exiftool_pool_size, prof.prefetch_queue) == (8, 4, 1)


def test_worker_runner_uses_the_resolved_profile(tmp_path: Path) -> None:
    from rawselect.queue import InMemoryJobBroker
    from rawselect.worker import IngestAndCacheJobRunner, InMemoryM0Store
    s = Settings(media_root=tmp_path, raw_decode_workers=3, exiftool_pool_size=1,
                 prefetch_queue=7)
    with IngestAndCacheJobRunner(s, InMemoryM0Store(), InMemoryJobBroker()) as runner:
        assert runner.hw_profile.raw_decode_workers == 3
        assert runner.hw_profile.exiftool_pool_size == 1
        assert runner.hw_profile.prefetch_queue == 7
        assert runner._ingest_pool is None and runner._diag_pool is None     # created lazily


# ---------------------------------------------------------------------------
# idle memory release
# ---------------------------------------------------------------------------

class _FakeLibc:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def malloc_trim(self, pad: int) -> bool:
        self.calls.append(pad)
        return True


def test_trim_process_memory_runs_here() -> None:
    assert isinstance(trim_process_memory(), bool)


def test_trim_process_memory_calls_malloc_trim_on_linux(monkeypatch) -> None:
    import ctypes
    libc, opened = _FakeLibc(), []

    def cdll(name):
        opened.append(name)
        return libc

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", cdll)
    assert trim_process_memory() is True
    assert opened == ["libc.so.6"] and libc.calls == [0]


def test_trim_process_memory_is_false_off_linux(monkeypatch) -> None:
    import ctypes
    opened = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "CDLL", lambda name: opened.append(name) or _FakeLibc())
    assert trim_process_memory() is False
    assert opened == []                                     # libc is not even looked for


def test_trim_process_memory_is_false_without_malloc_trim(monkeypatch) -> None:
    import ctypes

    def no_libc(name):
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", no_libc)
    assert trim_process_memory() is False                   # musl / no libc.so.6
    monkeypatch.setattr(ctypes, "CDLL", lambda name: object())
    assert trim_process_memory() is False                   # a libc without malloc_trim


def test_advise_dontneed_and_evict_path_page_cache(tmp_path: Path, monkeypatch) -> None:
    import os

    calls: list[tuple[int, int, int, int]] = []

    def fake_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        calls.append((fd, offset, length, advice))

    monkeypatch.setattr(os, "posix_fadvise", fake_fadvise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)

    f1 = tmp_path / "weights" / "a.bin"
    f2 = tmp_path / "weights" / "sub" / "b.bin"
    f1.parent.mkdir(parents=True)
    f2.parent.mkdir(parents=True)
    f1.write_bytes(b"1234")
    f2.write_bytes(b"5678")

    # Deduplicates overlapping roots & ignores None / missing paths
    count = evict_path_page_cache([tmp_path / "weights", f1, None, tmp_path / "missing"])
    assert count == 2
    assert len(calls) == 2
    assert all(offset == 0 and length == 0 and advice == 4 for _, offset, length, advice in calls)

    # OSError in posix_fadvise is swallowed cleanly
    def broken_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        raise OSError("EINVAL")

    monkeypatch.setattr(os, "posix_fadvise", broken_fadvise, raising=False)
    assert advise_dontneed_fd(0) is False
    assert evict_path_page_cache([f1]) == 0


def test_evict_path_page_cache_noop_without_posix_fadvise(tmp_path: Path, monkeypatch) -> None:
    import os

    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    monkeypatch.delattr(os, "posix_fadvise", raising=False)
    assert advise_dontneed_fd(0) is False
    assert evict_path_page_cache([tmp_path]) == 0


# ---------------------------------------------------------------------------
# rawselect-ml residency tiers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("vram,tier,groups", [
    (None, "wide_co_resident", (WIDE_CO_RESIDENT_GROUP,)),     # CPU / unknown
    (4.0, "single", ()),
    (5.99, "single", ()),
    (6.0, "wide_co_resident", (WIDE_CO_RESIDENT_GROUP,)),
    (7.49, "wide_co_resident", (WIDE_CO_RESIDENT_GROUP,)),
    (7.5, "all_resident", (ALL_RESIDENT_GROUP,)),
    (7.65, "all_resident", (ALL_RESIDENT_GROUP,)),             # an 8 GB card as CUDA reports it
    (8.0, "all_resident", (ALL_RESIDENT_GROUP,)),              # RTX 3060 Ti
    (16.0, "all_resident", (ALL_RESIDENT_GROUP,)),             # RTX 5080
    (24.0, "all_resident", (ALL_RESIDENT_GROUP,)),             # RTX 4090
])
def test_auto_residency_by_vram(vram, tier, groups) -> None:
    assert select_ml_residency_policy(vram) == (tier, groups)
    assert select_ml_residency_policy(vram, "auto") == (tier, groups)


@pytest.mark.parametrize("vram", [None, 4.0, 8.0, 24.0])
def test_explicit_residency_modes_ignore_vram(vram) -> None:
    assert select_ml_residency_policy(vram, "single") == ("single", ())
    assert select_ml_residency_policy(vram, "wide_co_resident") == (
        "wide_co_resident", (WIDE_CO_RESIDENT_GROUP,))
    assert select_ml_residency_policy(vram, " All_Resident ") == (
        "all_resident", (ALL_RESIDENT_GROUP,))


def test_invalid_residency_mode_raises() -> None:
    with pytest.raises(ValueError, match="ml_residency_mode"):
        select_ml_residency_policy(8.0, "everything")


def test_residency_constants() -> None:
    assert ML_RESIDENCY_MODES == ("auto", "single", "wide_co_resident", "all_resident")
    assert WIDE_CO_RESIDENT_GROUP == {"dinov2_s", "siglip2_b16"}
    assert ALL_RESIDENT_GROUP == WIDE_CO_RESIDENT_GROUP | {"crop_blur_iqa"}
    assert WIDE_CO_RESIDENT_GROUPS == (WIDE_CO_RESIDENT_GROUP,)     # backward compatibility


def test_all_resident_manager_keeps_crop_iqa_beside_the_wide_pair() -> None:
    mgr = GpuModelManager(device="cpu", co_resident_groups=(ALL_RESIDENT_GROUP,))
    for key in ("dinov2_s", "siglip2_b16", "crop_blur_iqa", "dinov2_s"):
        mgr.acquire(key, lambda d: object())
    assert set(mgr.resident_models) == ALL_RESIDENT_GROUP
    assert mgr.load_count == 3 and mgr.unload_count == 0


def _status(app) -> dict:
    with MlServiceClient.for_app(app) as client:
        return client.status()


STATUS_KEYS = {"active_model", "device", "memory_fraction", "vram_allocated_mib",
               "vram_reserved_mib", "load_count", "unload_count", "resident_models", "models",
               "builtin_models", "residency_tier", "vram_total_gib",
               "idle_seconds", "idle_unload_s"}


@pytest.mark.parametrize("vram,mode,tier,groups", [
    (6.5, "auto", "wide_co_resident", (WIDE_CO_RESIDENT_GROUP,)),
    (8.0, "auto", "all_resident", (ALL_RESIDENT_GROUP,)),
    (24.0, "auto", "all_resident", (ALL_RESIDENT_GROUP,)),
    (4.0, "auto", "single", ()),
    (None, "auto", "wide_co_resident", (WIDE_CO_RESIDENT_GROUP,)),
    (24.0, "single", "single", ()),
    (4.0, "all_resident", "all_resident", (ALL_RESIDENT_GROUP,)),
])
def test_create_ml_app_picks_residency_and_reports_it(tmp_path, monkeypatch, vram, mode, tier,
                                                      groups) -> None:
    monkeypatch.setattr(app_mod, "detect_gpu_vram_gib", lambda device=None: vram)
    app = create_ml_app(Settings(previews_dir=tmp_path, ml_residency_mode=mode),
                        register_builtins=False)
    mgr = app.state.runtime.manager
    assert mgr.co_resident_groups == groups
    st = _status(app)
    assert set(st) == STATUS_KEYS
    assert st["residency_tier"] == tier and st["vram_total_gib"] == vram


def test_create_ml_app_rejects_an_unknown_residency_mode(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(app_mod, "detect_gpu_vram_gib", lambda device=None: 8.0)
    with pytest.raises(ValueError):
        create_ml_app(Settings(previews_dir=tmp_path, ml_residency_mode="bogus"),
                      register_builtins=False)


@pytest.mark.parametrize("groups,tier", [
    ((), "single"),
    ((WIDE_CO_RESIDENT_GROUP,), "wide_co_resident"),
    ((ALL_RESIDENT_GROUP,), "all_resident"),
    ((frozenset({"a", "b"}),), "custom"),
])
def test_create_ml_app_with_a_custom_manager_reports_its_tier(tmp_path, groups, tier) -> None:
    mgr = GpuModelManager(device="cpu", co_resident_groups=groups)
    app = create_ml_app(Settings(previews_dir=tmp_path, ml_residency_mode="all_resident"),
                        manager=mgr, register_builtins=False)
    st = _status(app)
    assert app.state.runtime.manager is mgr and mgr.co_resident_groups == groups
    assert st["residency_tier"] == tier
    assert st["vram_total_gib"] is None                             # a CPU manager: not probed
    with MlServiceClient.for_app(app) as client:                    # /health is unchanged
        assert set(client.health()) == {"status", "active_model", "device"}
