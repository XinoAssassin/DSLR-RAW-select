"""Host / container hardware detection and the worker concurrency profile derived from it.

rawselect runs on anything from a 4-core / 8 GB N100 NAS to a 16-core / 64 GB TrueNAS box, so
the worker sizes its pools from what it can actually use: logical CPUs (affinity mask, cgroup
v1/v2 CPU quota) and memory (host RAM, cgroup v1/v2 limit). Any RAWSELECT_* value > 0 still
wins over the recommendation.

Measured on a Ryzen 7 5800 (8C/16T, 64 GB): the half-decode diagnostic pass peaks at
cpus // 2 workers (8 -> 3.86 img/s) and regresses beyond (12 -> 3.13 img/s).

trim_process_memory() hands an idle worker's freed heap back to the OS.

No torch here: rawselect.worker imports this module and must stay torch-free.
"""
from __future__ import annotations

import gc
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Settings

_GIB = float(1 << 30)
# cgroup memory limits at or above this mean "unlimited" (v1 reports ~2**63 rounded to pages)
_UNLIMITED_BYTES = 1 << 50
_MEM_PER_DECODE_WORKER_GIB = 1.5    # one 42 MP half decode + diagnostics, with headroom
_MEM_PER_PREFETCH_SLOT_GIB = 2.0    # RAM per RAW file read ahead (~80 MB each, ample headroom)


def _default_cgroup_root() -> Path | None:
    return Path("/sys/fs/cgroup") if sys.platform.startswith("linux") else None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None


def _read_int(path: Path) -> int | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------

def _host_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0)) or 1
        except OSError:
            pass
    return os.cpu_count() or 1


def cgroup_cpu_limit(cgroup_root: Path) -> int | None:
    """Whole CPUs allowed by the cgroup v2 cpu.max or v1 CFS quota under cgroup_root (the
    smaller when both are present), or None when unlimited / not a cgroup."""
    limits: list[int] = []
    v2 = _read_text(cgroup_root / "cpu.max")
    if v2:
        parts = v2.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    limits.append(max(1, quota // period))
            except ValueError:
                pass
    quota_v1 = _read_int(cgroup_root / "cpu" / "cpu.cfs_quota_us")
    period_v1 = _read_int(cgroup_root / "cpu" / "cpu.cfs_period_us")
    if quota_v1 is not None and period_v1 is not None and quota_v1 > 0 and period_v1 > 0:
        limits.append(max(1, quota_v1 // period_v1))
    return min(limits) if limits else None


def detect_effective_cpus(*, cgroup_root: Path | str | None = None,
                          host_cpus: int | None = None) -> int:
    """Logical CPUs this process may use: the affinity mask (else os.cpu_count()), capped by a
    cgroup CPU quota. cgroup_root defaults to /sys/fs/cgroup on Linux and is skipped elsewhere;
    tests pass a directory of fake cgroup files and host_cpus."""
    limits = [host_cpus if host_cpus is not None else _host_cpus()]
    root = Path(cgroup_root) if cgroup_root is not None else _default_cgroup_root()
    if root is not None and (quota := cgroup_cpu_limit(root)):
        limits.append(quota)
    positive = [n for n in limits if n > 0]
    return max(1, min(positive)) if positive else 1


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------

def parse_meminfo_total_bytes(path: Path) -> int | None:
    """MemTotal of a /proc/meminfo-format file, in bytes."""
    text = _read_text(path)
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            try:
                return int(parts[1]) * 1024         # the value is in kB
            except (IndexError, ValueError):
                return None
    return None


def _windows_total_bytes() -> int | None:
    try:
        import ctypes
        from ctypes import wintypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return int(stat.ullTotalPhys) or None
    except Exception:
        return None


def _host_total_bytes() -> int | None:
    if sys.platform.startswith("linux"):
        return parse_meminfo_total_bytes(Path("/proc/meminfo"))
    if sys.platform == "win32":
        return _windows_total_bytes()
    try:                                            # macOS / BSD
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES")) or None
    except (AttributeError, OSError, ValueError):
        return None


def cgroup_memory_limit_bytes(cgroup_root: Path) -> int | None:
    """The cgroup v2 memory.max or v1 memory.limit_in_bytes under cgroup_root (the smaller when
    both are present), or None when unlimited / not a cgroup."""
    limits: list[int] = []
    v2 = _read_text(cgroup_root / "memory.max")
    if v2 and v2 != "max":
        try:
            n = int(v2)
            if 0 < n < _UNLIMITED_BYTES:
                limits.append(n)
        except ValueError:
            pass
    v1 = _read_int(cgroup_root / "memory" / "memory.limit_in_bytes")
    if v1 is not None and 0 < v1 < _UNLIMITED_BYTES:
        limits.append(v1)
    return min(limits) if limits else None


def detect_available_memory_gib(*, cgroup_root: Path | str | None = None,
                                meminfo_path: Path | str | None = None) -> float | None:
    """GiB of RAM this process may use: host total RAM (/proc/meminfo on Linux,
    GlobalMemoryStatusEx on Windows) capped by a cgroup memory limit; None when neither could
    be read. cgroup_root defaults to /sys/fs/cgroup on Linux; meminfo_path, when given, replaces
    the platform's host-RAM probe (tests)."""
    found: list[int] = []
    host = (parse_meminfo_total_bytes(Path(meminfo_path)) if meminfo_path is not None
            else _host_total_bytes())
    if host:
        found.append(host)
    root = Path(cgroup_root) if cgroup_root is not None else _default_cgroup_root()
    if root is not None and (limit := cgroup_memory_limit_bytes(root)):
        found.append(limit)
    positive = [n for n in found if n > 0]
    return round(min(positive) / _GIB, 2) if positive else None


# ---------------------------------------------------------------------------
# worker profile
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class WorkerHardwareProfile:
    effective_cpus: int
    memory_gib: float | None
    raw_decode_workers: int     # ingest preview threads and half-decode diagnostic threads
    exiftool_pool_size: int     # resident `exiftool -stay_open` processes
    prefetch_queue: int         # RAW files read ahead of the half-decode pool


def recommend_worker_profile(cpus: int | None = None,
                             memory_gib: float | None = None) -> WorkerHardwareProfile:
    """The worker concurrency for a machine with `cpus` logical CPUs and `memory_gib` RAM
    (detected when None): cpus // 2 decode workers (2..16; the measured sweet spot), at most one
    per 1.5 GiB; cpus // 4 ExifTool processes (2..6, never more than decode workers); one RAW
    read ahead per 2 GiB (2..24; 6 when RAM is unknown)."""
    eff_cpus = max(1, cpus if cpus is not None else detect_effective_cpus())
    mem = memory_gib if memory_gib is not None else detect_available_memory_gib()
    base_workers = max(1, eff_cpus) if eff_cpus <= 2 else max(2, min(16, eff_cpus // 2))
    if mem is not None:
        mem_cap = max(1, int(mem // _MEM_PER_DECODE_WORKER_GIB))
        raw_workers = max(1, min(base_workers, mem_cap))
    else:
        raw_workers = base_workers
    exif_pool = (max(1, min(2, eff_cpus)) if eff_cpus < 4
                 else max(2, min(6, eff_cpus // 4)))
    exif_pool = min(exif_pool, max(1, raw_workers))
    prefetch_q = 6 if mem is None else max(2, min(24, int(mem // _MEM_PER_PREFETCH_SLOT_GIB)))
    return WorkerHardwareProfile(effective_cpus=eff_cpus, memory_gib=mem,
                                 raw_decode_workers=raw_workers, exiftool_pool_size=exif_pool,
                                 prefetch_queue=prefetch_q)


def resolve_worker_profile(settings: Settings, *, cpus: int | None = None,
                           memory_gib: float | None = None) -> WorkerHardwareProfile:
    """recommend_worker_profile(), with every settings value > 0 taking precedence (0 = auto)."""
    rec = recommend_worker_profile(cpus=cpus, memory_gib=memory_gib)
    return WorkerHardwareProfile(
        effective_cpus=rec.effective_cpus,
        memory_gib=rec.memory_gib,
        raw_decode_workers=(settings.raw_decode_workers if settings.raw_decode_workers > 0
                            else rec.raw_decode_workers),
        exiftool_pool_size=(settings.exiftool_pool_size if settings.exiftool_pool_size > 0
                            else rec.exiftool_pool_size),
        prefetch_queue=(settings.prefetch_queue if settings.prefetch_queue > 0
                        else rec.prefetch_queue))


# ---------------------------------------------------------------------------
# idle memory release & Linux page-cache eviction
# ---------------------------------------------------------------------------

def trim_process_memory() -> bool:
    """Collect garbage and, on Linux (glibc), hand freed heap pages back to the OS with
    malloc_trim(0), so an idle worker does not sit on the peak of its last job. Returns True
    when malloc_trim ran; False elsewhere or when libc has no malloc_trim."""
    gc.collect()
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        return True
    except Exception:
        return False


def advise_dontneed_fd(fd: int) -> bool:
    """Tell the Linux kernel that cached pages of `fd` are no longer needed
    (POSIX_FADV_DONTNEED). Works on O_RDONLY descriptors without elevated privileges and drops
    clean active_file / inactive_file page cache from the container's cgroup memory count once
    no process has the file mmap'd. Never raises; returns False off Linux or on OSError."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return False
    try:
        fadvise(fd, 0, 0, dontneed)
        return True
    except OSError:
        return False


def evict_path_page_cache(paths: Sequence[Path | str | None]) -> int:
    """Advise POSIX_FADV_DONTNEED on every regular file at or under `paths` (deduplicated,
    never following symlinks so HuggingFace blob stores are visited once via their real files).
    Returns how many files were advised; 0 off Linux. Never raises."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return 0
    seen_roots: set[Path] = set()
    seen_files: set[tuple[int, int]] = set()
    advised = 0

    def _advise_file(p: Path) -> None:
        nonlocal advised
        try:
            st = p.lstat()
        except OSError:
            return
        if not os.path.isfile(p) or p.is_symlink():
            return
        key = (st.st_dev, st.st_ino)
        if key in seen_files:
            return
        seen_files.add(key)
        fd: int | None = None
        try:
            fd = os.open(p, os.O_RDONLY)
            if advise_dontneed_fd(fd):
                advised += 1
        except OSError:
            pass
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        try:
            resolved = p.resolve()
        except OSError:
            continue
        if resolved in seen_roots or not resolved.exists():
            continue
        seen_roots.add(resolved)
        if resolved.is_file():
            _advise_file(resolved)
        elif resolved.is_dir():
            for dirpath, _dirnames, filenames in os.walk(resolved, followlinks=False):
                base = Path(dirpath)
                for name in filenames:
                    _advise_file(base / name)
    return advised
