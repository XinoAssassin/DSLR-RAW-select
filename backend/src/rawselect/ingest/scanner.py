"""Manual directory scan: physical files -> logical photos keyed by (rel_dir, stem).

docs/architecture.md §5.1: one logical photo owns every physical file sharing its directory and
stem, so an ARW that Lightroom later converts to a DNG keeps its photo row. The scan only reads
directory entries (one stat per file, free on Windows); nothing is opened and nothing is written."""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..common.paths import infer_shoot_name, normalize_rel_dir
from ..common.types import COMPANION_IMAGE_EXTS, DNG_EXTS, RAW_NATIVE_EXTS, FileKind

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ScannedFile:
    rel_dir: str            # POSIX, relative to the media root; '' for the root itself
    stem: str
    ext: str                # lower-case, no dot
    rel_path: str           # POSIX, original filename case
    abs_path: Path
    file_kind: FileKind
    size_bytes: int
    mtime_epoch: float


@dataclass(slots=True)
class LogicalPhotoGroup:
    shoot: str
    rel_dir: str
    stem: str
    raw_files: list[ScannedFile] = field(default_factory=list)
    dng_files: list[ScannedFile] = field(default_factory=list)
    companion_files: list[ScannedFile] = field(default_factory=list)


def _file_kind(ext: str) -> FileKind | None:
    """None for everything the engine does not track: videos, .xmp sidecars, anything else."""
    if ext in RAW_NATIVE_EXTS:
        return FileKind.RAW_NATIVE
    if ext in DNG_EXTS:
        return FileKind.DNG
    if ext in COMPANION_IMAGE_EXTS:
        return FileKind.COMPANION_NON_RAW
    return None


def _skip_dir(name: str, trash_dirname: str) -> bool:
    return name == trash_dirname or name.startswith(".")


def _walk(top: Path, rel_dir: str, trash_dirname: str, out: dict[tuple[str, str], list],
          recursive: bool = True) -> None:
    subdirs: list[str] = []
    with os.scandir(top) as it:
        for entry in it:
            name = entry.name
            if entry.is_dir(follow_symlinks=False):
                if not _skip_dir(name, trash_dirname):
                    subdirs.append(name)
                continue
            if name.startswith("."):        # macOS '._NJS0001.ARW' resource forks, .DS_Store
                continue
            stem, dot, ext = name.rpartition(".")
            if not dot or not stem:
                continue
            ext = ext.lower()
            kind = _file_kind(ext)
            if kind is None or not entry.is_file(follow_symlinks=False):
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError as e:            # vanished mid-scan
                log.warning("scan: cannot stat %s: %s", entry.path, e)
                continue
            out.setdefault((rel_dir, stem), []).append(ScannedFile(
                rel_dir=rel_dir, stem=stem, ext=ext,
                rel_path=f"{rel_dir}/{name}" if rel_dir else name,
                abs_path=top / name, file_kind=kind,
                size_bytes=st.st_size, mtime_epoch=st.st_mtime))
    if not recursive:
        return
    for name in sorted(subdirs):
        sub = top / name
        try:
            _walk(sub, f"{rel_dir}/{name}" if rel_dir else name, trash_dirname, out)
        except OSError as e:
            log.warning("scan: cannot read %s, skipped: %s", sub, e)


def scan_directory(media_root: Path, target_rel_dir: str | None = None,
                   trash_dirname: str = "_trash", *,
                   recursive: bool = True) -> list[LogicalPhotoGroup]:
    """Logical photos under media_root (or media_root / target_rel_dir), sorted by
    (rel_dir, stem). rel_dir is always relative to media_root, whatever the target. With
    recursive=False only the files directly in the target are read, none of its subdirectories.

    Never descends into the trash directory or dot-directories, at any depth. Videos, .xmp
    sidecars and dot-files are not tracked. A group is only emitted when it holds a RAW or a DNG:
    a .jpg/.hif with no RAW of the same (rel_dir, stem) is somebody's only copy of that picture,
    not a deletable companion, so it is left out entirely.

    Raises NotADirectoryError when the scan root is missing (an unmounted NAS share must not
    look like an empty library). Unreadable subdirectories are logged and skipped."""
    media_root = Path(media_root)
    rel_root = normalize_rel_dir(target_rel_dir or "")
    if any(_skip_dir(p, trash_dirname) for p in rel_root.split("/") if p):
        return []
    top = media_root / rel_root if rel_root else media_root
    if not top.is_dir():
        raise NotADirectoryError(f"scan root is not a directory: {top}")

    found: dict[tuple[str, str], list[ScannedFile]] = {}
    _walk(top, rel_root, trash_dirname, found, recursive)

    groups: list[LogicalPhotoGroup] = []
    for (rel_dir, stem), files in sorted(found.items()):
        files.sort(key=lambda f: f.rel_path)
        raw = [f for f in files if f.file_kind is FileKind.RAW_NATIVE]
        dng = [f for f in files if f.file_kind is FileKind.DNG]
        if not raw and not dng:
            continue
        groups.append(LogicalPhotoGroup(
            shoot=infer_shoot_name(rel_dir), rel_dir=rel_dir, stem=stem,
            raw_files=raw, dng_files=dng,
            companion_files=[f for f in files if f.file_kind is FileKind.COMPANION_NON_RAW]))
    return groups


# ---------------------------------------------------------------------------
# shoot-folder discovery (the library browser and the per-shoot batch scan)
# ---------------------------------------------------------------------------

OTHER_YEAR = "其他"            # the year bucket of RAWs lying directly in the media root
SCAN_ORDERS = ("asc", "desc")
_YEAR_SEGMENT = re.compile(r"^(?:19|20)\d{2}$")
_YEAR_PREFIX = re.compile(r"^((?:19|20)\d{2})(?:$|[-_. ]|\d{4})")


@dataclass(frozen=True, slots=True)
class DiscoveredShootDir:
    """A directory that directly holds at least one RAW or DNG."""
    rel_dir: str            # POSIX, relative to the media root; '' for the root itself
    year: str               # '2026', else the first path segment, else OTHER_YEAR
    shoot: str              # infer_shoot_name(rel_dir)
    file_count: int         # logical photos: distinct stems with a RAW or a DNG
    raw_count: int          # native RAW files
    dng_count: int          # DNG files


def infer_folder_year(rel_dir: str) -> str:
    """'2026/2026-07-12' -> '2026'; 'Trips/2024-05-01 Kyoto' -> '2024'; 'Trips/Japan' ->
    'Trips'; '' -> OTHER_YEAR."""
    parts = [p for p in normalize_rel_dir(rel_dir).split("/") if p]
    if not parts:
        return OTHER_YEAR
    if _YEAR_SEGMENT.match(parts[0]):
        return parts[0]
    for p in parts:
        if m := _YEAR_PREFIX.match(p):
            return m.group(1)
    return parts[0]


def is_year_bucket(year: str) -> bool:
    """A four-digit 19xx / 20xx year, as opposed to a named bucket like 'Trips'."""
    return bool(_YEAR_SEGMENT.match(year))


def _check_order(order: str) -> None:
    if order not in SCAN_ORDERS:
        raise ValueError(f"order must be 'asc' or 'desc', got {order!r}")


def order_shoot_dirs(dirs: list[DiscoveredShootDir],
                     order: str = "asc") -> list[DiscoveredShootDir]:
    """Numeric years first, by (year, rel_dir) in `order`; then the named buckets the same way;
    OTHER_YEAR last of all."""
    _check_order(order)
    desc = order == "desc"

    def ordered(ds: list[DiscoveredShootDir]) -> list[DiscoveredShootDir]:
        return sorted(ds, key=lambda d: (d.year, d.rel_dir), reverse=desc)

    return (ordered([d for d in dirs if is_year_bucket(d.year)])
            + ordered([d for d in dirs if not is_year_bucket(d.year) and d.year != OTHER_YEAR])
            + ordered([d for d in dirs if d.year == OTHER_YEAR]))


def _discover(top: Path, rel_dir: str, trash_dirname: str,
              out: list[DiscoveredShootDir]) -> None:
    subdirs: list[str] = []
    stems: set[str] = set()
    n_raw = n_dng = 0
    with os.scandir(top) as it:
        for entry in it:
            name = entry.name
            if entry.is_dir(follow_symlinks=False):
                if not _skip_dir(name, trash_dirname):
                    subdirs.append(name)
                continue
            if name.startswith("."):
                continue
            stem, dot, ext = name.rpartition(".")
            if not dot or not stem:
                continue
            kind = _file_kind(ext.lower())
            if kind not in (FileKind.RAW_NATIVE, FileKind.DNG):
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            if kind is FileKind.RAW_NATIVE:
                n_raw += 1
            else:
                n_dng += 1
            stems.add(stem)
    if stems:
        out.append(DiscoveredShootDir(
            rel_dir=rel_dir, year=infer_folder_year(rel_dir), shoot=infer_shoot_name(rel_dir),
            file_count=len(stems), raw_count=n_raw, dng_count=n_dng))
    for name in sorted(subdirs):
        sub = top / name
        try:
            _discover(sub, f"{rel_dir}/{name}" if rel_dir else name, trash_dirname, out)
        except OSError as e:
            log.warning("discover: cannot read %s, skipped: %s", sub, e)


def discover_shoot_dirs(media_root: Path, target_rel_dir: str | None = None,
                        trash_dirname: str = "_trash", *,
                        order: str = "asc") -> list[DiscoveredShootDir]:
    """Every directory under media_root (or media_root / target_rel_dir, itself included) that
    directly holds a RAW or DNG, with its counts, ordered by order_shoot_dirs. Directory
    entries only: no stat, nothing opened. Skips the trash and dot-directories / dot-files as
    scan_directory does, so file_count is the number of logical photos a scan of the folder
    reports.

    Raises NotADirectoryError when the root is missing."""
    _check_order(order)
    media_root = Path(media_root)
    rel_root = normalize_rel_dir(target_rel_dir or "")
    if any(_skip_dir(p, trash_dirname) for p in rel_root.split("/") if p):
        return []
    top = media_root / rel_root if rel_root else media_root
    if not top.is_dir():
        raise NotADirectoryError(f"scan root is not a directory: {top}")
    found: list[DiscoveredShootDir] = []
    _discover(top, rel_root, trash_dirname, found)
    return order_shoot_dirs(found, order)
