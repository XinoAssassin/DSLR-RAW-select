"""Soft delete for folders Lightroom does not track yet (docs/architecture.md §6.3, track 2).

A confirmed reject moves to <media_root>/<trash_dirname>/<rel_path> and can move back. Files only
ever travel by os.replace: nothing in this module destroys data. Every path in a batch is
validated before the first move, and a failure part-way through moves the finished ones back,
so a batch lands whole or not at all."""
from __future__ import annotations

import logging
import os
from pathlib import Path, PureWindowsPath

log = logging.getLogger(__name__)


def _same_name(a: str, b: str) -> bool:
    """Windows and macOS shares compare names case-insensitively; '_Trash' is '_trash' there."""
    return a.casefold() == b.casefold() if os.name == "nt" else a == b


def _check_trash_dirname(trash_dirname: str) -> None:
    if (not trash_dirname or trash_dirname in (".", "..")
            or any(c in trash_dirname for c in "/\\:")):
        raise ValueError(f"trash_dirname must be one plain folder name, got {trash_dirname!r}")


def _rel_parts(rel_path: str) -> list[str]:
    """'2025\\2025-05-17\\_NJS0001.ARW' -> ['2025', '2025-05-17', '_NJS0001.ARW'].
    Rejects empty, absolute, drive-qualified and '..' paths."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"empty rel_path: {rel_path!r}")
    s = rel_path.replace("\\", "/")
    if s.startswith("/") or PureWindowsPath(rel_path).drive or ":" in s.split("/")[0]:
        raise ValueError(f"rel_path must be relative to the media root: {rel_path!r}")
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if not parts:
        raise ValueError(f"empty rel_path: {rel_path!r}")
    if ".." in parts:
        raise ValueError(f"path traversal in rel_path: {rel_path!r}")
    return parts


def _inside(path: Path, root: Path) -> bool:
    """True when `path` resolves strictly below `root` (symlinks and junctions followed)."""
    p, r = path.resolve(), root.resolve()
    return p != r and p.is_relative_to(r)


def _library_path(media_root: Path, rel_path: str, trash_dirname: str) -> tuple[str, Path]:
    """(normalised rel_path, absolute path) of a library file outside the trash."""
    parts = _rel_parts(rel_path)
    if _same_name(parts[0], trash_dirname):
        raise ValueError(f"rel_path is inside {trash_dirname}/: {rel_path!r}")
    path = media_root.joinpath(*parts)
    if not _inside(path, media_root):
        raise ValueError(f"rel_path escapes the media root: {rel_path!r}")
    if _inside(path, media_root / trash_dirname):
        raise ValueError(f"rel_path resolves inside {trash_dirname}/: {rel_path!r}")
    return "/".join(parts), path


def _trash_path(media_root: Path, trash_rel_path: str, trash_dirname: str) -> tuple[str, Path]:
    """(normalised trash_rel_path, absolute path) of a file strictly inside the trash."""
    parts = _rel_parts(trash_rel_path)
    if len(parts) < 2 or not _same_name(parts[0], trash_dirname):
        raise ValueError(f"trash_rel_path is not inside {trash_dirname}/: {trash_rel_path!r}")
    path = media_root.joinpath(*parts)
    if not _inside(path, media_root / trash_dirname):
        raise ValueError(f"trash_rel_path escapes {trash_dirname}/: {trash_rel_path!r}")
    return "/".join([trash_dirname, *parts[1:]]), path


def _move_batch(moves: list[tuple[Path, Path]]) -> None:
    """os.replace every (src, dst); on the first failure move the done ones back and re-raise."""
    done: list[tuple[Path, Path]] = []
    try:
        for src, dst in moves:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():   # re-checked here: another request may have filled the slot
                raise FileExistsError(f"refusing to overwrite {dst}")
            os.replace(src, dst)
            done.append((src, dst))
    except BaseException:
        for src, dst in reversed(done):
            try:
                os.replace(dst, src)
            except OSError:
                log.exception("rollback failed: %s is still at %s", src, dst)
        raise


def _check_batch(moves: list[tuple[Path, Path]]) -> None:
    seen: set[str] = set()
    for src, dst in moves:
        if not src.is_file():
            raise FileNotFoundError(f"no such file: {src}")
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(f"refusing to overwrite {dst}")
        key = os.path.normcase(str(dst))
        if key in seen:
            raise ValueError(f"two files in one batch map to {dst}")
        seen.add(key)


def move_files_to_trash(media_root: Path, rel_paths: list[str],
                        trash_dirname: str = "_trash") -> list[tuple[str, str]]:
    """Move each media_root/<rel_path> to media_root/<trash_dirname>/<rel_path>.

    Returns [(orig_rel_path, trash_rel_path), ...] with forward slashes, in input order -- the
    pairs restore_files_from_trash takes back. Raises ValueError on a bad path,
    FileNotFoundError on a missing source and FileExistsError on an occupied destination,
    in each case before anything has moved."""
    _check_trash_dirname(trash_dirname)
    media_root = Path(media_root)
    pairs: list[tuple[str, str]] = []
    moves: list[tuple[Path, Path]] = []
    for rel_path in rel_paths:
        rel, src = _library_path(media_root, rel_path, trash_dirname)
        trash_rel, dst = _trash_path(media_root, f"{trash_dirname}/{rel}", trash_dirname)
        pairs.append((rel, trash_rel))
        moves.append((src, dst))
    _check_batch(moves)
    _move_batch(moves)
    log.info("moved %d file(s) to %s", len(moves), media_root / trash_dirname)
    return pairs


def restore_files_from_trash(media_root: Path, pairs: list[tuple[str, str]],
                             trash_dirname: str = "_trash") -> list[str]:
    """Move each media_root/<trash_rel_path> back to media_root/<orig_rel_path>.

    Never overwrites: an occupied original location raises FileExistsError before anything
    moves. Returns the restored orig_rel_paths (forward slashes), in input order. Emptied
    folders under the trash stay behind."""
    _check_trash_dirname(trash_dirname)
    media_root = Path(media_root)
    restored: list[str] = []
    moves: list[tuple[Path, Path]] = []
    for orig_rel_path, trash_rel_path in pairs:
        _, src = _trash_path(media_root, trash_rel_path, trash_dirname)
        rel, dst = _library_path(media_root, orig_rel_path, trash_dirname)
        restored.append(rel)
        moves.append((src, dst))
    _check_batch(moves)
    _move_batch(moves)
    log.info("restored %d file(s) from %s", len(moves), media_root / trash_dirname)
    return restored
