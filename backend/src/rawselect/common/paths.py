"""POSIX relative-path helpers for the single NAS root (docs/architecture.md §2.2, §3).

The database stores only paths relative to the media root, always with forward slashes, so
the same row resolves on the container mount, a Windows share or a macOS volume."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePath


def normalize_rel_dir(rel_dir: str | Path) -> str:
    """'2025\\2025-05-17\\' -> '2025/2025-05-17'; root -> ''. Rejects '..' and drive letters."""
    s = str(rel_dir).replace("\\", "/")
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError(f"path traversal in rel_dir: {rel_dir!r}")
    if parts and parts[0].endswith(":"):
        raise ValueError(f"rel_dir must be relative, got {rel_dir!r}")
    return "/".join(parts)


def resolve_media_file(media_root: Path, rel_path: str) -> Path:
    """The existing regular file media_root/rel_path. ValueError for '..', drive letters, an
    empty path or a symlink that resolves outside the root; FileNotFoundError when it is not
    there."""
    rel = normalize_rel_dir(rel_path)
    if not rel:
        raise ValueError(f"empty rel_path: {rel_path!r}")
    root = Path(media_root).resolve()
    target = root.joinpath(*rel.split("/")).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"{rel_path!r} resolves outside the media root")
    if not target.is_file():
        raise FileNotFoundError(f"not in the library: {rel}")
    return target


def _posix_parts(p: str | PurePath) -> list[str]:
    return [x for x in str(p).replace("\\", "/").split("/") if x not in ("", ".")]


def split_logical_key(media_root: Path, file_path: Path) -> tuple[str, str, str]:
    """(rel_dir, stem, ext) of a file under media_root, e.g.
    ('2025/2025-05-17', '_NJS0001', 'arw'). Accepts Windows or POSIX separators on either
    argument; drive letters compare case-insensitively. Raises ValueError outside the root."""
    root = _posix_parts(media_root)
    full = _posix_parts(file_path)

    def same(a: str, b: str) -> bool:
        return a.lower() == b.lower() if a.endswith(":") or b.endswith(":") else a == b

    if len(full) <= len(root) or not all(same(a, b) for a, b in zip(root, full, strict=False)):
        raise ValueError(f"{file_path} is not inside {media_root}")
    rest = full[len(root):]
    if ".." in rest:
        raise ValueError(f"path traversal in {file_path}")
    name = rest[-1]
    stem, dot, ext = name.rpartition(".")
    if not dot or not stem:
        stem, ext = name, ""
    return normalize_rel_dir("/".join(rest[:-1])), stem, ext.lower()


def infer_shoot_name(rel_dir: str) -> str:
    """Disambiguated shoot identifier for rel_dir with no '/' characters, or 'root'.

    Drops a redundant leading 4-digit year segment when the second segment already begins
    with that same year ('2025/2025-05-17' -> '2025-05-17'), then joins remaining path
    segments with '_' ('2024/misc' -> '2024_misc', '2025/2025-05-17/selected' ->
    '2025-05-17_selected')."""
    parts = [p for p in normalize_rel_dir(rel_dir).split("/") if p]
    if not parts:
        return "root"
    if len(parts) == 1:
        return parts[0]
    if (
        re.fullmatch(r"(?:19|20)\d{2}", parts[0])
        and re.match(rf"^{parts[0]}(?:$|[-_. ]|\d{{4}})", parts[1])
    ):
        parts = parts[1:]
    return "_".join(parts)


def sharded_cache_relpath(sha256_hex: str, suffix: str = "", ext: str = "jpg") -> str:
    """'abcd...' -> 'ab/cd/abcd...<suffix>.<ext>' (2-level prefix sharding)."""
    h = sha256_hex.lower()
    if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
        raise ValueError(f"not a sha256 hex digest: {sha256_hex!r}")
    return f"{h[:2]}/{h[2:4]}/{h}{suffix}.{ext}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_inside_trash(rel_dir: str, trash_dirname: str = "_trash") -> bool:
    """True when rel_dir's first segment is the trash dir, so scanners skip soft-deleted files."""
    first = normalize_rel_dir(rel_dir).split("/")[0]
    return first == trash_dirname
