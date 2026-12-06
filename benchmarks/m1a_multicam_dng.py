"""M1-A: multi-camera / multi-era format census and preview audit of the rawselect M0 modules.

Part 1 samples ~230 real files across formats and eras (old native DNGs, recent Lightroom DNGs,
ARW, RW2, NEF, HIF) and runs, per file:
  extract_embedded_preview  success, head bytes read, preview size / bytes, tile leak / false
                            skip checks, cross-checked against LibRaw's own extract_thumb()
  detect_raw_colorspace +   make / model, Adobe RGB vs sRGB, EXIF orientation vs LibRaw flip,
  extract_exif_fallback     and a content check that the rotated preview matches the decode
  decode_raw_half           success, output size, wall-clock latency on a local copy

Part 2 takes 40 ARW + Lightroom-DNG twins of one shoot and compares three preview sources
(ARW embedded, DNG embedded, DNG half_rendered) against the ARW half decode: sharpness ranking
(4x4 tile Laplacian / Tenengrad) and exposure (mean, clip_hi, clip_lo), with the half decode
both auto-brightened (the M0 default) and with no_auto_bright=True.

Read-only on every library: NAS files are copied one at a time into %TEMP%/rawselect_m1a and
deleted after use. CPU only. Run with the backend venv:

    backend/.venv/Scripts/python.exe benchmarks/m1a_multicam_dng.py
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import shutil
import statistics
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rawpy
from scipy.stats import spearmanr

from rawselect.common.colorspace import adobergb_to_srgb_rgb, detect_raw_colorspace
from rawselect.common.orientation import exif_to_flip, rotate_ndarray
from rawselect.common.types import PreviewColorSpace
from rawselect.imaging.raw_decoder import decode_raw_half, render_preview_from_half
from rawselect.ingest import preview_extractor as pe
from rawselect.ingest.exiftool import extract_exif_fallback

REPO = Path(__file__).resolve().parents[1]

NAS_ROOT = Path(r"P:\DSLR")
LOCAL_2025 = Path(r"D:\Pictures\DSLRs\2025")
TWIN_DIR = LOCAL_2025 / "2025-05-17"
SCRATCH = Path(tempfile.gettempdir()) / "rawselect_m1a"
OUT_JSON = REPO / "benchmarks" / "results" / "m1a_multicam_dng.json"
SEED = 20261206
RAW_EXTS = {"arw", "nef", "rw2", "dng", "cr2", "cr3", "raf", "orf", "pef"}


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Bucket:
    name: str
    ext: str
    n: int
    roots: tuple[tuple[Path, tuple[str, ...]], ...]    # (root, year subdirs; () = whole root)


BUCKETS = (
    Bucket("dng_old_2016_2017", "dng", 40, ((NAS_ROOT, ("2016", "2017")),)),
    Bucket("dng_recent_2023_2026", "dng", 50, ((NAS_ROOT, ("2023", "2024", "2025", "2026")),)),
    Bucket("arw_2025_2026", "arw", 50, ((LOCAL_2025, ()), (NAS_ROOT, ("2026",)))),
    Bucket("rw2", "rw2", 35, ((NAS_ROOT, ()),)),
    Bucket("nef", "nef", 35, ((NAS_ROOT, ()),)),
    Bucket("hif", "hif", 20, ((NAS_ROOT, ()),)),
)


def _walk_files(top: Path) -> list[Path]:
    out: list[Path] = []
    for root, dirs, files in os.walk(top):
        dirs[:] = sorted(d for d in dirs if "immich" not in d.lower() and not d.startswith("."))
        out.extend(Path(root) / f for f in sorted(files) if not f.startswith("."))
    return out


def _spread(files: list[Path], n: int, rng: random.Random) -> list[Path]:
    """n files spread over folders: shuffle each folder, then deal round-robin."""
    by_dir: dict[Path, list[Path]] = collections.defaultdict(list)
    for f in files:
        by_dir[f.parent].append(f)
    dirs = sorted(by_dir)
    rng.shuffle(dirs)
    for d in dirs:
        rng.shuffle(by_dir[d])
    out: list[Path] = []
    while len(out) < n and any(by_dir.values()):
        for d in dirs:
            if by_dir[d] and len(out) < n:
                out.append(by_dir[d].pop())
    return out


def sample_buckets(index: dict[Path, list[Path]]) -> dict[str, list[Path]]:
    rng = random.Random(SEED)
    out: dict[str, list[Path]] = {}
    for b in BUCKETS:
        strata: list[list[Path]] = []
        for root, years in b.roots:
            files = [f for f in index[root] if f.suffix.lower() == "." + b.ext]
            if years:
                for y in years:
                    strata.append([f for f in files if f.relative_to(root).parts[0] == y])
            else:
                strata.append(files)
        strata = [s for s in strata if s]
        per = [b.n // len(strata) + (1 if i < b.n % len(strata) else 0)
               for i in range(len(strata))]
        picked: list[Path] = []
        for s, k in zip(strata, per, strict=True):
            picked += _spread(s, k, rng)
        if len(picked) < b.n:                   # a short stratum: top up from the others
            rest = [f for s in strata for f in s if f not in set(picked)]
            picked += _spread(rest, b.n - len(picked), rng)
        out[b.name] = picked
    return out


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 1) if xs else None


def _rate(k: int, n: int) -> float | None:
    return round(100.0 * k / n, 1) if n else None


def _decode_jpeg_rgb(buf: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(buf, np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _gray_small(rgb: np.ndarray, long_side: int = 96) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def residual_rotation(preview_upright: np.ndarray, half_rgb: np.ndarray) -> tuple[int, float]:
    """Extra rot90 k (0..3, CCW) that best maps the already-rotated preview onto the half
    decode, by NCC of 96 px grey thumbnails; k == 0 means the orientation agrees. Returns
    (k, ncc margin of the winner over the runner-up)."""
    hh, hw = half_rgb.shape[:2]
    target = _gray_small(half_rgb)
    scores: list[tuple[float, int]] = []
    for k in range(4):
        rot = np.rot90(preview_upright, k)
        ph, pw = rot.shape[:2]
        if abs(pw / ph - hw / hh) > 0.12 * (hw / hh):
            continue
        cand = cv2.resize(_gray_small(rot), (target.shape[1], target.shape[0]),
                          interpolation=cv2.INTER_AREA)
        scores.append((_ncc(cand, target), k))
    if not scores:
        return -1, 0.0
    scores.sort(reverse=True)
    margin = scores[0][0] - (scores[1][0] if len(scores) > 1 else -1.0)
    return scores[0][1], round(margin, 3)


def _orientation_of(w: int, h: int) -> str:
    return "portrait" if h > w * 1.02 else "landscape" if w > h * 1.02 else "square"


def _libraw_thumb(path: Path) -> dict:
    """LibRaw's own pick of the largest embedded thumbnail: the oracle for the header scan.
    Also where in the file it sits, and what reading + decoding it to ~1616 px costs."""
    t0 = time.perf_counter()
    try:
        with rawpy.imread(str(path)) as raw:
            th = raw.extract_thumb()
    except Exception as e:  # noqa: BLE001 -- LibRawError zoo, or not a RAW at all
        return {"ok": False, "error": type(e).__name__}
    ms = round(1000 * (time.perf_counter() - t0), 1)
    if th.format != rawpy.ThumbFormat.JPEG:
        arr = th.data
        return {"ok": True, "format": "bitmap", "w": int(arr.shape[1]),
                "h": int(arr.shape[0]), "bytes": int(arr.nbytes), "extract_ms": ms}
    data = bytes(th.data)
    dims = pe._jpeg_size(data[:65536])
    # LibRaw prepends its own EXIF APP1 to the stream, so anchor on the tail instead
    tail = min(4096, len(data))
    pos = path.read_bytes().find(data[-tail:])
    end = pos + tail if pos >= 0 else -1
    offset = max(0, end - len(data)) if end >= 0 else -1
    t0 = time.perf_counter()
    img = _decode_reduced(data, dims)
    return {"ok": True, "format": "jpeg", "w": dims[0] if dims else None,
            "h": dims[1] if dims else None, "bytes": len(data), "extract_ms": ms,
            "offset_mb": round(offset / 1e6, 2) if offset >= 0 else None,
            "end_mb": round(end / 1e6, 2) if end >= 0 else None,
            "decode_1616_ms": round(1000 * (time.perf_counter() - t0), 1)
            if img is not None else None}


def _decode_reduced(jpeg: bytes, dims: tuple[int, int] | None,
                    long_side: int = 1616) -> np.ndarray | None:
    """RGB JPEG decode at the largest DCT reduction (1/2, 1/4, 1/8) that stays >= long_side,
    then INTER_AREA down to long_side. This is what a full-res preview costs to use."""
    flag = cv2.IMREAD_COLOR
    if dims:
        for f, red in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4),
                       (2, cv2.IMREAD_REDUCED_COLOR_2)):
            if max(dims) / f >= long_side:
                flag = red
                break
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), flag | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    s = long_side / max(h, w)
    if s < 1.0:
        bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _rw2_ifd0(path: Path) -> dict:
    """Make / Model / Orientation of a Panasonic RW2: TIFF with magic 0x55 ('IIU'), which
    Pillow (and so extract_exif_fallback) rejects. Minimal IFD0 walk on the header."""
    with open(path, "rb") as fh:
        buf = fh.read(262_144)
    if buf[:4] != b"IIU\x00":
        return {}
    out: dict = {}
    off = struct.unpack("<I", buf[4:8])[0]
    n = struct.unpack("<H", buf[off:off + 2])[0]
    for k in range(n):
        tag, typ, cnt, val = struct.unpack("<HHII", buf[off + 2 + 12 * k:off + 14 + 12 * k])
        if tag in (0x010F, 0x0110) and typ == 2:
            raw = buf[val:val + cnt] if cnt > 4 else struct.pack("<I", val)[:cnt]
            out["make" if tag == 0x010F else "model"] = raw.rstrip(b"\0").decode("latin1")
        elif tag == 0x0112 and typ == 3:
            out["orientation"] = val & 0xFFFF
    return out


def _head_audit(path: Path, head_bytes: int, chosen: tuple[int, int] | None,
                raw_aspect: float | None) -> dict:
    """Re-run the extractor's candidate logic on the same head to see what it rejected."""
    with open(path, "rb") as fh:
        buf = fh.read(head_bytes)
    segs = pe._segments(buf)
    sizes = [pe._jpeg_size(s) for s in segs]
    counts = collections.Counter(d for d in sizes if d)
    tiles = {d for d, c in counts.items() if c >= pe.TILE_REPEATS} | {pe.TILE_DIMS}
    skipped_tiles = [d for d in counts if d in tiles]
    suspect_false_skip = []
    for d in skipped_tiles:
        if d[0] >= 1000 and raw_aspect and abs(max(d) / min(d) - raw_aspect) < 0.05:
            suspect_false_skip.append(f"{d[0]}x{d[1]}")
    leak = bool(chosen) and (chosen in tiles or counts.get(chosen, 0) >= 2)
    return {"n_soi_segments": len(segs), "distinct_sizes": len(counts),
            "tile_sizes": sorted(f"{d[0]}x{d[1]}x{counts[d]}" for d in skipped_tiles),
            "suspect_false_skip": suspect_false_skip, "tile_leak": leak}


# ---------------------------------------------------------------------------
# part 1: per-file audit
# ---------------------------------------------------------------------------

def audit_file(src: Path, bucket: str) -> dict:
    rec: dict = {"bucket": bucket, "path": str(src), "ext": src.suffix.lower().lstrip(".")}
    SCRATCH.mkdir(parents=True, exist_ok=True)
    local = SCRATCH / f"probe{src.suffix.lower()}"
    t0 = time.perf_counter()
    shutil.copyfile(src, local)                 # read-only on the library; work on a copy
    rec["copy_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    rec["file_mb"] = round(local.stat().st_size / 1e6, 2)
    try:
        _audit_local(local, rec)
    finally:
        local.unlink(missing_ok=True)
    return rec


def _audit_local(path: Path, rec: dict) -> None:
    # EXIF / colour space
    t0 = time.perf_counter()
    ex = extract_exif_fallback(path)
    rec["exif_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    rec["make"], rec["model"] = ex.camera_make, ex.camera_model
    rec["exif_fallback_has_camera"] = bool(ex.camera_make or ex.camera_model)
    rec["software"] = ex.raw_tags.get("IFD0:Software")
    rec["colorspace"] = str(detect_raw_colorspace(path))
    rec["colorspace_fallback"] = str(ex.colorspace)
    exif_orient = ex.raw_tags.get("IFD0:Orientation")
    if not rec["exif_fallback_has_camera"] and path.suffix.lower() == ".rw2":
        rw2 = _rw2_ifd0(path)                   # benchmark-side parse, see _rw2_ifd0
        rec["make"], rec["model"] = rw2.get("make"), rw2.get("model")
        exif_orient = rw2.get("orientation")
    rec["exif_orientation"] = exif_orient
    rec["exif_flip"] = exif_to_flip(exif_orient) if exif_orient is not None else None
    rec["fallback_flip"] = ex.orient_flip      # from rawpy sizes.flip
    rec["raw_w"], rec["raw_h"] = ex.raw_width, ex.raw_height
    raw_aspect = (max(ex.raw_width, ex.raw_height) / min(ex.raw_width, ex.raw_height)
                  if ex.raw_width and ex.raw_height else None)

    # embedded preview
    t0 = time.perf_counter()
    try:
        prev = pe.extract_embedded_preview(path)
        rec["preview_error"] = None
    except Exception as e:  # noqa: BLE001 -- the audit records every failure mode
        prev, rec["preview_error"] = None, f"{type(e).__name__}: {e}"[:120]
    rec["preview_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    rec["preview_ok"] = prev is not None
    if prev is not None:
        rec["preview_w"], rec["preview_h"] = prev.width, prev.height
        rec["preview_kb"] = round(len(prev.jpeg_bytes) / 1024, 1)
        rec["head_bytes"] = prev.head_bytes_read
        rec["preview_full_res"] = bool(
            ex.raw_width and max(prev.width, prev.height) >= 0.9 * max(ex.raw_width,
                                                                       ex.raw_height))
        rec["preview_aspect_ok"] = bool(
            raw_aspect and abs(max(prev.width, prev.height) / min(prev.width, prev.height)
                               - raw_aspect) < 0.05)
        rec["head_audit"] = _head_audit(path, prev.head_bytes_read,
                                        (prev.width, prev.height), raw_aspect)
    else:
        rec["head_audit"] = _head_audit(path, pe.ESCALATED_HEADS[-1], None, raw_aspect)
    rec["libraw_thumb"] = _libraw_thumb(path)
    lt = rec["libraw_thumb"]
    if lt.get("ok") and lt.get("w") and lt.get("h"):
        area = prev.width * prev.height if prev else 0
        rec["libraw_thumb_bigger"] = lt["w"] * lt["h"] > area * 1.01
        rec["libraw_thumb_full_res"] = bool(
            ex.raw_width and max(lt["w"], lt["h"]) >= 0.9 * max(ex.raw_width, ex.raw_height))

    # half decode
    t0 = time.perf_counter()
    try:
        half = decode_raw_half(path)
        rec["half_error"] = None
    except Exception as e:  # noqa: BLE001 -- the audit records every failure mode
        half, rec["half_error"] = None, f"{type(e).__name__}: {e}"[:120]
    rec["half_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    rec["half_ok"] = half is not None
    if half is None:
        return
    rec["half_w"], rec["half_h"], rec["libraw_flip"] = half.width, half.height, half.raw_flip

    # orientation parity: preview rotated by each flip source vs the (upright) half decode
    if prev is not None:
        prgb = _decode_jpeg_rgb(prev.jpeg_bytes)
        for tag, flip in (("exif", rec["exif_flip"]), ("libraw", half.raw_flip)):
            if flip is None:
                rec[f"orient_{tag}"] = None
                continue
            up = rotate_ndarray(prgb, flip)
            k, margin = residual_rotation(up, half.rgb)
            rec[f"orient_{tag}"] = {
                "aspect_match": _orientation_of(up.shape[1], up.shape[0])
                == _orientation_of(half.width, half.height),
                "residual_k": k, "ncc_margin": margin}


def summarize_part1(records: list[dict]) -> dict:
    out: dict = {}
    by_bucket: dict[str, list[dict]] = collections.defaultdict(list)
    for r in records:
        by_bucket[r["bucket"]].append(r)
    for name, rs in by_bucket.items():
        n = len(rs)
        ok = [r for r in rs if r["preview_ok"]]
        half_ok = [r for r in rs if r["half_ok"]]
        dims = collections.Counter(
            f"{max(r['preview_w'], r['preview_h'])}x{min(r['preview_w'], r['preview_h'])}"
            for r in ok)
        heads = collections.Counter(str(r["head_bytes"]) for r in ok)
        kb = [r["preview_kb"] for r in ok]
        cams: dict[str, dict] = {}
        for r in rs:
            cam = f"{r['make'] or '?'} | {r['model'] or '?'}"
            c = cams.setdefault(cam, {"n": 0, "adobe_rgb": 0, "srgb": 0, "flips": {},
                                      "exif_vs_libraw_flip_disagree": 0,
                                      "orient_bad_exif": 0, "orient_bad_libraw": 0,
                                      "software": {}})
            c["n"] += 1
            c["adobe_rgb" if r["colorspace"] == PreviewColorSpace.ADOBE_RGB else "srgb"] += 1
            fk = f"exif{r['exif_orientation']}/libraw{r.get('libraw_flip')}"
            c["flips"][fk] = c["flips"].get(fk, 0) + 1
            sw = str(r["software"])[:40]
            c["software"][sw] = c["software"].get(sw, 0) + 1
            if (r.get("libraw_flip") is not None and r["exif_flip"] is not None
                    and r["exif_flip"] != r["libraw_flip"]):
                c["exif_vs_libraw_flip_disagree"] += 1
            for tag in ("exif", "libraw"):
                o = r.get(f"orient_{tag}")
                if o and (not o["aspect_match"] or o["residual_k"] not in (0, -1)):
                    c[f"orient_bad_{tag}"] += 1
        lat = [r["half_ms"] for r in half_ok]
        out[name] = {
            "n": n,
            "preview_success_pct": _rate(len(ok), n),
            "preview_ge1000_pct": _rate(sum(max(r["preview_w"], r["preview_h"]) >= 1000
                                            for r in ok), n),
            "preview_full_res_n": sum(r["preview_full_res"] for r in ok),
            "preview_dims": dict(dims.most_common()),
            "head_bytes": dict(heads.most_common()),
            "preview_kb_median": _pct(kb, 50), "preview_kb_p95": _pct(kb, 95),
            "preview_ms_median": _pct([r["preview_ms"] for r in rs], 50),
            "preview_aspect_mismatch_n": sum(not r["preview_aspect_ok"] for r in ok),
            "tile_leak_n": sum(r["head_audit"]["tile_leak"] for r in rs),
            "suspect_false_skip_n": sum(bool(r["head_audit"]["suspect_false_skip"]) for r in rs),
            "tile_sets_seen_n": sum(bool(r["head_audit"]["tile_sizes"]) for r in rs),
            "libraw_thumb_ok_pct": _rate(sum(r["libraw_thumb"].get("ok", False) for r in rs), n),
            "libraw_thumb_bigger_n": sum(bool(r.get("libraw_thumb_bigger")) for r in rs),
            "libraw_thumb_full_res_n": sum(bool(r.get("libraw_thumb_full_res")) for r in rs),
            "libraw_thumb_offset_mb_median": _pct(
                [r["libraw_thumb"]["offset_mb"] for r in rs
                 if r["libraw_thumb"].get("offset_mb") is not None], 50),
            "libraw_thumb_end_mb_p95": _pct(
                [r["libraw_thumb"]["end_mb"] for r in rs
                 if r["libraw_thumb"].get("end_mb") is not None], 95),
            "libraw_thumb_within_16mb_n": sum(
                (r["libraw_thumb"].get("end_mb") or 99) <= 16.0 for r in rs),
            "libraw_thumb_extract_ms_median": _pct(
                [r["libraw_thumb"]["extract_ms"] for r in rs if r["libraw_thumb"].get("ok")], 50),
            "libraw_thumb_decode_1616_ms_median": _pct(
                [r["libraw_thumb"]["decode_1616_ms"] for r in rs
                 if r["libraw_thumb"].get("decode_1616_ms") is not None], 50),
            "exif_fallback_no_camera_n": sum(not r["exif_fallback_has_camera"] for r in rs),
            "libraw_thumb_dims": dict(collections.Counter(
                f"{r['libraw_thumb']['w']}x{r['libraw_thumb']['h']}"
                for r in rs if r["libraw_thumb"].get("ok")).most_common(6)),
            "half_success_pct": _rate(len(half_ok), n),
            "half_dims": dict(collections.Counter(
                f"{r['half_w']}x{r['half_h']}" for r in half_ok).most_common(6)),
            "half_ms_median": _pct(lat, 50), "half_ms_p95": _pct(lat, 95),
            "file_mb_median": _pct([r["file_mb"] for r in rs], 50),
            "errors": dict(collections.Counter(
                r["half_error"].split(":")[0] for r in rs if r["half_error"])),
            "cameras": cams,
        }
    return out


# ---------------------------------------------------------------------------
# HIF census
# ---------------------------------------------------------------------------

def hif_census(nas_files: list[Path]) -> dict:
    """Are the HIFs RAW+HIF companions (same folder + stem) or standalone shots?"""
    stems: dict[tuple[Path, str], set[str]] = collections.defaultdict(set)
    stems_any: dict[str, set[str]] = collections.defaultdict(set)
    for f in nas_files:
        e = f.suffix.lower().lstrip(".")
        stems[(f.parent, f.stem.lower())].add(e)
        stems_any[f.stem.lower()].add(e)
    hifs = [f for f in nas_files if f.suffix.lower() == ".hif"]
    same_dir = collections.Counter()
    for f in hifs:
        mates = stems[(f.parent, f.stem.lower())] & RAW_EXTS
        same_dir["+".join(sorted(mates)) or "standalone"] += 1
    stray_ext = collections.Counter(f.suffix.lower() for f in nas_files
                                    if "_xmp" in f.suffix.lower())
    return {"n_hif": len(hifs),
            "folders": dict(collections.Counter(f.parent.name for f in hifs)),
            "raw_mate_in_same_folder": dict(same_dir),
            "stem_has_raw_anywhere_on_nas": sum(bool(stems_any[f.stem.lower()] & RAW_EXTS)
                                                for f in hifs),
            "odd_xmp_suffixes": dict(stray_ext)}


def hif_decoders(path: Path) -> dict:
    """What can open a .HIF today in this venv, without pillow-heif?"""
    out: dict = {}
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    out["cv2_imread"] = None if img is None else f"{img.shape[1]}x{img.shape[0]}"
    try:
        from PIL import Image
        with Image.open(path) as im:
            out["pillow"] = f"{im.width}x{im.height}"
    except Exception as e:  # noqa: BLE001 -- Pillow raises a zoo of types
        out["pillow"] = type(e).__name__
    try:
        import pillow_heif  # noqa: F401
        out["pillow_heif_installed"] = True
    except ImportError:
        out["pillow_heif_installed"] = False
    with open(path, "rb") as fh:
        head = fh.read(64)
    out["ftyp"] = head[4:12].decode("latin1", "replace")
    return out


# ---------------------------------------------------------------------------
# part 2: ARW vs LR-DNG twins
# ---------------------------------------------------------------------------

def _half_rgb(path: Path, auto_bright: bool) -> np.ndarray:
    with rawpy.imread(str(path)) as raw:
        return np.ascontiguousarray(raw.postprocess(
            half_size=True, use_camera_wb=True, no_auto_bright=not auto_bright, output_bps=8))


def _tile_sharpness(rgb: np.ndarray, grid: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(laplacian variance, tenengrad mean) per tile of a grid x grid split, row-major."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ten = gx * gx + gy * gy
    h, w = g.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    lv, tv = [], []
    for r in range(grid):
        for c in range(grid):
            sl = (slice(ys[r], ys[r + 1]), slice(xs[c], xs[c + 1]))
            lv.append(float(lap[sl].var()))
            tv.append(float(ten[sl].mean()))
    return np.array(lv), np.array(tv)


def _exposure(rgb: np.ndarray) -> dict:
    # Luma-based clipping: a per-channel rule would count Adobe RGB -> sRGB gamut clipping of
    # saturated colours as crushed shadows.
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {"mean": float(y.mean()),
            "clip_hi": float((y >= 250).mean() * 100),      # % pixels, luma >= 250
            "clip_lo": float((y <= 5).mean() * 100),        # % pixels, luma <= 5
            "chan_hi": float((rgb.max(axis=2) >= 254).mean() * 100)}


def _upright_preview(path: Path) -> tuple[np.ndarray, int, int, str]:
    prev = pe.extract_embedded_preview(path)
    if prev is None:
        raise RuntimeError(f"no embedded preview in {path.name}")
    rgb = _decode_jpeg_rgb(prev.jpeg_bytes)
    cs = detect_raw_colorspace(path)
    if cs == PreviewColorSpace.ADOBE_RGB:
        rgb = adobergb_to_srgb_rgb(rgb)
    with rawpy.imread(str(path)) as raw:
        flip = int(raw.sizes.flip)
    return rotate_ndarray(rgb, flip), prev.width, prev.height, str(cs)


def find_twins(n: int) -> list[tuple[Path, Path]]:
    files = {f.name.lower(): f for f in TWIN_DIR.iterdir() if f.is_file()}
    stems = sorted({Path(k).stem for k in files if k.endswith(".arw")}
                   & {Path(k).stem for k in files if k.endswith(".dng")})
    if len(stems) > n:                          # evenly spaced through the shoot
        stems = [stems[round(i * (len(stems) - 1) / (n - 1))] for i in range(n)]
    return [(files[s + ".arw"], files[s + ".dng"]) for s in stems]


SOURCES = ("arw_embedded", "dng_embedded", "dng_fullres_embedded", "dng_half_rendered",
           "dng_half_rendered_nab", "arw_half_nab")


def twin_audit(pairs: list[tuple[Path, Path]]) -> dict:
    rows: list[dict] = []
    for i, (arw, dng) in enumerate(pairs):
        t0 = time.perf_counter()
        gt = decode_raw_half(arw).rgb                           # ground truth, M0 params
        imgs = {"arw_half": gt}
        imgs["arw_embedded"], aw, ah, acs = _upright_preview(arw)
        imgs["dng_embedded"], dw, dh, dcs = _upright_preview(dng)
        dhalf = decode_raw_half(dng).rgb
        jpg, _, _ = render_preview_from_half(dhalf)
        imgs["dng_half_rendered"] = _decode_jpeg_rgb(jpg)
        jpg, _, _ = render_preview_from_half(_half_rgb(dng, auto_bright=False))
        imgs["dng_half_rendered_nab"] = _decode_jpeg_rgb(jpg)
        jpg, _, _ = render_preview_from_half(_half_rgb(arw, auto_bright=False))
        imgs["arw_half_nab"] = _decode_jpeg_rgb(jpg)
        with rawpy.imread(str(dng)) as raw:
            th, dflip = raw.extract_thumb(), int(raw.sizes.flip)
        tdims = pe._jpeg_size(bytes(th.data[:65536])) if th.format == rawpy.ThumbFormat.JPEG \
            else None
        full = _decode_reduced(bytes(th.data), tdims) if tdims else None
        if full is not None:
            imgs["dng_fullres_embedded"] = rotate_ndarray(full, dflip)
        row: dict = {"stem": arw.stem, "arw_preview": f"{aw}x{ah}", "arw_cs": acs,
                     "dng_preview": f"{dw}x{dh}", "dng_cs": dcs,
                     "dng_libraw_thumb": f"{tdims[0]}x{tdims[1]}" if tdims else None,
                     "gt_size": f"{gt.shape[1]}x{gt.shape[0]}"}
        for k in ("arw_embedded", "dng_embedded", "dng_fullres_embedded"):
            if k in imgs:
                row[f"orient_residual_k_{k}"] = residual_rotation(imgs[k], gt)[0]
        for k, im in imgs.items():
            lap, ten = _tile_sharpness(im)
            row[k] = {"size": f"{im.shape[1]}x{im.shape[0]}",
                      "lap_tiles": lap.round(2).tolist(), "ten_tiles": ten.round(1).tolist(),
                      **{e: round(v, 3) for e, v in _exposure(im).items()}}
        rows.append(row)
        print(f"  twin {i + 1:2d}/{len(pairs)} {arw.stem}  {time.perf_counter() - t0:.1f}s",
              flush=True)
    return {"rows": rows, "summary": summarize_twins(rows)}


def _rho(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    r = spearmanr(a, b).statistic
    return None if math.isnan(r) else round(float(r), 3)


def summarize_twins(rows: list[dict]) -> dict:
    out: dict = {"n_pairs": len(rows)}
    out["orientation_residual_nonzero"] = {
        k: sum(r.get(f"orient_residual_k_{k}", 0) != 0 for r in rows)
        for k in ("arw_embedded", "dng_embedded", "dng_fullres_embedded")}
    sharp: dict = {}
    for src in SOURCES:
        rs = [r for r in rows if src in r]
        s: dict = {"n": len(rs)}
        for metric, key in (("laplacian", "lap_tiles"), ("tenengrad", "ten_tiles")):
            gt_max = [max(r["arw_half"][key]) for r in rs]
            gt_med = [float(np.median(r["arw_half"][key])) for r in rs]
            sr_max = [max(r[src][key]) for r in rs]
            sr_med = [float(np.median(r[src][key])) for r in rs]
            within = [_rho(r[src][key], r["arw_half"][key]) for r in rs]
            within = [w for w in within if w is not None]
            top_hit = sum(int(np.argmax(r[src][key]) == np.argmax(r["arw_half"][key]))
                          for r in rs)
            s[metric] = {
                "across_images_rho_max_tile": _rho(sr_max, gt_max),
                "across_images_rho_median_tile": _rho(sr_med, gt_med),
                "within_image_tile_rho_mean": round(statistics.fmean(within), 3)
                if within else None,
                "sharpest_tile_agree_pct": _rate(top_hit, len(rs)),
            }
        sharp[src] = s
    out["sharpness_vs_arw_half"] = sharp

    metrics = ("mean", "clip_hi", "clip_lo", "chan_hi")
    expo: dict = {}
    for src in (*SOURCES, "arw_half"):
        rs = [r for r in rows if src in r]
        if not rs:
            continue
        e: dict = {"abs": {m: round(statistics.median(r[src][m] for r in rs), 3)
                           for m in metrics}}
        for ref in ("arw_embedded", "arw_half"):
            if ref == src:
                continue
            e[f"delta_vs_{ref}"] = {
                m: {"median": round(statistics.median(r[src][m] - r[ref][m] for r in rs), 3),
                    "mean_abs": round(statistics.fmean(abs(r[src][m] - r[ref][m])
                                                       for r in rs), 3)}
                for m in metrics}
        expo[src] = e
    out["exposure"] = expo
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _print_part1(summary: dict) -> None:
    print("\n== Part 1: format census ==")
    hdr = (f"{'bucket':24s} {'n':>3s} {'prev%':>6s} {'>=1000':>6s} {'full':>4s} {'leak':>4s} "
           f"{'fskip':>5s} {'LRbig':>5s} {'LRfull':>6s} {'LRoffMB':>7s} {'half%':>6s} {'ms50':>7s} "
           f"{'ms95':>7s}  top dims")
    print(hdr)
    for name, s in summary.items():
        dims = ", ".join(f"{k}:{v}" for k, v in list(s["preview_dims"].items())[:3])
        print(f"{name:24s} {s['n']:3d} {s['preview_success_pct']!s:>6s} "
              f"{s['preview_ge1000_pct']!s:>6s} {s['preview_full_res_n']:4d} "
              f"{s['tile_leak_n']:4d} {s['suspect_false_skip_n']:5d} "
              f"{s['libraw_thumb_bigger_n']:5d} {s['libraw_thumb_full_res_n']:6d} "
              f"{s['libraw_thumb_offset_mb_median']!s:>7s} {s['half_success_pct']!s:>6s} "
              f"{s['half_ms_median']!s:>7s} {s['half_ms_p95']!s:>7s}  {dims}")
    print("\ncameras (n, AdobeRGB, flips, exif/libraw flip disagree, bad orient exif/libraw):")
    for name, s in summary.items():
        for cam, c in s["cameras"].items():
            print(f"  {name:22s} {cam:40s} n={c['n']:2d} adobe={c['adobe_rgb']:2d} "
                  f"flips={c['flips']} disagree={c['exif_vs_libraw_flip_disagree']} "
                  f"bad={c['orient_bad_exif']}/{c['orient_bad_libraw']}")


def _print_part2(s: dict) -> None:
    print(f"\n== Part 2: ARW vs LR-DNG twins (n={s['n_pairs']}) ==")
    print(f"{'source':24s} {'lap rho max':>11s} {'lap rho med':>11s} {'lap within':>10s} "
          f"{'ten rho max':>11s} {'ten within':>10s} {'top tile%':>9s}")
    for src, m in s["sharpness_vs_arw_half"].items():
        lp, tn = m["laplacian"], m["tenengrad"]
        print(f"{src:24s} {lp['across_images_rho_max_tile']!s:>11s} "
              f"{lp['across_images_rho_median_tile']!s:>11s} "
              f"{lp['within_image_tile_rho_mean']!s:>10s} "
              f"{tn['across_images_rho_max_tile']!s:>11s} "
              f"{tn['within_image_tile_rho_mean']!s:>10s} "
              f"{lp['sharpest_tile_agree_pct']!s:>9s}")
    print(f"\n{'source':24s} {'mean':>6s} {'clip_hi%':>8s} {'clip_lo%':>8s}  "
          f"{'d_mean vs ARW emb':>17s} {'d_clip_hi':>9s}")
    for src, e in s["exposure"].items():
        d = e.get("delta_vs_arw_embedded")
        dm = f"{d['mean']['median']:+.1f}" if d else "--"
        dh = f"{d['clip_hi']['median']:+.2f}" if d else "--"
        print(f"{src:24s} {e['abs']['mean']:6.1f} {e['abs']['clip_hi']:8.2f} "
              f"{e['abs']['clip_lo']:8.2f}  {dm:>17s} {dh:>9s}")


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""      # two GPU jobs share the 5080: stay off it
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--twins", type=int, default=40)
    ap.add_argument("--scale", type=float, default=1.0, help="shrink every bucket (smoke runs)")
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    args = ap.parse_args()
    cv2.setNumThreads(4)
    t_start = time.perf_counter()

    print("indexing libraries ...", flush=True)
    index = {NAS_ROOT: _walk_files(NAS_ROOT), LOCAL_2025: _walk_files(LOCAL_2025)}
    ext_census = {str(root): dict(collections.Counter(
        f.suffix.lower() for f in files).most_common()) for root, files in index.items()}
    samples = sample_buckets(index)
    if args.scale < 1.0:
        samples = {k: v[:max(1, round(len(v) * args.scale))] for k, v in samples.items()}

    records: list[dict] = []
    total = sum(len(v) for v in samples.values())
    for name, files in samples.items():
        for f in files:
            rec = audit_file(f, name)
            records.append(rec)
            print(f"  [{len(records):3d}/{total}] {name:22s} {f.name:16s} "
                  f"prev={rec.get('preview_w')}x{rec.get('preview_h')} "
                  f"half={rec['half_ok']} {rec['half_ms']:.0f}ms", flush=True)
    part1 = summarize_part1(records)

    hif_files = samples.get("hif", [])
    hif = {"census": hif_census(index[NAS_ROOT]),
           "decoders": [hif_decoders(f) for f in hif_files[:5]],
           "scanner_note": "scan_directory() keeps a .hif only as a companion of a RAW/DNG "
                           "with the same (rel_dir, stem); standalone HIFs are not ingested"}

    pairs = find_twins(args.twins)
    print(f"\ntwin audit: {len(pairs)} ARW+DNG pairs from {TWIN_DIR}", flush=True)
    part2 = twin_audit(pairs)

    result = {
        "benchmark": "m1a_multicam_dng",
        "seed": SEED,
        "rawpy": rawpy.__version__, "libraw": ".".join(map(str, rawpy.libraw_version)),
        "opencv": cv2.__version__,
        "exif_source": "extract_exif_fallback (no exiftool on PATH)",
        "decode_latency_note": "decode_raw_half wall-clock on a local %TEMP% copy, CPU, "
                               "sequential; NAS transfer time is reported separately as copy_ms",
        "library_ext_census": ext_census,
        "part1_buckets": part1,
        "hif": hif,
        "part2_twins": {"dir": str(TWIN_DIR), "summary": part2["summary"],
                        "pairs": [{k: v for k, v in r.items() if not isinstance(v, dict)}
                                  for r in part2["rows"]]},
        "files": records,
        "runtime_s": round(time.perf_counter() - t_start, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1, default=str)

    _print_part1(part1)
    print("\nHIF:", json.dumps(hif["census"], ensure_ascii=False))
    for d in hif["decoders"]:
        print("  ", d)
    _print_part2(part2["summary"])
    print(f"\nsaved {args.out}  ({result['runtime_s']} s)")


if __name__ == "__main__":
    main()
