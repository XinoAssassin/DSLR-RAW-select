#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DSLR RAW screening pipeline -- S0..S8 from HANDOVER.md section 6.

    S0  Lightroom catalog, read-only  -> worklist + captureTime  (no NAS walk)
    S1  header-only embedded JPEG     -> preview in ~1-2 MB, no decode
    S2  SQLite index + preview cache  -> a file is never read twice
    S3  cheap CV                      -> Laplacian variance, clipping
    S4  DINOv2-S + captureTime        -> burst grouping
    S5  IQA/aesthetics wide pass      -> rank WITHIN a burst, never by absolute score
    S6  rawpy half_size re-read       -> focus + aesthetics on finalists ONLY
    S7  VLM on near-ties              -> optional, off by default
    S8  XMP sidecar                   -> Lightroom picks the result up directly

Deviations from HANDOVER section 6, each forced by a measurement in analysis.json /
exp2_scores.json / exp4_scores.json (n=426, 31 shoots) rather than by preference:

  1. The preview source is the **ARW even when a DNG twin exists**. HANDOVER says prefer
     the DNG. Measured: the ARW preview is 1616x1080, the LR DNG preview only 1024x683
     (exp4 4c ii, n=1371 DNG), and the DNG preview scores 1.486x higher on BRISQUE than
     the ARW preview from the same shot (exp4 4c iv, n=24 twins). The DNG stays the
     *identity* and the XMP target -- that part of the rule is followed -- but decoding
     the smaller, more processed preview would cost ranking fidelity for nothing.
  2. S4 keeps the preview but HANDOVER's justification ("preview AUC 0.961 vs 0.933") did
     NOT replicate: at n=426 all three variants are 0.877-0.880 (exp3). Preview is kept
     because it is equal and 100x cheaper, not because it is better.
  3. S5 ranks with **nima**, not topiq_nr. At n=24 topiq_nr led (rho 0.923); at n=426 it is
     the *worst* of five (0.818) and nima the best (0.922). The n=24 ordering was noise.
  4. S6 is mandatory, not just "for finalists": measured focus sensitivity at sigma=1.0
     full-res px is 0.350 (half) vs 1.000 (preview) -- the preview is blind there.
  5. S6 uses half_size (312 ms ARW / 1215 ms DNG at n=426) rather than full (1229/2099 ms):
     half ranks focus with rho 0.999 vs full, so full is pure waste.
  6. De-dup: perceptual hashes are NOT used for duplicate detection. Measured: burst-
     adjacent frames (genuinely different shots) reach Hamming distance 0, so no threshold
     separates "same shot twice" from "next frame of the same subject" (exp4 4b, n=426).
     Exact duplicates are found by content hash instead, and the census found 0 groups in
     6,931 files -- there is nothing to de-duplicate.

Usage:
    python tools/rawscreener.py index    --catalog <lrcat> --out <cache>
    python tools/rawscreener.py preview  --limit 200
    python tools/rawscreener.py cv
    python tools/rawscreener.py embed
    python tools/rawscreener.py score
    python tools/rawscreener.py finalize --frac 0.15
    python tools/rawscreener.py run      --shoot 2025-05-17        # all of the above
    python tools/rawscreener.py xmp      --dry-run
    python tools/rawscreener.py report
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sqlite3
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# console + paths
# ---------------------------------------------------------------------------

try:  # this box's default console is GBK/cp936 -> mojibake without this
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = os.environ.get("DSLR_SRC", r"D:\Pictures\DSLRs\2025")
DEFAULT_CACHE = os.environ.get("DSLR_CACHE", r"D:\rawscreen_cache")
DEFAULT_CATALOG = os.environ.get(
    "DSLR_LRCAT", r"C:\Users\phnjs\Pictures\Lightroom\Lightroom Catalog-v13-3.lrcat")

SOI = b"\xff\xd8\xff"
EOI = b"\xff\xd9"
# A7R3 previews sit at ~0.14 MB; LR DNGs at ~0.35 MB. 1.5 MB covers both with margin.
HEAD_BYTES = 1_500_000
DNG_HEAD_BYTES = 2_500_000   # LR DNG previews sit up to ~2.5 MB in (HANDOVER 3.2)
# 34 of 5,530 ARW (0.6%) keep the preview past 1 MB -- they need a second, larger read.
ESCALATED_HEADS = (4_000_000, 16_000_000)
# Bump when extract_preview can return different pixels for the same file; `preview` then
# redoes older rows. 2 = DNG 2.5 MB head + tile-set skip (v1 returned 512x448 tiles).
PREVIEW_VERSION = 2
TILE_DIMS = (512, 448)         # LR DNG tile size: never a preview

APPROX_BOOST = 7968 / 1616.0   # preview px -> full-res px, 42 MP A7R3

MIN_FACE_PX = 250              # EXP 5d: below this, no pass can judge eyes
BURST_GAP_S = 2.0              # EXP: real bursts are <=2 s apart (Lightroom captureTime)
BURST_COS = 0.55               # EXP 3c: same-burst sim 0.934 vs 0.355 different-burst

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
  id             INTEGER PRIMARY KEY,
  shoot          TEXT,            -- '2025-05-17'
  base           TEXT,            -- basename, NO extension: the de-dup key
  src_path       TEXT NOT NULL,   -- file the pixels came from (ARW preferred)
  src_ext        TEXT,            -- 'arw' | 'dng'
  target_path    TEXT,            -- file an XMP goes next to (the DNG if it exists)
  dng_path       TEXT,
  arw_path       TEXT,
  bytes          INTEGER,
  capture_time   TEXT,            -- ISO, from the LR catalog
  capture_epoch  REAL,
  content_sha1   TEXT,
  prev_w         INTEGER, prev_h INTEGER,
  prev_cache     TEXT,            -- path to cached preview JPEG
  prev_bytes     INTEGER,
  head_read      INTEGER,         -- how many header bytes S1 needed
  orient         INTEGER,         -- rawpy sizes.flip
  orient_src     TEXT,
  t_index        REAL, t_preview REAL, t_cv REAL, t_embed REAL, t_iqa REAL, t_half REAL,
  lapvar_prev    REAL, clip_hi_prev REAL, clip_lo_prev REAL, mean_prev REAL,
  lapvar_half    REAL, mean_half REAL,
  emb            BLOB,            -- float32 DINOv2-S
  emb_dim        INTEGER,
  burst          TEXT,            -- burst id, assigned in S4
  iqa_prev       REAL,            -- nima on preview   (S5, wide pass)
  iqa_half       REAL,            -- nima on half      (S6, finalists)
  aes_prev       REAL,            -- laion_aes on preview
  aes_half       REAL,
  cv_reject      INTEGER DEFAULT 0,
  finalist       INTEGER DEFAULT 0,
  score          REAL,            -- within-burst z-composite
  rank_in_burst  INTEGER,
  verdict        TEXT,            -- 'pick' | 'keep' | 'reject' | NULL
  UNIQUE(shoot, base)
);
CREATE INDEX IF NOT EXISTS idx_shoot ON photos(shoot);
CREATE INDEX IF NOT EXISTS idx_burst ON photos(burst);
CREATE INDEX IF NOT EXISTS idx_finalist ON photos(finalist);

CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, ts TEXT, cmd TEXT, detail TEXT
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


def connect(cache_dir: str) -> sqlite3.Connection:
    os.makedirs(cache_dir, exist_ok=True)
    db = os.path.join(cache_dir, "index.sqlite")
    con = sqlite3.connect(db, timeout=60)
    con.executescript(SCHEMA)
    have = {r[1] for r in con.execute("PRAGMA table_info(photos)")}
    if "prev_cs" not in have:      # colour space of the embedded preview (see preview_colorspace)
        con.execute("ALTER TABLE photos ADD COLUMN prev_cs TEXT")
    if "prev_ver" not in have:     # PREVIEW_VERSION that wrote prev_cache; NULL = older than v2
        con.execute("ALTER TABLE photos ADD COLUMN prev_ver INTEGER")
    if "prev_src" not in have:     # the src_path prev_cache was extracted from
        con.execute("ALTER TABLE photos ADD COLUMN prev_src TEXT")
    con.execute("PRAGMA journal_mode=WAL")
    con.commit()
    return con


def log(con, cmd, detail=""):
    con.execute("INSERT INTO runs(ts,cmd,detail) VALUES(?,?,?)",
                (time.strftime("%Y-%m-%d %H:%M:%S"), cmd, str(detail)))
    con.commit()


# ===========================================================================
# S1 -- header-only embedded preview extraction
# ===========================================================================
# Two defects in the HANDOVER section 3.2 extractor, both measured and fixed here:
#   a) jpeg_dims returns struct.unpack(">HH", ...) = (height, width), but the caller
#      tests d[0] >= min_w as though it were width. On portrait frames the 120x160
#      EXIF thumbnail therefore passes a 320-wide test and wins on byte length:
#      693 of 5,530 ARW (12.5%) silently returned a 120x160 thumbnail.
#   b) a "segment" is the bytes up to the first FFD9, which can be a truncated or
#      fragmented JPEG; nothing checked that it decodes.
# Fixed by (1) explicit (w, h) ordering, (2) requiring the segment to be complete and
# to decode, (3) preferring the largest decodable segment.


def _jpeg_size(buf: bytes):
    """(width, height) from the first SOF marker, or None."""
    n = len(buf)
    if n < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return None
    i = 2
    while i + 9 < n:
        if buf[i] != 0xFF:
            return None
        m = buf[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m == 0xD9:
            return None
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB,
                 0xCD, 0xCE, 0xCF):
            h, w = struct.unpack(">HH", buf[i + 5:i + 9])
            return (w, h) if w and h else None
        if m == 0xDA:            # start of scan: SOF must have come first
            return None
        seglen = struct.unpack(">H", buf[i + 2:i + 4])[0]
        if seglen < 2:
            return None
        i += 2 + seglen
    return None


def _segments(head: bytes):
    """Every SOI..first-following-EOI span, in byte order.

    Each SOI starts its own candidate: resuming the search after the EOI let a stray
    FFD8FF inside a preceding table swallow the real preview's SOI (2025-04-22
    _NJS0006: false SOI at 130843, real one at 131234 -> 5 of 38 ARW had no preview).
    """
    out, i = [], head.find(SOI)
    while i != -1:
        j = head.find(EOI, i + 3)
        if j == -1:
            break
        out.append(head[i:j + 2])
        i = head.find(SOI, i + 3)
    return out


def _decodes(seg: bytes):
    """(w, h) if PIL can decode the whole segment as a real JPEG, else None."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(seg))
        w, h = im.size
        if w < 16 or h < 16 or w > 12000 or h > 12000:
            return None
        im.load()
        return (w, h)
    except Exception:
        return None


def extract_preview(path: str, min_w: int = 320, head_bytes: int = HEAD_BYTES):
    """Header-only: return (jpeg_bytes, (w, h), bytes_read). No full-file read.

    Returns the largest *decodable* embedded JPEG at least `min_w` wide. Raises the
    read size for the ~0.6% of ARW whose preview sits deeper than HEAD_BYTES.

    Tiles are not previews: Lightroom DNGs also hold 12 baseline-JPEG tiles of 512x448.
    With a 1.5 MB head 181 of 13,075 NAS DNGs returned a tile, because the real 1024x683
    preview lay past the head and a tile counted as "usable". DNGs now start at a 2.5 MB
    head (HANDOVER's measured requirement) and any size occurring 3+ times in one file is
    treated as a tile set and skipped.
    """
    if path.lower().endswith(".dng"):
        head_bytes = max(head_bytes, DNG_HEAD_BYTES)
    heads = (head_bytes, *[h for h in ESCALATED_HEADS if h > head_bytes])
    fallback = None
    for hi, head in enumerate(heads):
        with open(path, "rb") as fh:
            buf = fh.read(head)
        best, best_d = None, None
        segs = _segments(buf)
        sizes = [_jpeg_size(s) for s in segs]
        tiles = {d for d in sizes if d and sizes.count(d) >= 3}
        for seg, d in sorted(zip(segs, sizes), key=lambda t: len(t[0]), reverse=True):
            if not d or d[0] < min_w or d in tiles:
                continue
            d2 = _decodes(seg)
            if d2:
                best, best_d = seg, d2
                break
        if best is not None:
            got = (best, best_d, min(head, os.path.getsize(path)))
            # a DNG's 512-px thumbnail is a whole frame but not the preview: read further once
            if best_d[0] >= 1000 or hi == len(heads) - 1 or not path.lower().endswith(".dng"):
                return got
            fallback = fallback or got
        if not buf or len(buf) < head:
            break
    if fallback:
        return fallback
    raise ValueError(f"no usable embedded preview in {path}")


# libraw sizes.flip -> rotation to apply to the embedded preview, which carries NO
# orientation of its own. libraw only ever reports 0/3/5/6 (3=180, 5=90 CCW, 6=90 CW).
# rawpy.imread only parses the container (measured ~0-4 ms, no unpack), so it is the
# orientation source; the RAW's TIFF IFD has no EXIF APP1 to parse instead.
ORIENT_ROT = {0: None, 3: 2, 5: -1, 6: 1}


# ===========================================================================
# S0 -- catalog worklist
# ===========================================================================

def catalog_rows(catalog: str, year_prefix: str | None = None):
    """Read-only. Returns [{shoot, base, ext, path, capture_time}] from Adobe_images.

    The catalog holds 50,173 images of which 50,139 are unrated, so ratings are NOT
    selected: nothing downstream may assume labels exist.
    """
    con = sqlite3.connect(f"file:{catalog}?mode=ro&immutable=1", uri=True, timeout=30)
    q = """
      SELECT r.absolutePath, fo.pathFromRoot, f.baseName, f.extension, i.captureTime
        FROM Adobe_images i
        JOIN AgLibraryFile   f  ON i.rootFile  = f.id_local
        JOIN AgLibraryFolder fo ON f.folder    = fo.id_local
        JOIN AgLibraryRootFolder r ON fo.rootFolder = r.id_local
    """
    out = []
    for root, pfr, base, ext, ct in con.execute(q):
        if year_prefix and year_prefix not in (pfr or ""):
            continue
        out.append({"root": root, "rel": pfr, "base": base,
                    "ext": (ext or "").lower(), "capture_time": ct})
    con.close()
    return out


def _disk_twin_arw(dng_path):
    """The ARW with the DNG's basename in the DNG's folder, or None."""
    stem = os.path.splitext(dng_path)[0]
    for ext in (".ARW", ".arw"):
        if os.path.isfile(stem + ext):
            return stem + ext
    return None


def index_from_catalog(con, catalog, cache_dir, src_root, year_prefix=None, limit=None):
    """S0: build the worklist. Keys by (shoot, base) -- never by filename alone, because
    an ARW and its Lightroom DNG share a basename (653 such pairs in 2025)."""
    rows = catalog_rows(catalog, year_prefix)
    groups = {}
    for r in rows:
        if r["ext"] not in ("arw", "dng") or r["base"].startswith("DJI"):
            continue
        rel = r["rel"].rstrip("/")
        parts = rel.split("/")
        # locate the file on the local tree this cache mirrors
        local = os.path.join(src_root, *parts[1:], r["base"] + "." + r["ext"])
        if not os.path.exists(local) and not os.path.exists(local.upper()):
            local = os.path.join(src_root, *parts[1:], r["base"] + "." + r["ext"].upper())
        if not os.path.exists(local):
            continue
        g = groups.setdefault((parts[-1], r["base"]), {})
        g[r["ext"]] = local
        g["capture_time"] = r["capture_time"]
    print(f"S0: {len(groups)} unique shots from catalog roots matching {src_root}")

    n = n_disk_twin = 0
    for (shoot, base), g in sorted(groups.items()):
        arw, dng = g.get("arw"), g.get("dng")
        if not arw and not dng:
            continue
        if dng and not arw:
            # Lightroom usually catalogues only the DNG it converted to, while the ARW stays
            # beside it on disk -- without this lookup those twins were read from the DNG.
            arw = _disk_twin_arw(dng)
            n_disk_twin += arw is not None
        # Deviation 1: pixels come from the ARW when it exists (1616x1080 vs 1024x683,
        # and the DNG preview is 1.486x worse on BRISQUE). The DNG remains the target.
        src = arw or dng
        target = dng or arw
        cur = con.execute(
            """INSERT INTO photos(shoot,base,src_path,src_ext,target_path,dng_path,arw_path,
                                  bytes,capture_time,t_index)
               VALUES(?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(shoot,base) DO UPDATE SET
                 src_path=excluded.src_path, src_ext=excluded.src_ext,
                 target_path=excluded.target_path, dng_path=excluded.dng_path,
                 arw_path=excluded.arw_path, bytes=excluded.bytes,
                 capture_time=excluded.capture_time""",
            (shoot, base, src, os.path.splitext(src)[1][1:].lower(), target, dng, arw,
             os.path.getsize(src), g["capture_time"], time.time()))
        n += 1
        if limit and n >= limit:
            break
    con.commit()
    print(f"S0: indexed {n} shots; {n_disk_twin} DNG-only catalog entries have an ARW twin "
          f"on disk -> pixels from the ARW")
    return n


# ===========================================================================
# colour management
# ===========================================================================
# The embedded JPEGs carry NO ICC profile and no EXIF colour-space tag; the RAW's own TIFF
# header says what they are. Measured on this library: Lightroom DNG previews are sRGB
# (DNG PreviewColorSpace = 2, 28 shoots); the A7R3 ARWs of 2025 are Adobe RGB (EXIF ColorSpace
# = uncalibrated + Interop "R03", 9 of 10 shoots). Shown or scored as if sRGB, Adobe RGB
# previews look desaturated and do not match rawpy's sRGB decodes. Adobe RGB previews are
# therefore cached converted to sRGB; the original embedded JPEG is kept beside them.

def _tiff_tags(buf):
    if buf[:2] == b"II":
        e = "<"
    elif buf[:2] == b"MM":
        e = ">"
    else:
        return {}
    out, seen = {}, set()

    def ifd(off, depth=0):
        if off in seen or off <= 0 or off + 2 > len(buf) or depth > 6:
            return
        seen.add(off)
        n = struct.unpack(e + "H", buf[off:off + 2])[0]
        for k in range(n):
            q = off + 2 + 12 * k
            if q + 12 > len(buf):
                return
            tag, typ, cnt = struct.unpack(e + "HHI", buf[q:q + 8])
            raw = buf[q + 8:q + 12]
            if typ == 3:
                val = struct.unpack(e + "H", raw[:2])[0]
            elif typ in (2, 7) and cnt <= 4:
                val = raw[:cnt].rstrip(b"\0").decode("latin1", "replace")
            else:
                val = struct.unpack(e + "I", raw)[0]
            out.setdefault(tag, val)
            if tag in (0x8769, 0xA005) and typ in (4, 13):
                ifd(val, depth + 1)
            elif tag == 0x14A and typ in (4, 13):            # DNG SubIFDs
                if cnt == 1:
                    ifd(val, depth + 1)
                else:
                    for j in range(cnt):
                        if val + 4 * j + 4 <= len(buf):
                            ifd(struct.unpack(e + "I", buf[val + 4 * j:val + 4 * j + 4])[0], depth + 1)
        nx = off + 2 + 12 * n
        if nx + 4 <= len(buf):
            ifd(struct.unpack(e + "I", buf[nx:nx + 4])[0], depth + 1)

    ifd(struct.unpack(e + "I", buf[4:8])[0])
    return out


def preview_colorspace(path, head_bytes=262_144):   # tag tables sit early: 0 diffs vs 2.5 MB on 120 files
    """'sRGB' | 'AdobeRGB' | 'ProPhoto' | 'unknown' -- header-only."""
    try:
        with open(path, "rb") as fh:
            t = _tiff_tags(fh.read(head_bytes))
    except OSError:
        return "unknown"
    if path.lower().endswith(".dng"):
        return {2: "sRGB", 3: "AdobeRGB", 4: "ProPhoto"}.get(t.get(0xC71A), "unknown")
    cs, inter = t.get(0xA001), t.get(1)
    if cs == 1:
        return "sRGB"
    if cs == 0xFFFF and isinstance(inter, str) and inter.startswith("R03"):
        return "AdobeRGB"
    return "unknown"


# Adobe RGB (1998) -> sRGB, both D65: decode (gamma 563/256) -> linear -> XYZ -> linear sRGB
_ADOBE_TO_SRGB = None


def adobergb_to_srgb(bgr):
    """uint8 BGR Adobe RGB -> uint8 BGR sRGB (out-of-gamut colours clipped)."""
    import numpy as np
    global _ADOBE_TO_SRGB
    if _ADOBE_TO_SRGB is None:
        a2x = np.array([[0.5767309, 0.1855540, 0.1881852],
                        [0.2973769, 0.6273491, 0.0752741],
                        [0.0270343, 0.0706872, 0.9911085]])
        x2s = np.array([[3.2404542, -1.5371385, -0.4985314],
                        [-0.9692660, 1.8760108, 0.0415560],
                        [0.0556434, -0.2040259, 1.0572252]])
        lut = (np.arange(256) / 255.0) ** (563.0 / 256.0)
        _ADOBE_TO_SRGB = (lut.astype(np.float32), (x2s @ a2x).astype(np.float32))
    lut, m = _ADOBE_TO_SRGB
    rgb = lut[bgr[..., ::-1]]                         # linear Adobe RGB, RGB order
    lin = np.clip(rgb @ m.T, 0.0, 1.0)
    enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return (enc * 255.0 + 0.5).astype(np.uint8)[..., ::-1].copy()


def _write_srgb_copy(src_jpg, dst_jpg):
    import cv2
    img = cv2.imread(src_jpg, cv2.IMREAD_COLOR)
    out = adobergb_to_srgb(img)
    tmp = dst_jpg + ".part.jpg"
    cv2.imwrite(tmp, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    os.replace(tmp, dst_jpg)


# ===========================================================================
# S2/S1 -- preview extraction + cache
# ===========================================================================

def _preview_worker(args):
    pid, src, cache_dir = args
    try:
        t0 = time.time()
        seg, dims, nb = extract_preview(src)
        import rawpy
        with rawpy.imread(src) as raw:      # parses the container only: no unpack, ~ms
            flip = int(raw.sizes.flip)
        sha = hashlib.sha1(seg).hexdigest()[:20]
        cpath = os.path.join(cache_dir, f"{sha}.jpg")
        if not os.path.exists(cpath):
            tmp = cpath + ".part"
            with open(tmp, "wb") as fh:
                fh.write(seg)
            os.replace(tmp, cpath)
        cs = preview_colorspace(src)
        if cs == "AdobeRGB":                # cache an sRGB copy; every reader then sees sRGB
            spath = os.path.join(cache_dir, f"{sha}_srgb.jpg")
            if not os.path.exists(spath):
                _write_srgb_copy(cpath, spath)
            cpath = spath
        return {"id": pid, "prev_cache": cpath, "prev_cs": cs, "prev_w": dims[0], "prev_h": dims[1],
                "prev_bytes": len(seg), "head_read": nb, "orient": flip,
                "orient_src": "libraw", "t_preview": time.time() - t0,
                "cache_dir": cache_dir}
    except Exception as e:
        return {"id": pid, "err": f"{type(e).__name__}: {e}"}


# Everything computed from a photo's pixels, i.e. stale once its preview or src_path changes.
DERIVED_COLS = ("lapvar_prev", "clip_hi_prev", "clip_lo_prev", "mean_prev", "t_cv",
                "emb", "emb_dim", "t_embed", "burst", "iqa_prev", "aes_prev", "t_iqa",
                "iqa_half", "aes_half", "lapvar_half", "mean_half", "t_half",
                "score", "rank_in_burst")


def clear_derived(con, pid):
    """Drop every result that came from this photo's old pixels, here and in the tables of
    features.py / category.py / cull.py (if they exist), so each stage recomputes it.
    A category the user set by hand (category.manual=1) is a label, not a result: kept."""
    con.execute(f"UPDATE photos SET {', '.join(c + '=NULL' for c in DERIVED_COLS)}, "
                "cv_reject=0, finalist=0 WHERE id=?", (pid,))
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for t in ("features", "persons", "cull"):
        if t in tables:
            con.execute(f"DELETE FROM {t} WHERE id=?", (pid,))
    if "category" in tables:
        manual = "manual" in {r[1] for r in con.execute("PRAGMA table_info(category)")}
        con.execute("DELETE FROM category WHERE id=?" + (" AND NOT manual" if manual else ""), (pid,))


def cmd_preview(con, cache_dir, limit, workers):
    """S1/S2. Also redoes stale rows: extracted by an older PREVIEW_VERSION, from a file that
    is no longer src_path (S0 re-pointed a twin from its DNG to its ARW), or holding a DNG
    tile. Pixel-derived results are cleared only when the pixels really changed -- previews
    are content-addressed (sha1 of the JPEG), so a re-extract of the same bytes keeps them."""
    cache = os.path.join(cache_dir, "previews")
    os.makedirs(cache, exist_ok=True)
    q = """SELECT id, src_path, prev_cache, prev_src FROM photos
            WHERE prev_cache IS NULL OR prev_cache='' OR prev_ver IS NULL OR prev_ver<?
               OR prev_src IS NOT src_path OR (prev_w=? AND prev_h=?)"""
    if limit:
        q += f" LIMIT {int(limit)}"
    rows = list(con.execute(q, (PREVIEW_VERSION, *TILE_DIMS)))
    if not rows:
        print("S1: nothing to extract")
        return 0
    old = {i: (c, s) for i, _, c, s in rows}
    work = [(i, p, cache) for i, p, _, _ in rows]
    n_redo = sum(1 for c, _ in old.values() if c)
    print(f"S1: extracting {len(work)} previews ({n_redo} stale redos) with {workers} workers")
    t0 = time.time()
    done = err = changed = 0
    with ProcessPoolExecutor(workers) as ex:
        for (pid, src, _), r in zip(work, ex.map(_preview_worker, work, chunksize=4)):
            if r.get("err"):
                err += 1
                print(f"  FAIL {r['id']}: {r['err']}")
                continue
            old_cache, old_src = old[pid]
            if old_cache and (os.path.basename(old_cache) != os.path.basename(r["prev_cache"])
                              or (old_src and old_src != src)):
                clear_derived(con, pid)
                changed += 1
            con.execute("""UPDATE photos SET prev_cache=?,prev_cs=?,prev_w=?,prev_h=?,prev_bytes=?,
                             head_read=?,orient=?,orient_src=?,t_preview=?,prev_ver=?,prev_src=?
                           WHERE id=?""",
                        (r["prev_cache"], r.get("prev_cs"), r["prev_w"], r["prev_h"], r["prev_bytes"],
                         r["head_read"], r["orient"], r["orient_src"], r["t_preview"],
                         PREVIEW_VERSION, src, pid))
            done += 1
            if done % 100 == 0:
                con.commit()
                print(f"  {done}/{len(work)}  {time.time()-t0:.0f}s")
    con.commit()
    if changed:
        print(f"S1: {changed} redone previews changed pixels; their results were cleared -- re-run "
              "cv / embed / bursts / score / finalize, features.py, category.py, cull.py")
    sizes = [r[0] for r in con.execute("SELECT prev_bytes FROM photos WHERE prev_bytes IS NOT NULL")]
    heads = [r[0] for r in con.execute("SELECT head_read FROM photos WHERE head_read IS NOT NULL")]
    dims = {}
    for w, h, c in con.execute("SELECT prev_w,prev_h,COUNT(*) FROM photos WHERE prev_w IS NOT NULL GROUP BY 1,2"):
        dims[f"{w}x{h}"] = c
    print(f"S1: {done} ok, {err} failed in {time.time()-t0:.0f}s")
    print(f"    preview size  median {sorted(sizes)[len(sizes)//2]:,} bytes")
    print(f"    header read   median {sorted(heads)[len(heads)//2]:,} bytes "
          f"(vs 81.7 MB full file = {81.7e6/max(1,sorted(heads)[len(heads)//2]):.0f}x less I/O)")
    print(f"    preview dims  {dims}")
    return done


def cmd_colorspace(con, cache_dir):
    """Backfill: record each preview's colour space; for Adobe RGB previews cache an sRGB copy,
    point prev_cache at it, and clear everything computed from the old pixels (clear_derived:
    bursts, finalists, features, persons, categories and cull rows included). Half-size
    results come from rawpy's sRGB decode and would survive, but the features row mixes both
    kinds, so they are recomputed too rather than tracked column by column."""
    rows = list(con.execute("SELECT id, src_path, prev_cache FROM photos WHERE prev_cache IS NOT NULL AND prev_cs IS NULL"))
    print(f"colorspace: {len(rows)} previews to classify")
    t0, n_conv, counts = time.time(), 0, {}
    for k, (pid, src, cpath) in enumerate(rows, 1):
        cs = preview_colorspace(src)
        counts[cs] = counts.get(cs, 0) + 1
        if cs == "AdobeRGB" and not cpath.endswith("_srgb.jpg"):
            spath = cpath[:-4] + "_srgb.jpg"
            if not os.path.exists(spath):
                _write_srgb_copy(cpath, spath)
            con.execute("UPDATE photos SET prev_cache=? WHERE id=?", (spath, pid))
            clear_derived(con, pid)
            n_conv += 1
        con.execute("UPDATE photos SET prev_cs=? WHERE id=?", (cs, pid))
        if k % 200 == 0:
            con.commit()
            print(f"  {k}/{len(rows)}  {time.time()-t0:.0f}s")
    con.commit()
    print(f"colorspace: {counts}; converted {n_conv} Adobe RGB previews to sRGB in {time.time()-t0:.0f}s")
    if n_conv:
        print("colorspace: now re-run: rawscreener cv / embed / bursts / score / finalize, features.py, category.py, cull.py")


def load_preview(con, pid, rotate=True):
    """Decode a cached preview. Applies orientation, which the JPEG itself does not carry."""
    import cv2
    import numpy as np
    row = con.execute("SELECT prev_cache,orient FROM photos WHERE id=?", (pid,)).fetchone()
    if not row or not row[0] or not os.path.exists(row[0]):
        return None
    img = cv2.imread(row[0], cv2.IMREAD_COLOR)
    if img is None:
        return None
    if rotate and row[1]:
        k = ORIENT_ROT.get(int(row[1]))
        if k in (1, -1):
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if k == 1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif k == 2:
            img = cv2.rotate(img, cv2.ROTATE_180)
    return img


# ===========================================================================
# S3 -- cheap CV
# ===========================================================================

def _cv_worker(args):
    pid, cpath, orient = args
    try:
        import cv2
        import numpy as np
        img = cv2.imread(cpath, cv2.IMREAD_COLOR)
        if img is None:
            return {"id": pid, "err": "unreadable preview"}
        if orient:
            k = ORIENT_ROT.get(int(orient))
            if k in (1, -1):
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if k == 1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif k == 2:
                img = cv2.rotate(img, cv2.ROTATE_180)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap = float(cv2.Laplacian(g, cv2.CV_32F).var())   # at PREVIEW resolution
        hi = float((g >= 250).mean())
        lo = float((g <= 5).mean())
        return {"id": pid, "lapvar_prev": lap, "clip_hi_prev": hi,
                "clip_lo_prev": lo, "mean_prev": float(g.mean())}
    except Exception as e:
        return {"id": pid, "err": f"{type(e).__name__}: {e}"}


def cmd_cv(con, cache_dir, workers, limit=None):
    """S3: nearly free, kills obvious rejects (blown or black frames).

    Note it does NOT try to judge focus: measured Laplacian variance on a preview is
    insensitive below sigma ~1.5 full-res px, so focus is S6's job. Being honest about
    that here is what keeps S6 from being silently skipped later.
    """
    q = """SELECT id, prev_cache, orient FROM photos
            WHERE prev_cache IS NOT NULL AND lapvar_prev IS NULL"""
    if limit:
        q += f" LIMIT {int(limit)}"
    work = list(con.execute(q))
    if not work:
        print("S3: nothing to do")
        return 0
    print(f"S3: {len(work)} previews")
    t0 = time.time()
    n = 0
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_cv_worker, work, chunksize=8):
            if r.get("err"):
                continue
            n += 1
            con.execute("""UPDATE photos SET lapvar_prev=?,clip_hi_prev=?,clip_lo_prev=?,mean_prev=?
                            WHERE id=?""",
                        (r["lapvar_prev"], r["clip_hi_prev"], r["clip_lo_prev"], r["mean_prev"], r["id"]))
    # gross rejects only: frame is essentially all-white or all-black
    con.execute("""UPDATE photos SET cv_reject=1
                    WHERE (clip_hi_prev > 0.45 OR clip_lo_prev > 0.45)""")
    con.commit()
    rej = con.execute("SELECT COUNT(*) FROM photos WHERE cv_reject=1").fetchone()[0]
    print(f"S3: {n} scored in {time.time()-t0:.0f}s, {rej} gross rejects")
    return n


# ===========================================================================
# S4 -- embeddings + burst grouping
# ===========================================================================

# ===========================================================================
# nvJPEG: GPU decode of cached previews (S4 embed, tools/category.py)
# ===========================================================================
# Measured 2026-10-31 on 1616x1080 previews: cv2 decode 4.6 ms, nvJPEG 0.66 ms batched; in S4 the
# CPU decode + Lanczos resize was 11 of 13 ms per image (model 1.8 ms). nvJPEG's pixels differ
# from libjpeg-turbo by 0.19 levels on average (max 41, at chroma edges), so embeddings are close
# (cosine >= 0.998 vs the CPU path), not equal: ~0.4% of choose/keep verdicts sat close enough to
# the 0.97 near-duplicate threshold to flip. Never mix the two paths in one index --
# meta('embed_path') records which one made the stored embeddings.
_TORCH_ROT = {1: -1, -1: 1, 2: 2}       # ORIENT_ROT k (cv2 sense) -> torch.rot90 k over (H, W)
_LANCZOS = {}


def gpu_previews(items, device="cuda"):
    """Cached previews decoded on the GPU (nvJPEG via torchvision.io.decode_jpeg) and oriented.
    items: [(pid, path, orient)] -> [(pid, uint8 RGB CHW tensor on device)]; unreadable files are
    dropped. A batch nvJPEG rejects is retried file by file, a file it rejects is decoded by cv2."""
    import torch
    from torchvision.io import ImageReadMode, decode_jpeg
    datas, keep = [], []
    for pid, path, orient in items:
        try:
            with open(path, "rb") as fh:
                datas.append(torch.frombuffer(bytearray(fh.read()), dtype=torch.uint8))
            keep.append((pid, path, orient))
        except OSError:
            continue
    if not datas:
        return []
    try:
        imgs = decode_jpeg(datas, device=device, mode=ImageReadMode.RGB)
    except Exception:
        imgs = []
        for d, (_, path, _) in zip(datas, keep):
            try:
                imgs.append(decode_jpeg(d, device=device, mode=ImageReadMode.RGB))
            except Exception:
                import cv2
                im = cv2.imread(path, cv2.IMREAD_COLOR)
                imgs.append(None if im is None else
                            torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).to(device))
    out = []
    for (pid, _, orient), im in zip(keep, imgs):
        if im is None:
            continue
        k = _TORCH_ROT.get(ORIENT_ROT.get(int(orient or 0)))
        out.append((pid, torch.rot90(im, k, dims=(1, 2)) if k else im))
    return out


def _lanczos4_matrix(n_in, n_out, device):
    """(n_out, n_in) weights of OpenCV's INTER_LANCZOS4: 8 taps around floor(src), the a=4 kernel
    NOT stretched on downscale (cv2 does not antialias), weights normalised, edge index clamped.
    Matches cv2.resize to within 1 grey level (96-98% of pixels exact; fixed-point rounding)."""
    import math
    import torch
    key = (n_in, n_out, str(device))
    if key not in _LANCZOS:
        M = torch.zeros((n_out, n_in), dtype=torch.float64)
        scale = n_in / n_out
        for d in range(n_out):
            fx = (d + 0.5) * scale - 0.5
            sx = math.floor(fx)
            fx -= sx
            w = []
            for k in range(8):
                x = (k - 3) - fx
                w.append(1.0 if abs(x) < 1e-12 else
                         4 * math.sin(math.pi * x) * math.sin(math.pi * x / 4) / (math.pi * math.pi * x * x))
            tot = sum(w)
            for k in range(8):
                M[d, min(max(sx - 3 + k, 0), n_in - 1)] += w[k] / tot
        _LANCZOS[key] = M.to(device=device, dtype=torch.float32)
    return _LANCZOS[key]


def lanczos4_resize_gpu(img, w, h):
    """uint8 CHW GPU tensor -> float CHW in [0, 1], as cv2.resize(INTER_LANCZOS4) to uint8 / 255."""
    import torch
    Ry = _lanczos4_matrix(img.shape[1], h, img.device)
    Rx = _lanczos4_matrix(img.shape[2], w, img.device)
    x = torch.matmul(torch.matmul(Ry, img.float()), Rx.T)
    return x.round_().clamp_(0, 255).div_(255.0)


def cmd_embed(con, cache_dir, workers, limit=None, batch=16, redo=False):
    """S4: DINOv2-S ViT/14 at 518 px, matching EXP 3 exactly.

    Measured (n=426): prev 0.877, half 0.880, full 0.879 AUC for same-shoot -- the
    preview is equal, not better (HANDOVER's 0.961 did not replicate on 31 shoots).
    Burst-level, which is what the pipeline needs, is 0.978 AUC. Preview it is.
    """
    import numpy as np
    import torch
    import timm
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    if DEV == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.80, 0)
        torch.cuda.empty_cache()
    q = f"""SELECT id, prev_cache, orient FROM photos
            WHERE prev_cache IS NOT NULL {"" if redo else "AND emb IS NULL"}"""
    if limit:
        q += f" LIMIT {int(limit)}"
    work = list(con.execute(q))
    if not work:
        print("S4: nothing to do")
        return 0
    path = "nvjpeg+lanczos4-gpu" if DEV == "cuda" else "cv2+lanczos4-cpu"
    old = con.execute("SELECT v FROM meta WHERE k='embed_path'").fetchone()
    others = con.execute("SELECT COUNT(*) FROM photos WHERE emb IS NOT NULL").fetchone()[0] - (len(work) if redo else 0)
    if old and old[0] != path and others > 0:
        print(f"S4: WARNING the stored embeddings were made with {old[0]}, this run uses {path}; "
              f"mixing them shifts near-threshold groups -- run `embed --redo` to make them consistent")
    elif not old and others > 0:
        print(f"S4: WARNING {others} stored embeddings have no recorded decode path (made before "
              f"2026-10-31 with cv2+lanczos4-cpu); run `embed --redo` to make the index consistent")
    print(f"S4: {len(work)} previews on {DEV} ({path})")
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                              num_classes=0).to(DEV).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
    import cv2
    t0 = time.time()
    n = 0
    for k in range(0, len(work), batch):
        chunk = work[k:k + batch]
        tb = time.time()
        tens, ids = [], []
        if DEV == "cuda":
            for pid, im in gpu_previews(chunk, DEV):
                tens.append(lanczos4_resize_gpu(im, 518, 518))
                ids.append(pid)
        for pid, cpath, orient in ([] if DEV == "cuda" else chunk):
            img = cv2.imread(cpath, cv2.IMREAD_COLOR)
            if img is None:
                continue
            if orient:
                kk = ORIENT_ROT.get(int(orient))
                if kk in (1, -1):
                    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if kk == 1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
                elif kk == 2:
                    img = cv2.rotate(img, cv2.ROTATE_180)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (518, 518), interpolation=cv2.INTER_LANCZOS4)
            tens.append(torch.from_numpy(img).permute(2, 0, 1).float() / 255.0)
            ids.append(pid)
        if not tens:
            continue
        t = torch.stack(tens).to(DEV)
        t = (t - mean) / std
        with torch.no_grad():
            f = model(t).float().cpu().numpy()
        del t
        per = (time.time() - tb) / len(ids)     # per-image seconds, like t_preview
        for pid, vec in zip(ids, f):
            con.execute("UPDATE photos SET emb=?,emb_dim=?,t_embed=? WHERE id=?",
                        (vec.astype(np.float32).tobytes(), vec.shape[0], per, pid))
            n += 1
        con.commit()
        if (k // batch) % 10 == 0:
            print(f"  {n}/{len(work)}  {time.time()-t0:.0f}s")
    if n and others <= 0:           # only when this run made every stored embedding
        con.execute("INSERT OR REPLACE INTO meta(k, v) VALUES('embed_path', ?)", (path,))
        con.commit()
    print(f"S4: {n} embeddings in {time.time()-t0:.0f}s ({path})")
    return n


def cmd_bursts(con, gap_s=BURST_GAP_S, cos=BURST_COS):
    """S4b: bursts = captureTime within `gap_s`, tightened by embedding cosine.

    captureTime comes from the catalog (a Lightroom column), so no EXIF parse and no
    NAS walk. Measured same-burst cosine 0.934 vs 0.355 different-burst, AUC 0.978.
    """
    import numpy as np
    rows = list(con.execute("""SELECT id, shoot, base, capture_time, emb FROM photos
                                 WHERE capture_time IS NOT NULL ORDER BY shoot, capture_time"""))
    def emb(r):
        if not r[4]:
            return None
        v = np.frombuffer(r[4], dtype=np.float32)
        nrm = np.linalg.norm(v)
        return v / nrm if nrm else None
    byshoot = {}
    for r in rows:
        byshoot.setdefault(r[1], []).append(r)
    nb = 0
    for shoot, items in byshoot.items():
        items.sort(key=lambda r: (r[3], r[2]))
        cur, cur_t = [], None
        def flush(cur):
            if not cur:
                return
            bid = f"{shoot}#{cur[0][2]}"
            for r in cur:
                con.execute("UPDATE photos SET burst=? WHERE id=?", (bid, r[0]))
        for r in items:
            try:
                t = time.mktime(time.strptime(r[3][:19], "%Y-%m-%dT%H:%M:%S"))
            except Exception:
                t = None
            if not cur:
                cur, cur_t = [r], t
                continue
            ok = t is not None and cur_t is not None and (t - cur_t) <= gap_s
            if ok:
                a, b = emb(cur[-1]), emb(r)
                if a is not None and b is not None and float(a @ b) < cos:
                    ok = False
            if ok:
                cur.append(r)
                cur_t = t
            else:
                flush(cur)
                nb += 1
                cur, cur_t = [r], t
        if cur:
            flush(cur)
            nb += 1
    con.commit()
    sizes = {}
    for b, c in con.execute("SELECT burst, COUNT(*) FROM photos WHERE burst IS NOT NULL GROUP BY 1"):
        sizes.setdefault(c, 0)
        sizes[c] += 1
    print(f"S4b: {nb} bursts; sizes {dict(sorted(sizes.items()))}")
    return nb


# ===========================================================================
# S5/S6 -- IQA + aesthetics
# ===========================================================================

def _make_metric(name, dev):
    import pyiqa
    return pyiqa.create_metric(name, device=dev)


IQA_CAP_PX = 1024     # cap: MUSIQ-class models OOM'd at 39 GB uncapped


def _cap_rgb(rgb):
    import cv2
    h, w = rgb.shape[:2]
    s = min(1.0, IQA_CAP_PX / max(h, w))
    if s < 1.0:
        rgb = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return rgb


def _s6_decode(args):
    """S6 worker: the mandatory half_size decode plus everything that needs the full half image
    (focus, brightness); returns only the capped RGB the GPU models see, so a result is ~3 MB,
    not the 32 MB half image. Same operations as the old serial loop -> identical values."""
    pid, path = args
    t0 = time.time()
    try:
        import cv2
        import rawpy
        cv2.setNumThreads(1)
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lap = float(cv2.Laplacian(g, cv2.CV_32F).var())
        return pid, _cap_rgb(rgb), lap, float(g.mean()), time.time() - t0, None
    except Exception as e:
        return pid, None, None, None, time.time() - t0, f"{type(e).__name__}: {e}"


def cmd_score(con, stage, frac, workers, limit=None):
    """S5 = wide pass on previews. S6 = half_size re-read for finalists only.

    Deviation 3: `nima` is the ranker. At n=24 topiq_nr led (rho 0.923); at n=426 it is
    last of five (0.818) and nima first (0.922) -- the n=24 ordering was noise. Both are
    available via --metric.
    """
    import numpy as np
    import torch
    import pyiqa
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    if DEV == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.80, 0)
        torch.cuda.empty_cache()

    if stage == "wide":
        q = """SELECT id, prev_cache, orient FROM photos
                WHERE prev_cache IS NOT NULL AND cv_reject=0 AND iqa_prev IS NULL"""
    else:  # final
        q = """SELECT id, src_path, orient FROM photos
                WHERE finalist=1 AND iqa_half IS NULL"""
    if limit:
        q += f" LIMIT {int(limit)}"
    work = list(con.execute(q))
    if not work:
        print(f"{stage}: nothing to do")
        return 0

    import rawpy
    import cv2
    nima = _make_metric("nima", DEV)
    aes = _make_metric("laion_aes", DEV)

    def run_rgb(rgb):
        t = torch.from_numpy(_cap_rgb(rgb)).permute(2, 0, 1).unsqueeze(0).float().to(DEV) / 255.0
        with torch.no_grad():
            a = float(nima(t).item())
            b = float(aes(t).item())
        del t
        return a, b

    print(f"{stage}: {len(work)} images on {DEV}")
    t0 = time.time()
    n = err = 0

    def done():
        if n % 50 == 0:
            con.commit()
            print(f"  {n}/{len(work)}  {time.time()-t0:.0f}s")

    if stage == "wide":
        for pid, path, orient in work:
            ti = time.time()
            try:
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is None:
                    err += 1
                    continue
                if orient:
                    k = ORIENT_ROT.get(int(orient))
                    if k in (1, -1):
                        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if k == 1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
                    elif k == 2:
                        img = cv2.rotate(img, cv2.ROTATE_180)
                a, b = run_rgb(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                con.execute("UPDATE photos SET iqa_prev=?,aes_prev=?,t_iqa=? WHERE id=?",
                            (a, b, time.time() - ti, pid))
                n += 1
            except Exception as e:
                err += 1
                print(f"  FAIL {pid}: {type(e).__name__}: {e}")
                continue
            done()
    else:
        # S6: mandatory half_size decode. The preview cannot see slight misfocus: focus
        # sensitivity at sigma=1 full-res px is 0.350 (half) vs 1.000 (prev). The decode
        # (~240 ms) runs in `workers` processes while this process scores on the GPU; serial,
        # it was ~75% of S6's wall time.
        ex = ProcessPoolExecutor(max(1, workers))
        try:
            futs = [ex.submit(_s6_decode, (pid, path)) for pid, path, _ in work]
            for fu in as_completed(futs):
                pid, rgb, lap, mean, t_dec, e = fu.result()
                if e:
                    err += 1
                    print(f"  FAIL {pid}: {e}")
                    continue
                ti = time.time()
                try:
                    a, b = run_rgb(rgb)
                except Exception as e2:
                    err += 1
                    print(f"  FAIL {pid}: {type(e2).__name__}: {e2}")
                    continue
                con.execute("UPDATE photos SET iqa_half=?,aes_half=?,lapvar_half=?,mean_half=?,t_half=? WHERE id=?",
                            (a, b, lap, mean, t_dec + time.time() - ti, pid))
                n += 1
                done()
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
    con.commit()
    print(f"{stage}: {n} scored, {err} failed in {time.time()-t0:.0f}s")
    return n


def cmd_finalize(con, frac=0.15):
    """Rank WITHIN each burst, then pick finalists for the S6 re-read: the top `frac` of all
    in-burst frames, but never fewer than each burst's best frame. S6 cost scales with the
    finalist count, so the floor (one per burst) usually dominates on shoots of lone frames.

    Ranking is intra-burst by design: preview scores carry a constant in-camera
    sharpening offset (measured BRISQUE 27.1 preview vs 25.9 full on ARW), so absolute
    thresholds are untrustworthy while *relative* order inside a burst survives.
    No ground-truth labels exist (50,139 of 50,173 catalog images are unrated), so the
    z-weights below are a stated prior, not a fitted model -- they are exposed on the CLI
    for the day a seed set exists.
    """
    import numpy as np
    rows = list(con.execute("""SELECT id, burst, shoot, iqa_prev, aes_prev, lapvar_prev,
                                      cv_reject, mean_prev FROM photos
                                WHERE burst IS NOT NULL ORDER BY burst"""))
    if not rows:
        print("finalize: no bursts; run `bursts` first")
        return 0
    byburst = {}
    for r in rows:
        byburst.setdefault(r[1], []).append(r)

    def z(v):
        v = np.asarray(v, dtype=np.float64)
        sd = v.std()
        return (v - v.mean()) / sd if sd > 1e-9 else np.zeros_like(v)

    ranked = []                 # (rank_in_burst, -score, id, burst, cv_reject)
    for bid, items in byburst.items():
        if len(items) < 2:
            # a lone frame has nothing to rank against
            ranked.append((1, -0.0, items[0][0], bid, items[0][6]))
            continue
        iq = np.array([r[3] if r[3] is not None else np.nan for r in items], float)
        ae = np.array([r[4] if r[4] is not None else np.nan for r in items], float)
        la = np.array([r[5] if r[5] is not None else np.nan for r in items], float)
        for arr in (iq, ae, la):
            if np.isnan(arr).any():
                arr[np.isnan(arr)] = np.nanmean(arr) if not np.isnan(arr).all() else 0.0
        score = 0.55 * z(iq) + 0.30 * z(ae) + 0.15 * z(la)   # focus proxy weighted low: preview can't see it
        for i, o in enumerate(np.argsort(-score)):
            ranked.append((i + 1, -float(score[o]), items[o][0], bid, items[o][6]))

    # Global budget: frac of ALL in-burst frames, filled best-rank-first across bursts. Every
    # burst still keeps its best non-rejected frame, so one finalist per burst is the floor.
    # The old per-burst ceil(n*frac) made every lone frame and 2-frame burst a finalist:
    # 33.0% realised at --frac 0.15 on the 7-shoot cache (3,651 frames, 985 bursts).
    ranked.sort()
    fin, seen = set(), set()
    for rk, _, pid, bid, rej in ranked:
        if not rej and bid not in seen:
            fin.add(pid)
            seen.add(bid)
    n_floor = len(fin)
    budget = int(np.ceil(len(ranked) * frac))
    for rk, _, pid, bid, rej in ranked:
        if len(fin) >= budget:
            break
        if not rej:
            fin.add(pid)
    for rk, negs, pid, bid, rej in ranked:
        con.execute("UPDATE photos SET score=?,rank_in_burst=?,finalist=? WHERE id=?",
                    (-negs, rk, int(pid in fin), pid))
    con.commit()
    nf, tot = len(fin), len(ranked)
    print(f"finalize: {nf} finalists of {tot} in-burst frames ({nf/max(1,tot):.1%}); --frac {frac:g} "
          f"budget {budget}, floor {n_floor} = best frame of each of {len(byburst)} bursts -> S6 re-read")
    return nf


# ===========================================================================
# S7 -- optional VLM on near-ties
# ===========================================================================

def cmd_vlm(con, limit, model):
    """S7: OFF by default. HANDOVER records this as unbenchmarked (EXP 6 never ran), so
    nothing here is asserted about its value -- it exists only so a future benchmark has
    a hook. Near-ties only: finalists within `margin` of each other in a burst."""
    rows = list(con.execute("""SELECT p.id,p.burst,p.prev_cache,p.score FROM photos p
                                WHERE p.finalist=1 AND p.burst IS NOT NULL ORDER BY p.burst, p.score DESC"""))
    ties = []
    byburst = {}
    for r in rows:
        byburst.setdefault(r[1], []).append(r)
    for bid, items in byburst.items():
        for a, b in zip(items, items[1:]):
            if a[3] is not None and b[3] is not None and (a[3] - b[3]) < 0.25:
                ties.append((a, b))
    ties = ties[:limit]
    print(f"S7: {len(ties)} near-tie pairs selected (limit {limit})")
    if not ties:
        return 0
    print("S7 note: no VLM value has been measured in this project. Install transformers+"
          "the chosen model and implement pair arbitration here before trusting it.")
    print(f"S7: model would be {model}; nothing was run.")
    return 0


# ===========================================================================
# S8 -- XMP sidecars
# ===========================================================================

XMP_TMPL = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="rawscreener">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:lr="http://ns.adobe.com/lightroom/1.0/"
    xmp:Rating="{rating}"
    xmp:Label="{label}"
    lr:hierarchicalSubject="">
   <lr:burstScore>{score}</lr:burstScore>
   <lr:burstId>{burst}</lr:burstId>
   <lr:facePx>{facepx}</lr:facePx>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""


def cmd_xmp(con, dry_run=True, force=False, limit=None):
    """S8: write one sidecar next to the ARW of each finalist -- ARW-only shots only.

    Never beside a DNG (user rule, see tools/README.md "Known limitations"): Lightroom keeps a
    DNG's metadata inside the file, and a sidecar beside a DNG would replace, not merge, its
    settings on "Read Metadata from Files". Shots with a DNG (twin or DNG-only) are skipped and
    counted; use the viewer's export lists for those.
    The 44 pre-existing .xmp files in the corpus are never overwritten unless --force.
    """
    q = """SELECT id, shoot, base, arw_path, src_path, burst, score, rank_in_burst
             FROM photos WHERE finalist=1 AND dng_path IS NULL"""
    n_dng = con.execute("SELECT COUNT(*) FROM photos WHERE finalist=1 AND dng_path IS NOT NULL").fetchone()[0]
    if limit:
        q += f" LIMIT {int(limit)}"
    rows = list(con.execute(q))
    if not rows:
        print("S8: no finalists; nothing to write")
        return 0
    written = skipped = 0
    for pid, shoot, base, target, src, burst, score, rank in rows:
        target = target or src
        path = os.path.splitext(target)[0] + ".xmp"
        # 5 stars for the burst pick, 4 for the rest of the finalist set: a relative grade
        # within the burst, never an absolute quality claim (preview scores are biased).
        rating = 5 if (rank == 1) else 4
        label = "Green" if rating == 5 else "Yellow"
        body = XMP_TMPL.format(rating=rating, label=label,
                               score=f"{score:.4f}" if score is not None else "",
                               burst=burst or "", facepx="")
        if os.path.exists(path) and not force:
            skipped += 1
            if dry_run:
                print(f"  skip (exists): {os.path.basename(path)}")
            continue
        if dry_run:
            print(f"  would write: {path}  rating={rating} score={score:.3f}")
            written += 1
            continue
        try:
            tmp = path + ".part"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(body)
            os.replace(tmp, path)
            written += 1
        except Exception as e:
            print(f"  FAIL {path}: {e}")
    print(f"S8: {'would write' if dry_run else 'wrote'} {written}, skipped {skipped} existing"
          f"{'' if force else ' (use --force to overwrite)'}; {n_dng} finalists with a DNG not written")
    return written


# ===========================================================================
# report
# ===========================================================================

def cmd_report(con, cache_dir):
    def one(q, *a):
        r = con.execute(q, a).fetchone()
        return r[0] if r else None
    tot = one("SELECT COUNT(*) FROM photos")
    if not tot:
        print("no photos indexed")
        return
    print("=" * 74)
    print(f"index      : {tot} shots, {one('SELECT COUNT(DISTINCT shoot) FROM photos')} shoots")
    print(f"previews   : {one('SELECT COUNT(*) FROM photos WHERE prev_cache IS NOT NULL')}"
          f"  median {one('SELECT prev_bytes FROM photos WHERE prev_bytes IS NOT NULL ORDER BY prev_bytes LIMIT 1 OFFSET (SELECT COUNT(*)/2 FROM photos WHERE prev_bytes IS NOT NULL)')} bytes")
    print(f"interpreter: {sys.executable}")
    try:
        import cv2
        print(f"opencv     : {cv2.__version__}")
    except Exception:
        pass
    print(f"bursts     : {con.execute('SELECT COUNT(DISTINCT burst) FROM photos WHERE burst IS NOT NULL').fetchone()[0]}"
          f"  (largest {one('SELECT COUNT(*) FROM photos WHERE burst IS NOT NULL GROUP BY burst ORDER BY 1 DESC LIMIT 1')})")
    print(f"scored     : wide {one('SELECT COUNT(*) FROM photos WHERE iqa_prev IS NOT NULL')}"
          f" | finalist re-read {one('SELECT COUNT(*) FROM photos WHERE iqa_half IS NOT NULL')}")
    print(f"finalists  : {one('SELECT COUNT(*) FROM photos WHERE finalist=1')}")
    print(f"cv rejects : {one('SELECT COUNT(*) FROM photos WHERE cv_reject=1')}")
    print("-" * 74)
    print("S6 funnel (this is what the cheap pass cannot replace):")
    for r in con.execute("""SELECT
            SUM(finalist=1), SUM(finalist=1 AND iqa_half IS NOT NULL AND lapvar_half IS NOT NULL),
            SUM(finalist=0 AND iqa_half IS NOT NULL) FROM photos"""):
        sel, done, extra = r
        print(f"  finalists selected {sel}, re-read at half_size {done}, non-finalists re-read {extra}")
        if sel and done != sel:
            print(f"  WARNING: {sel - done} finalists have NO half_size focus/IQA -- run `score final`")
    for r in con.execute("""SELECT AVG(t_half), AVG(iqa_half), AVG(lapvar_half) FROM photos
                             WHERE finalist=1 AND iqa_half IS NOT NULL"""):
        if r[0] is not None:
            print(f"  half_size: {r[0]*1000:.0f} ms/img, mean nima {r[1]:.3f}, mean lapvar {r[2]:.1f}")
    print("-" * 74)
    print("within-burst top pick per burst (score z-composite, preview-only):")
    n = 0
    for bid, base, sc in con.execute("""SELECT burst, base, score FROM photos
                                          WHERE rank_in_burst=1 ORDER BY score DESC"""):
        n += 1
        if n <= 8:
            print(f"  {bid:<26} -> {base:<14} score {sc:+.3f}")
    print(f"  ... {n} bursts with a pick")


# ===========================================================================
# CLI
# ===========================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description="DSLR RAW screening pipeline (S0..S8)")
    ap.add_argument("--cache", default=DEFAULT_CACHE, help="cache dir + index.sqlite")
    ap.add_argument("--src", default=DEFAULT_SRC, help="local RAW tree")
    ap.add_argument("--catalog", default=DEFAULT_CATALOG, help="Lightroom .lrcat")
    ap.add_argument("--workers", type=int, default=6)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="S0: build worklist from the catalog")
    p.add_argument("--shoot", default=None, help="only this shoot folder")
    p.add_argument("--limit", type=int, default=None)

    p = sub.add_parser("preview", help="S1/S2: header-read previews into the cache")
    p.add_argument("--limit", type=int, default=None)

    sub.add_parser("cv", help="S3: Laplacian variance + clipping")
    sub.add_parser("colorspace", help="record preview colour spaces; convert Adobe RGB previews to sRGB")

    p = sub.add_parser("embed", help="S4: DINOv2-S embeddings")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--redo", action="store_true",
                   help="re-embed every preview (after a change of decode path; then re-run bursts, cull, qc)")

    p = sub.add_parser("bursts", help="S4b: burst grouping (captureTime + cosine)")
    p.add_argument("--gap", type=float, default=BURST_GAP_S)
    p.add_argument("--cos", type=float, default=BURST_COS)

    p = sub.add_parser("score", help="S5 wide / S6 finalist re-read")
    p.add_argument("stage", choices=["wide", "final"])
    p.add_argument("--limit", type=int, default=None)

    p = sub.add_parser("finalize", help="pick finalists for S6, rank within bursts")
    p.add_argument("--frac", type=float, default=0.15, help="finalist budget as a fraction of all in-burst frames (each burst keeps its best)")

    p = sub.add_parser("vlm", help="S7: optional near-tie arbitration (off by default)")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--model", default="Qwen2.5-VL-7B-AWQ")

    p = sub.add_parser("xmp", help="S8: write XMP sidecars")
    p.add_argument("--write", action="store_true", help="actually write (default is dry run)")
    p.add_argument("--force", action="store_true", help="overwrite existing sidecars")
    p.add_argument("--limit", type=int, default=None)

    p = sub.add_parser("run", help="index -> preview -> cv -> embed -> bursts -> score -> finalize")
    p.add_argument("--shoot", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--frac", type=float, default=0.15, help="as for finalize")
    p.add_argument("--skip-final", action="store_true",
                   help="STOP after the wide pass (leaves focus unjudged -- not recommended)")

    sub.add_parser("report", help="what the index contains")

    a = ap.parse_args(argv)
    con = connect(a.cache)

    if a.cmd == "index":
        index_from_catalog(con, a.catalog, a.cache, a.src, a.shoot, a.limit)
    elif a.cmd == "preview":
        cmd_preview(con, a.cache, a.limit, a.workers)
    elif a.cmd == "colorspace":
        cmd_colorspace(con, a.cache)
    elif a.cmd == "cv":
        cmd_cv(con, a.cache, a.workers)
    elif a.cmd == "embed":
        cmd_embed(con, a.cache, a.workers, a.limit, a.batch, a.redo)
    elif a.cmd == "bursts":
        cmd_bursts(con, a.gap, a.cos)
    elif a.cmd == "score":
        cmd_score(con, a.stage, 0.15, a.workers, a.limit)
    elif a.cmd == "finalize":
        cmd_finalize(con, a.frac)
    elif a.cmd == "vlm":
        cmd_vlm(con, a.limit, a.model)
    elif a.cmd == "xmp":
        cmd_xmp(con, dry_run=not a.write, force=a.force, limit=a.limit)
    elif a.cmd == "report":
        cmd_report(con, a.cache)
    elif a.cmd == "run":
        index_from_catalog(con, a.catalog, a.cache, a.src, a.shoot, a.limit)
        # --limit bounds S0 only: later stages must see exactly what was indexed, or
        # finalists would be left without their S6 re-read.
        cmd_preview(con, a.cache, None, a.workers)
        cmd_cv(con, a.cache, a.workers)
        cmd_embed(con, a.cache, a.workers, None)
        cmd_bursts(con)
        cmd_score(con, "wide", 0.15, a.workers, None)
        cmd_finalize(con, a.frac)
        if a.skip_final:
            print("\nWARNING: --skip-final was given. Focus is UNJUDGED: the preview cannot")
            print("detect misfocus below ~1.5 full-res px (measured 0.350 half vs 1.000 prev at")
            print("sigma=1.0), so every ranking above is a sharpness-blind ordering.")
        else:
            cmd_score(con, "final", a.frac, a.workers, None)
        cmd_report(con, a.cache)

    log(con, a.cmd, json.dumps({k: v for k, v in vars(a).items() if k != "cmd"}))
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
