#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Weak "the user chose this frame" labels for any catalog year / root (default: 2025).

The Lightroom catalog is the index: frames are catalog images keyed by (folder, basename),
never basename alone (the _NJS counter wraps across years; ARW + LR-DNG twins share a
basename and are merged into one frame). Folders are listed only under --scan-roots (local
disks, default D:/Pictures/DSLRs/) to read XMP sidecars and DNG-conversion stats; the NAS is
never walked or read.

Sources (all read-only; nothing is written next to the RAWs or into the catalog):

  export_file     a file in Lightroom_Output whose EXIF DateTimeOriginal equals the frame's
                  catalog captureTime (and whose dHash matches the RAW's embedded preview).
                  The _NJS counter wraps across years, so basename alone is NOT trusted.
  export_catalog  a "导出 - 硬盘" history step on the image.
  edit_catalog    any develop history step that is not bookkeeping (导入/复位设置/源元数据/导出)
                  and not a paste (粘贴设置/同步设置).
  derivative_file a "-编辑" (Edit in Photoshop) / "-已增强" (Enhance) derivative of the frame
                  in the catalog.
  xmp_individual  an .xmp sidecar whose develop fingerprint is unique in the shoot.
  xmp_batch / paste_batch / export_batch / edit_batch
                  the same action applied to a run of >= BATCH_MIN consecutive frames within
                  BATCH_WINDOW_S seconds (or an identical XMP fingerprint): one Sync/Paste/
                  bulk export, not N choices. Members get a low weight and a shared group id.
  bulk            (NOT labelled) a history step whose (name, round(dateCreated)) hit
                  >= BULK_MIN images catalog-wide: Auto / Paste / Sync / export applied to a
                  whole import. Bulk steps are dropped before the rules above; a frame whose
                  only edits (or exports) are bulk gets nothing from them, so it stays a
                  usable unlabelled sibling. Counts are in summary.per_year.
  dng_convert     measured BULK (contiguous ranges, whole folders) -> reported, never labelled.

Usage:
    python tools/weak_labels.py [--years 2025 | 2023,2024 | all] [--roots P:/DSLR/,...]
                                [--scan-roots D:/Pictures/DSLRs/] [--catalog LRCAT]
                                [--exports DIR] [--out JSON]
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEF_CATALOG = r"C:\Users\phnjs\Pictures\Lightroom\Lightroom Catalog-v13-3.lrcat"
DEF_YEARS = "2025"
DEF_SCAN_ROOTS = "D:/Pictures/DSLRs/"   # local roots whose year folders may be listed
DEF_EXPORTS = r"D:\GoogleDrive\Lightroom_Output"
DEF_OUT = os.path.join(tempfile.gettempdir(), "weak_labels.json")
FFMPEG = r"T:\ffmpeg\ffmpeg.exe"
FFPROBE = r"T:\ffmpeg\ffprobe.exe"

BOOKKEEPING = ("导入", "复位设置", "源元数据", "导出")
PASTE = ("粘贴设置", "同步设置")
EXPORT = "导出"                 # "导出 - 硬盘 (2023-09-27 22:22:34)"; tested before BOOKKEEPING
LR_EPOCH = dt.datetime(2001, 1, 1)          # Lightroom dateCreated = seconds since 2001-01-01
BATCH_MIN = 3          # >= this many consecutive frames hit by one action = batch
BATCH_WINDOW_S = 60    # action timestamps within this many seconds = one action
BULK_MIN = 20          # one (step name, second) applied to >= this many images = bulk
BURST_GAP_S = 2        # consecutive captureTime gap <= this = same burst
HASH_MATCH = 12        # dHash (64 bit) distance accepted as "same picture"
STRONG = 0.8
FULL_FRAC = 0.5        # labelled (any weight) >= this fraction of a folder = culled set,
                       # no unlabelled siblings to pair against
W = {"export": 1.0, "individual": 0.8, "batch": 0.2}

# camera frame names in the catalog; a "-N" suffix (duplicate / virtual copy) folds into the frame
FRAME_RE = re.compile(r"^(_NJS\d{4}|NJS_\d{4}|_?DSC_?\d{4,5}|_\d{7}|DJI_\d{14}_\d{4}_D"
                      r"|\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(?:_\d+)?|\d{14})(?:-\d+)?$")
NJS_RE = re.compile(r"^_NJS\d{4}$")          # counter diagnostics only
DERIV_RE = re.compile(r"^(.+?)-(?:编辑|已增强)")
VIDEO = {"mp4", "mov", "avi", "mts"}
LAST_DIGITS = re.compile(r"(\d+)\D*$")


def frame_base(name: str):
    m = FRAME_RE.match(name)
    return m.group(1) if m else None


def num(base: str) -> int:
    """Frame counter = last digit group of the base (_NJS0123 -> 123, DJI_..._0010_D -> 10)."""
    m = LAST_DIGITS.search(base)
    return int(m.group(1)) if m else 0


def parse_time(s: str):
    return dt.datetime.fromisoformat(s[:19]) if s else None


def norm_root(r: str) -> str:
    r = r.strip().replace("\\", "/")
    return r if r.endswith("/") else r + "/"


def parse_years(s: str):
    """'2025' / '2023,2024' / 'all' -> set of 'YYYY' strings, or None for all."""
    if s.strip().lower() == "all":
        return None
    return {y.strip() for y in s.split(",") if y.strip()}


# --------------------------------------------------------------------------- inventory

def scan_src(src, frames=None):
    """{(shoot, base): {'arw': path, 'dng': path, 'xmp': path}} for frames on a local disk."""
    frames = defaultdict(dict) if frames is None else frames
    for shoot in sorted(os.listdir(src)):
        d = os.path.join(src, shoot)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            stem, ext = os.path.splitext(f)
            b = frame_base(stem)
            if b and ext.lower()[1:] not in VIDEO:
                frames[(shoot, b)].setdefault(ext.lower()[1:], os.path.join(d, f))
    return frames


def open_catalog(path):
    return sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)


def catalog_rows(con):
    """(id, root, year, shoot, baseName, ext, captureTime) for images under a YYYY/ folder."""
    q = """select i.id_local, rf.absolutePath, fo.pathFromRoot, f.baseName, f.extension,
                  i.captureTime
           from Adobe_images i
           join AgLibraryFile f on i.rootFile = f.id_local
           join AgLibraryFolder fo on f.folder = fo.id_local
           join AgLibraryRootFolder rf on fo.rootFolder = rf.id_local"""
    for iid, root, pfr, base, ext, cap in con.execute(q):
        parts = [p for p in pfr.split("/") if p]
        if not parts or not re.fullmatch(r"\d{4}", parts[0]):
            continue                     # e.g. the Lightroom_Output root: exports, not frames
        yield iid, norm_root(root), parts[0], parts[-1], base, (ext or "").lower(), cap


def catalog_images(con, years, roots):
    """-> (img, derivs).

    img:    {(shoot, base): {'capture', 'ids', 'root', 'year'}} for the selected frames
    derivs: {image id of a '-编辑'/'-已增强' derivative: (shoot, base) of its source frame}
    """
    img = defaultdict(lambda: {"capture": None, "ids": [], "root": None, "year": None})
    derivs = {}
    for iid, root, year, shoot, base, ext, cap in catalog_rows(con):
        if (years and year not in years) or (roots and root not in roots) or ext in VIDEO:
            continue
        b = frame_base(base)
        if not b:
            m = DERIV_RE.match(base)
            if m and frame_base(m.group(1)):
                derivs[iid] = (shoot, frame_base(m.group(1)))
            continue
        rec = img[(shoot, b)]
        if rec["root"] not in (None, root):
            raise SystemExit(f"folder {shoot!r} exists under two roots; (folder, base) is ambiguous")
        rec["ids"].append(iid)
        rec["capture"] = rec["capture"] or parse_time(cap)
        rec["root"], rec["year"] = root, year
    return img, derivs


def step_kind(name):
    if name.startswith(EXPORT):
        return "export"
    if name.startswith(PASTE):
        return "paste"
    if not name.startswith(BOOKKEEPING):
        return "edit"
    return None


def bulk_steps(con):
    """{(name, round(dateCreated)): n_images} for labelling steps that hit >= BULK_MIN images
    in the same second, catalog-wide (one bulk session can span folders and years)."""
    hit = defaultdict(set)
    for iid, t, name in con.execute("select image, round(dateCreated), name "
                                    "from Adobe_libraryImageDevelopHistoryStep"):
        if name and step_kind(name):
            hit[(name, t)].add(iid)
    return {k: len(v) for k, v in hit.items() if len(v) >= BULK_MIN}


def catalog_history(con, img, bulk):
    """{key: [(kind, lr_seconds, name, bulk_group | None)]}, kind in edit/paste/export."""
    id2key = {i: k for k, r in img.items() for i in r["ids"]}
    hist = defaultdict(list)
    for iid, t, name in con.execute(
            "select image, dateCreated, name from Adobe_libraryImageDevelopHistoryStep"):
        k = id2key.get(iid)
        if k is None or not name:
            continue
        kind = step_kind(name)
        if kind is None:
            continue
        n = bulk.get((name, round(t)))
        g = None
        if n:
            when = (LR_EPOCH + dt.timedelta(seconds=round(t))).isoformat(sep=" ")
            g = f"bulk:{name.split(' (')[0]}@{when}x{n}"
        hist[k].append((kind, t, name, g))
    return hist


# --------------------------------------------------------------------------- batch detection

def batch_groups(events, prefix):
    """events: [(key, t_seconds)] for one action type -> {key: group_id} for batch members.

    An action is "batch" when >= BATCH_MIN frames that are consecutive in the counter
    (gap <= 2, allows one deleted frame) were hit within BATCH_WINDOW_S of each other.
    """
    out, gid = {}, 0
    by_shoot = defaultdict(list)
    for k, t in events:
        by_shoot[k[0]].append((t, k))
    for shoot, ev in by_shoot.items():
        ev.sort()
        clusters, cur = [], [ev[0]]
        for e in ev[1:]:
            if e[0] - cur[-1][0] <= BATCH_WINDOW_S:
                cur.append(e)
            else:
                clusters.append(cur)
                cur = [e]
        clusters.append(cur)
        for cl in clusters:
            keys = sorted({k for _, k in cl}, key=lambda k: num(k[1]))
            run = [keys[0]]
            for k in keys[1:] + [None]:
                if k is not None and num(k[1]) - num(run[-1][1]) <= 2:
                    run.append(k)
                    continue
                if len(run) >= BATCH_MIN:
                    gid += 1
                    for r in run:
                        out[r] = f"{prefix}{gid}:{shoot}:{run[0][1]}..{run[-1][1]}"
                if k is not None:
                    run = [k]
    return out


# --------------------------------------------------------------------------- XMP

CRS_ATTR = re.compile(r'crs:(\w+)="([^"]*)"')
CRS_ELEM = re.compile(r"<crs:(\w+)>(.*?)</crs:\1>", re.S)
XMP_MDATE = re.compile(r'xmp:MetadataDate="([^"]+)"')
FP_SKIP = {"RawFileName"}


def read_xmp(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    fp = sorted((k, v) for k, v in CRS_ATTR.findall(txt) if k not in FP_SKIP)
    fp += sorted((k, re.sub(r"\s+", " ", v)) for k, v in CRS_ELEM.findall(txt))
    m = XMP_MDATE.search(txt)
    mdate = dt.datetime.fromisoformat(m.group(1)).replace(tzinfo=None) if m else None
    return hash(tuple(fp)), mdate


def xmp_labels(frames):
    """-> ({key: 'individual'|group_id}, rep_keys). Identical fingerprint >= 2 frames = sync."""
    by_fp = defaultdict(list)
    info = {}
    for k, files in frames.items():
        if "xmp" in files:
            fp, md = read_xmp(files["xmp"])
            by_fp[(k[0], fp)].append(k)
            info[k] = md
    out, reps = {}, set()
    for (shoot, _), ks in by_fp.items():
        if len(ks) == 1:
            out[ks[0]] = "individual"
            continue
        ks.sort(key=lambda k: num(k[1]))
        gid = f"xmp:{shoot}:{ks[0][1]}..{ks[-1][1]}"
        for k in ks:
            out[k] = gid
        # the sync source is the frame whose metadata was written first
        reps.add(min(ks, key=lambda k: (info[k] or dt.datetime.max, num(k[1]))))
    return out, reps, info


# --------------------------------------------------------------------------- exports

def exif_dto(path):
    """EXIF DateTimeOriginal from JPEG or HEIC bytes (Pillow's EXIF parser on the TIFF blob)."""
    from PIL import Image
    data = open(path, "rb").read()
    m = re.search(rb"Exif\x00\x00(MM\x00\x2a|II\x2a\x00)", data)
    if not m:
        return None
    ex = Image.Exif()
    ex.load(data[m.start():m.start() + 262144])
    v = ex.get_ifd(0x8769).get(36867)
    return dt.datetime.strptime(v, "%Y:%m:%d %H:%M:%S") if v else None


def heic_gray(path, scale=8):
    """Decode a HEIC tile grid via ffmpeg (tiles scaled 1/scale, xstacked) -> PIL 'L'."""
    import numpy as np
    from PIL import Image
    pj = json.loads(subprocess.run(
        [FFPROBE, "-v", "error", "-show_stream_groups", "-show_streams", "-of", "json", path],
        capture_output=True, check=True).stdout.decode("utf-8"))
    groups = [g for g in pj.get("stream_groups", []) if g.get("type") == "Tile Grid"]
    if not groups:
        out = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", "0:0", "-frames:v", "1",
                              "-f", "image2pipe", "-c:v", "png", "-"],
                             capture_output=True, check=True).stdout
        return Image.open(io.BytesIO(out)).convert("L")
    comp = groups[0]["components"][0]
    st = {s["index"]: s for s in pj["streams"]}
    subs = comp["subcomponents"]
    tw, th = st[subs[0]["stream_index"]]["width"], st[subs[0]["stream_index"]]["height"]
    sw, sh = tw // scale, th // scale
    W_, H_ = comp["width"] // scale, comp["height"] // scale
    parts = [f"[0:{s['stream_index']}]scale={sw}:{sh}[t{i}]" for i, s in enumerate(subs)]
    layout = "|".join(f"{s['tile_horizontal_offset'] // scale}_{s['tile_vertical_offset'] // scale}"
                      for s in subs)
    ins = "".join(f"[t{i}]" for i in range(len(subs)))
    fc = ";".join(parts) + f";{ins}xstack=inputs={len(subs)}:layout={layout}:fill=black," \
                           f"crop={W_}:{H_}:0:0,format=gray[out]"
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-filter_complex", fc, "-map", "[out]",
                          "-frames:v", "1", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return Image.fromarray(np.frombuffer(raw, np.uint8)[:W_ * H_].reshape(H_, W_))


def dhash_dist(export_img, preview_img):
    """Min dHash distance over the 4 rotations of the export (previews carry no orientation).
    Audit only -- matches are decided by capture time -- so it is skipped without imagehash."""
    try:
        import imagehash
    except ImportError:
        return None
    hp = imagehash.dhash(preview_img)
    return min(hp - imagehash.dhash(export_img.rotate(a, expand=True)) for a in (0, 90, 180, 270))


def preview_img(files):
    from PIL import Image
    from rawscreener import extract_preview
    for ext in ("arw", "dng"):
        if ext in files:
            jpg, _, _ = extract_preview(files[ext])
            return Image.open(io.BytesIO(jpg)).convert("L")
    return None


def match_exports(exports_dir, frames, img, years):
    """-> per-file records; a frame is confirmed only if EXIF DTO == captureTime.

    Candidates are all selected frames (catalog + local disk) with the export's base; the one
    whose captureTime equals the DTO wins. dHash is recorded (only when the RAW is on a local
    disk -- the NAS is not read) but is NOT the verifier: cropped / straightened exports of the
    true frame score 15-25, the same range as different photos with the same counter (17-33).
    """
    from PIL import Image
    by_base = defaultdict(list)
    for k in sorted(set(frames) | set(img)):
        by_base[k[1]].append(k)
    recs = []
    for f in sorted(os.listdir(exports_dir)):
        stem, ext = os.path.splitext(f)
        b = frame_base(stem)
        if not b:
            continue
        path = os.path.join(exports_dir, f)
        dto = exif_dto(path)
        in_scope = dto is not None and (years is None or str(dto.year) in years)
        rec = {"file": f, "base": b, "key": None, "exif_dto": str(dto),
               "status": "raw_missing" if in_scope else "out_of_scope_year"}
        cands = by_base.get(b, [])
        if cands:
            hit = [k for k in cands if dto is not None and img.get(k, {}).get("capture") == dto]
            k = hit[0] if hit else cands[0]
            cap = img.get(k, {}).get("capture")
            mtime = dt.datetime.fromtimestamp(os.path.getmtime(path))
            rec.update(shoot=k[0], capture=str(cap), exif_dto=str(dto), mtime=str(mtime)[:19],
                       n_candidates=len(cands))
            if dto is not None and cap is not None and dto == cap:
                rec["status"] = "confirmed"
            elif dto is not None and cap is not None:
                rec["status"] = "different_capture"  # same counter value(s), different photo(s)
            elif cap is not None and mtime < cap:
                rec["status"] = "different_capture"  # exported before the frame existed
            else:
                rec["status"] = "unverified"
            if k in frames:                          # local RAW only; never read the NAS
                try:
                    ex = heic_gray(path) if ext.lower() == ".heic" else Image.open(path).convert("L")
                    pv = preview_img(frames[k])
                    rec["dhash"] = dhash_dist(ex, pv) if pv is not None else None
                except Exception as e:  # noqa: BLE001 - report, never crash the label run
                    rec["dhash_error"] = f"{type(e).__name__}: {e}"[:200]
            if rec["status"] == "unverified" and rec.get("dhash") is not None \
                    and rec["dhash"] <= HASH_MATCH:
                rec["status"] = "confirmed_hash_only"
            if rec["status"] in ("confirmed", "confirmed_hash_only"):
                rec["key"] = k
        recs.append(rec)
    return recs


# --------------------------------------------------------------------------- analyses

def bursts(img):
    """{key: burst_id}; consecutive captureTime gap <= BURST_GAP_S within a shoot."""
    out, by_shoot = {}, defaultdict(list)
    for k, r in img.items():
        if r["capture"]:
            by_shoot[k[0]].append((r["capture"], num(k[1]), k))
    for shoot, ev in by_shoot.items():
        ev.sort()
        bid, prev = 0, None
        for t, _, k in ev:
            if prev is None or (t - prev).total_seconds() > BURST_GAP_S:
                bid += 1
            out[k] = f"{shoot}#{bid}"
            prev = t
    return out


def dng_conversion(frames):
    """Contiguity of ARW->DNG conversion per shoot: runs of converted frames in counter order."""
    rep = {}
    for shoot in sorted({k[0] for k in frames}):
        ks = sorted((k for k in frames if k[0] == shoot), key=lambda k: num(k[1]))
        has = [("dng" in frames[k]) for k in ks]
        n_dng = sum(has)
        if n_dng == 0:
            continue
        runs, cur = [], 0
        for h in has + [False]:
            if h:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        rep[shoot] = {"frames": len(ks), "with_dng": n_dng,
                      "arw_and_dng": sum(1 for k in ks if {"arw", "dng"} <= set(frames[k])),
                      "dng_only": sum(1 for k in ks if "dng" in frames[k] and "arw" not in frames[k]),
                      "runs": len(runs), "max_run": max(runs), "singleton_runs": runs.count(1),
                      "frac_in_runs_ge10": round(sum(r for r in runs if r >= 10) / n_dng, 3)}
    return rep


def counter_gaps(frames):
    out = {}
    for shoot in sorted({k[0] for k in frames}):
        ns = sorted({num(k[1]) for k in frames if k[0] == shoot})
        gaps = [b - a - 1 for a, b in zip(ns, ns[1:]) if b - a > 1]
        out[shoot] = {"first": ns[0], "last": ns[-1], "present": len(ns),
                      "missing": ns[-1] - ns[0] + 1 - len(ns), "gap_runs": len(gaps),
                      "max_gap": max(gaps, default=0)}
    return out


def pairwise_stats(labels, burst_size, pos_by_burst):
    """Usable (positive, unlabelled-sibling) pairs for weight >= STRONG positives."""
    strong_bursts = Counter(L["burst"] for L in labels if L["weight"] >= STRONG and L["burst"])
    pairs = sizes = 0
    for b, n_pos in strong_bursts.items():
        neg = burst_size[b] - len(pos_by_burst[b])
        pairs += n_pos * neg
        sizes += burst_size[b]
    usable = [b for b in strong_bursts if burst_size[b] - len(pos_by_burst[b]) > 0]
    return {"bursts_with_strong_positive": len(strong_bursts),
            "bursts_with_strong_positive_and_negative_sibling": len(usable),
            "strong_positive_singleton_bursts": sum(1 for b in strong_bursts if burst_size[b] == 1),
            "pairs_strong_vs_unlabelled_sibling": pairs,
            "mean_burst_size_of_strong": round(sizes / max(1, len(strong_bursts)), 1)}


# --------------------------------------------------------------------------- main

def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--catalog", default=DEF_CATALOG)
    ap.add_argument("--years", default=DEF_YEARS,
                    help="comma list of capture-folder years, or 'all' (default %(default)s)")
    ap.add_argument("--roots", default=None,
                    help="comma list of catalog root folders to keep, e.g. P:/DSLR/ (default: all)")
    ap.add_argument("--scan-roots", default=DEF_SCAN_ROOTS,
                    help="local roots whose YYYY/<shoot> folders are listed for XMP / DNG stats; "
                         "'' = none. Never put a NAS root here.")
    ap.add_argument("--exports", default=DEF_EXPORTS)
    ap.add_argument("--out", default=DEF_OUT)
    a = ap.parse_args(argv)
    years = parse_years(a.years)
    roots = {norm_root(r) for r in a.roots.split(",") if r.strip()} if a.roots else None
    scan_roots = [norm_root(r) for r in a.scan_roots.split(",") if r.strip()]

    con = open_catalog(a.catalog)
    img, derivs = catalog_images(con, years, roots)
    sel_years = sorted({r["year"] for r in img.values()}) if years is None else sorted(years)

    frames = defaultdict(dict)                  # local files only
    where = {}                                  # key -> (root, year) for disk-only frames
    for sr in scan_roots:
        if roots and sr not in roots:
            continue
        for y in sel_years:
            d = os.path.join(sr, y)
            if os.path.isdir(d):
                before = set(frames)
                scan_src(d, frames)
                for k in set(frames) - before:
                    where.setdefault(k, (sr, y))

    bulk = bulk_steps(con)
    hist = catalog_history(con, img, bulk)
    burst = bursts(img)

    def root_year(k):
        r = img.get(k)
        return (r["root"], r["year"]) if r else where.get(k, (None, None))

    # --- catalog history: bulk steps removed, then per-action batch detection
    lab = defaultdict(lambda: {"sources": set(), "weight": 0.0, "group": None})

    def add(k, src, w, group=None):
        r = lab[k]
        r["sources"].add(src)
        r["weight"] = max(r["weight"], w)
        if group and not r["group"]:
            r["group"] = group

    ev = defaultdict(list)                       # non-bulk steps: (key, first time)
    raw_kind = defaultdict(set)                  # any step of the kind, bulk or not
    bulk_only = defaultdict(dict)                # kind -> {key: bulk group}
    for k, steps in hist.items():
        for kind in ("edit", "paste", "export"):
            st = [(t, g) for kd, t, _, g in steps if kd == kind]
            if not st:
                continue
            raw_kind[kind].add(k)
            ts = [t for t, g in st if g is None]
            if ts:
                ev[kind].append((k, min(ts)))
            else:
                bulk_only[kind][k] = min(st)[1]
    # an edit only counts as batch if it is itself a run; pastes are batch by definition
    edit_batch = batch_groups(ev["edit"], "edit")
    export_batch = batch_groups(ev["export"], "export")
    paste_batch = batch_groups(ev["paste"], "paste")
    for k, _ in ev["edit"]:
        if k in edit_batch:
            add(k, "edit_batch", W["batch"], edit_batch[k])
        else:
            add(k, "edit_catalog", W["individual"])
    for k, _ in ev["paste"]:
        add(k, "paste_batch", W["batch"], paste_batch.get(k, f"paste:{k[0]}:{k[1]}"))
    for k, _ in ev["export"]:
        if k in export_batch:
            add(k, "export_batch", W["batch"], export_batch[k])
        else:
            add(k, "export_catalog", W["export"])

    # --- Photoshop / Enhance derivatives
    deriv_keys = {k for k in derivs.values() if k in img}
    for k in deriv_keys:
        add(k, "derivative_file", W["export"])

    # --- XMP sidecars (local disks only)
    xmp, xmp_reps, xmp_mdate = xmp_labels(frames)
    for k, v in xmp.items():
        if v == "individual":
            add(k, "xmp_individual", W["individual"])
        else:
            add(k, "xmp_batch", W["batch"], v)
            if k in xmp_reps:
                lab[k]["sources"].add("xmp_batch_source")

    # --- export files
    exp = match_exports(a.exports, frames, img, years)
    for r in exp:
        if r["key"]:
            add(r["key"], "export_file" if r["status"] == "confirmed" else "export_file_hash_only",
                W["export"] if r["status"] == "confirmed" else W["individual"])

    # --- assemble
    labels = []
    for k in sorted(lab, key=lambda k: (k[0], num(k[1]), k[1])):
        r = lab[k]
        root, year = root_year(k)
        labels.append({"shoot": k[0], "base": k[1], "label": 1, "weight": round(r["weight"], 2),
                       "sources": sorted(r["sources"]), "group": r["group"], "burst": burst.get(k),
                       "root": root, "year": year})

    burst_size = Counter(burst.values())
    pos_by_burst = defaultdict(set)
    for L in labels:
        if L["burst"]:
            pos_by_burst[L["burst"]].add(L["base"])

    def usable(L):
        b = L["burst"]
        return bool(b) and burst_size[b] >= 2 and burst_size[b] - len(pos_by_burst[b]) >= 1

    strong = [L for L in labels if L["weight"] >= STRONG]
    frames_per_shoot = Counter(k[0] for k in img)
    shoot_ry = {}
    for k in img:
        shoot_ry.setdefault(k[0], root_year(k))
    per_shoot = defaultdict(lambda: {"strong": 0, "strong_in_burst_with_neg_sibling": 0,
                                      "weak": 0})
    for L in labels:
        s = per_shoot[L["shoot"]]
        if L["weight"] >= STRONG:
            s["strong"] += 1
            if usable(L):
                s["strong_in_burst_with_neg_sibling"] += 1
        else:
            s["weak"] += 1
    for shoot, s in per_shoot.items():
        n = frames_per_shoot.get(shoot, 0)
        s["frames"] = n
        s["root"], s["year"] = shoot_ry.get(shoot) or where.get(
            next((k for k in frames if k[0] == shoot), None), (None, None))
        s["labelled_frac"] = round((s["strong"] + s["weak"]) / n, 3) if n else None
        s["fully_labelled"] = bool(n) and s["strong"] + s["weak"] >= FULL_FRAC * n
    fully = sorted(sh for sh, s in per_shoot.items() if s["fully_labelled"])

    per_year = {}
    for y in sorted({ry[1] for ry in shoot_ry.values() if ry[1]} | {L["year"] for L in labels
                                                                      if L["year"]}):
        def yk(keys):
            return sum(1 for k in keys if root_year(k)[1] == y)
        ys = [L for L in labels if L["year"] == y]
        per_year[y] = {
            "catalog_frames": yk(img),
            "frames_with_edit_steps": yk(raw_kind["edit"]),
            "edit_bulk_only": yk(bulk_only["edit"]),
            "edit_after_bulk": yk(k for k, _ in ev["edit"]),
            "edit_consecutive_batch": yk(edit_batch),
            "edit_individual": yk(k for k, _ in ev["edit"] if k not in edit_batch),
            "frames_with_export_steps": yk(raw_kind["export"]),
            "export_bulk_only": yk(bulk_only["export"]),
            "export_consecutive_batch": yk(export_batch),
            "export_individual": yk(k for k, _ in ev["export"] if k not in export_batch),
            "frames_with_paste": yk(raw_kind["paste"]),
            "paste_bulk_only": yk(bulk_only["paste"]),
            "derivative_frames": yk(deriv_keys),
            "export_files_confirmed": yk({r["key"] for r in exp if r["key"]}),
            "labels": len(ys),
            "strong": sum(1 for L in ys if L["weight"] >= STRONG),
            "strong_in_burst_with_neg_sibling": sum(1 for L in ys
                                                    if L["weight"] >= STRONG and usable(L)),
            "weak": sum(1 for L in ys if L["weight"] < STRONG),
            "fully_labelled_folders": [sh for sh in fully if per_shoot[sh]["year"] == y],
        }

    raw_counts = {
        "xmp_files": sum(1 for f in frames.values() if "xmp" in f),
        "xmp_individual": sum(1 for v in xmp.values() if v == "individual"),
        "xmp_batch_members": sum(1 for v in xmp.values() if v != "individual"),
        "xmp_batch_groups": len({v for v in xmp.values() if v != "individual"}),
        "catalog_frames_with_edit_steps": len(ev["edit"]),
        "catalog_edit_batch_members": len(edit_batch),
        "catalog_frames_with_paste": len(ev["paste"]),
        "catalog_frames_with_export": len(ev["export"]),
        "catalog_export_batch_members": len(export_batch),
        "catalog_export_batch_groups": len(set(export_batch.values())),
        "catalog_edit_bulk_only": len(bulk_only["edit"]),
        "catalog_export_bulk_only": len(bulk_only["export"]),
        "catalog_paste_bulk_only": len(bulk_only["paste"]),
        "bulk_step_sessions": len(bulk),
        "derivative_frames": len(deriv_keys),
        "export_files": len(exp),
        "export_files_by_status": dict(Counter(r["status"] for r in exp)),
        "export_frames_confirmed": len({r["key"] for r in exp if r["key"]}),
    }
    summary = {
        "years": sel_years, "roots": sorted(roots) if roots else "all", "scan_roots": scan_roots,
        "raw": raw_counts,
        "labels_total": len(labels),
        "labels_weight_ge_0.8": len(strong),
        "by_source_after_merge": dict(Counter(s for L in labels for s in L["sources"])),
        "per_year": per_year,
        "per_shoot": dict(sorted(per_shoot.items())),
        "fully_labelled_folders": {sh: {k: per_shoot[sh][k] for k in
                                        ("root", "frames", "strong", "weak", "labelled_frac")}
                                   for sh in fully},
        "strong_in_burst_with_neg_sibling": sum(v["strong_in_burst_with_neg_sibling"]
                                                for v in per_shoot.values()),
        "pairwise": pairwise_stats(labels, burst_size, pos_by_burst),
        "catalog_frames_without_capture_time": sum(1 for k in frames if k not in img),
        "dng_conversion": dng_conversion({k: v for k, v in frames.items() if NJS_RE.match(k[1])}),
        "counter_gaps": counter_gaps({k: v for k, v in frames.items() if NJS_RE.match(k[1])}),
        "params": {"BATCH_MIN": BATCH_MIN, "BATCH_WINDOW_S": BATCH_WINDOW_S,
                   "BULK_MIN": BULK_MIN, "BURST_GAP_S": BURST_GAP_S, "HASH_MATCH": HASH_MATCH,
                   "FULL_FRAC": FULL_FRAC, "weights": W},
    }
    doc = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
           "labels": labels, "exports": exp, "summary": summary}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1, default=str)

    print(json.dumps({k: summary[k] for k in ("years", "raw", "labels_total",
                                              "labels_weight_ge_0.8", "by_source_after_merge",
                                              "per_year", "fully_labelled_folders",
                                              "strong_in_burst_with_neg_sibling", "pairwise")},
                     ensure_ascii=False, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
