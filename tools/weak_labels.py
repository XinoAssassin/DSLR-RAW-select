#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Weak "the user chose this frame" labels for the 2025 library.

Sources (all read-only; nothing is written next to the RAWs or into the catalog):

  export_file     a file in Lightroom_Output whose EXIF DateTimeOriginal equals the frame's
                  catalog captureTime (and whose dHash matches the RAW's embedded preview).
                  The _NJS counter wraps across years, so basename alone is NOT trusted.
  export_catalog  a "导出 - 硬盘" history step on the image.
  edit_catalog    any develop history step that is not bookkeeping (导入/复位设置/源元数据/导出)
                  and not a paste (粘贴设置/同步设置).
  xmp_individual  an .xmp sidecar whose develop fingerprint is unique in the shoot.
  xmp_batch / paste_batch / export_batch
                  the same action applied to a run of >= BATCH_MIN consecutive frames within
                  BATCH_WINDOW_S seconds (or an identical XMP fingerprint): one Sync/Paste/
                  bulk export, not N choices. Members get a low weight and a shared group id.
  dng_convert     measured BULK (contiguous ranges, whole folders) -> reported, never labelled.

Usage:
    python tools/weak_labels.py [--catalog LRCAT] [--src DIR] [--exports DIR] [--out JSON]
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
DEF_SRC = r"D:\Pictures\DSLRs\2025"
DEF_EXPORTS = r"D:\GoogleDrive\Lightroom_Output"
DEF_OUT = os.path.join(tempfile.gettempdir(), "weak_labels.json")
FFMPEG = r"T:\ffmpeg\ffmpeg.exe"
FFPROBE = r"T:\ffmpeg\ffprobe.exe"

BOOKKEEPING = ("导入", "复位设置", "源元数据", "导出")
PASTE = ("粘贴设置", "同步设置")
EXPORT = "导出 - 硬盘"
LR_EPOCH = dt.datetime(2001, 1, 1)          # Lightroom dateCreated = seconds since 2001-01-01
BATCH_MIN = 3          # >= this many consecutive frames hit by one action = batch
BATCH_WINDOW_S = 60    # action timestamps within this many seconds = one action
BURST_GAP_S = 2        # consecutive captureTime gap <= this = same burst
HASH_MATCH = 12        # dHash (64 bit) distance accepted as "same picture"
W = {"export": 1.0, "individual": 0.8, "batch": 0.2}

FRAME_RE = re.compile(r"^(_NJS\d{4})(?:-\d+)?$")


def frame_base(name: str):
    m = FRAME_RE.match(name)
    return m.group(1) if m else None


def num(base: str) -> int:
    return int(base[4:8])


def parse_time(s: str):
    return dt.datetime.fromisoformat(s[:19]) if s else None


# --------------------------------------------------------------------------- inventory

def scan_src(src):
    """{(shoot, base): {'arw': path, 'dng': path, 'xmp': path}} for _NJS frames on disk."""
    frames = defaultdict(dict)
    for shoot in sorted(os.listdir(src)):
        d = os.path.join(src, shoot)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            stem, ext = os.path.splitext(f)
            b = frame_base(stem)
            if b:
                frames[(shoot, b)].setdefault(ext.lower()[1:], os.path.join(d, f))
    return frames


def open_catalog(path):
    return sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)


def catalog_images(con):
    """{(shoot, base): {'capture': datetime, 'ids': [id_local,...]}} for 2025 frames."""
    out = defaultdict(lambda: {"capture": None, "ids": []})
    q = """select i.id_local, fo.pathFromRoot, f.baseName, i.captureTime
           from Adobe_images i
           join AgLibraryFile f on i.rootFile = f.id_local
           join AgLibraryFolder fo on f.folder = fo.id_local
           join AgLibraryRootFolder rf on fo.rootFolder = rf.id_local
           where fo.pathFromRoot like '2025/%' and rf.absolutePath = 'D:/Pictures/DSLRs/'"""
    for iid, pfr, base, cap in con.execute(q):
        b = frame_base(base)
        if not b:
            continue
        rec = out[(pfr.split("/")[1], b)]
        rec["ids"].append(iid)
        rec["capture"] = rec["capture"] or parse_time(cap)
    return out


def catalog_history(con, img):
    """{key: [(kind, lr_seconds, name)]} with kind in edit/paste/export."""
    id2key = {i: k for k, r in img.items() for i in r["ids"]}
    hist = defaultdict(list)
    for iid, t, name in con.execute(
            "select image, dateCreated, name from Adobe_libraryImageDevelopHistoryStep"):
        k = id2key.get(iid)
        if k is None or not name:
            continue
        if name.startswith(EXPORT):
            hist[k].append(("export", t, name))
        elif name.startswith(PASTE):
            hist[k].append(("paste", t, name))
        elif not name.startswith(BOOKKEEPING):
            hist[k].append(("edit", t, name))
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


def match_exports(exports_dir, frames, img):
    """-> per-file records; a frame is confirmed only if EXIF DTO == captureTime.

    dHash is recorded but is NOT the verifier: cropped / straightened exports of the true
    frame score 15-25, the same range as different photos with the same counter (17-33).
    """
    from PIL import Image
    by_base = defaultdict(list)
    for k in frames:
        by_base[k[1]].append(k)
    recs = []
    for f in sorted(os.listdir(exports_dir)):
        stem, ext = os.path.splitext(f)
        b = frame_base(stem)
        if not b:
            continue
        path = os.path.join(exports_dir, f)
        dto = exif_dto(path)
        rec = {"file": f, "base": b, "key": None, "exif_dto": str(dto),
               "status": "raw_missing" if dto and dto.year == 2025 else "no_2025_frame"}
        cands = by_base.get(b, [])
        if cands:
            k = cands[0]
            cap = img.get(k, {}).get("capture")
            mtime = dt.datetime.fromtimestamp(os.path.getmtime(path))
            rec.update(shoot=k[0], capture=str(cap), exif_dto=str(dto), mtime=str(mtime)[:19])
            if dto is not None and cap is not None and dto == cap:
                rec["status"] = "confirmed"
            elif dto is not None and cap is not None:
                rec["status"] = "different_capture"  # same counter value, different photo
            elif cap is not None and mtime < cap:
                rec["status"] = "different_capture"  # exported before the 2025 frame existed
            else:
                rec["status"] = "unverified"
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
    """Usable (positive, unlabelled-sibling) pairs for weight >= 0.8 positives."""
    strong_bursts = Counter(L["burst"] for L in labels if L["weight"] >= 0.8 and L["burst"])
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
    ap.add_argument("--src", default=DEF_SRC)
    ap.add_argument("--exports", default=DEF_EXPORTS)
    ap.add_argument("--out", default=DEF_OUT)
    a = ap.parse_args(argv)

    frames = scan_src(a.src)
    con = open_catalog(a.catalog)
    img = catalog_images(con)
    hist = catalog_history(con, img)
    burst = bursts(img)

    # --- catalog history: per-action batch detection
    lab = defaultdict(lambda: {"sources": set(), "weight": 0.0, "group": None})

    def add(k, src, w, group=None):
        r = lab[k]
        r["sources"].add(src)
        r["weight"] = max(r["weight"], w)
        if group and not r["group"]:
            r["group"] = group

    ev = defaultdict(list)
    for k, steps in hist.items():
        for kind in ("edit", "paste", "export"):
            ts = [t for kd, t, _ in steps if kd == kind]
            if ts:
                ev[kind].append((k, min(ts)))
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

    # --- XMP sidecars
    xmp, xmp_reps, xmp_mdate = xmp_labels(frames)
    for k, v in xmp.items():
        if v == "individual":
            add(k, "xmp_individual", W["individual"])
        else:
            add(k, "xmp_batch", W["batch"], v)
            if k in xmp_reps:
                lab[k]["sources"].add("xmp_batch_source")

    # --- export files
    exp = match_exports(a.exports, frames, img)
    for r in exp:
        if r["key"]:
            add(r["key"], "export_file" if r["status"] == "confirmed" else "export_file_hash_only",
                W["export"] if r["status"] == "confirmed" else W["individual"])

    # --- assemble
    labels = []
    for k in sorted(lab, key=lambda k: (k[0], num(k[1]))):
        r = lab[k]
        b = burst.get(k)
        labels.append({"shoot": k[0], "base": k[1], "label": 1, "weight": round(r["weight"], 2),
                       "sources": sorted(r["sources"]), "group": r["group"], "burst": b})

    burst_size = Counter(burst.values())
    pos_by_burst = defaultdict(set)
    for L in labels:
        if L["burst"]:
            pos_by_burst[L["burst"]].add(L["base"])
    strong = [L for L in labels if L["weight"] >= 0.8]
    per_shoot = defaultdict(lambda: {"strong": 0, "strong_in_burst_with_neg_sibling": 0,
                                      "weak": 0})
    for L in labels:
        s = per_shoot[L["shoot"]]
        if L["weight"] >= 0.8:
            s["strong"] += 1
            b = L["burst"]
            if b and burst_size[b] - len(pos_by_burst[b]) >= 1 and burst_size[b] >= 2:
                s["strong_in_burst_with_neg_sibling"] += 1
        else:
            s["weak"] += 1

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
        "export_files": len(exp),
        "export_files_by_status": dict(Counter(r["status"] for r in exp)),
        "export_frames_confirmed": len({r["key"] for r in exp if r["key"]}),
    }
    summary = {
        "raw": raw_counts,
        "labels_total": len(labels),
        "labels_weight_ge_0.8": len(strong),
        "by_source_after_merge": dict(Counter(s for L in labels for s in L["sources"])),
        "per_shoot": dict(sorted(per_shoot.items())),
        "strong_in_burst_with_neg_sibling": sum(v["strong_in_burst_with_neg_sibling"]
                                                for v in per_shoot.values()),
        "pairwise": pairwise_stats(labels, burst_size, pos_by_burst),
        "catalog_frames_without_capture_time": sum(1 for k in frames if k not in img),
        "dng_conversion": dng_conversion(frames),
        "counter_gaps": counter_gaps(frames),
        "params": {"BATCH_MIN": BATCH_MIN, "BATCH_WINDOW_S": BATCH_WINDOW_S,
                   "BURST_GAP_S": BURST_GAP_S, "HASH_MATCH": HASH_MATCH, "weights": W},
    }
    doc = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
           "labels": labels, "exports": exp, "summary": summary}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1, default=str)

    print(json.dumps({k: summary[k] for k in ("raw", "labels_total", "labels_weight_ge_0.8",
                                              "by_source_after_merge", "per_shoot",
                                              "strong_in_burst_with_neg_sibling", "pairwise")},
                     ensure_ascii=False, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
