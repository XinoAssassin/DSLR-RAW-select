#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Per-image COMPONENT features for the active-learning ranker.

Adds a `features` table (one row per photos.id) to the index.sqlite that
`rawscreener.py` builds, for EVERY indexed photo with a preview -- not just finalists.
The ranker needs components that can disagree ("sharp but poorly composed"), so each
signal is stored separately; nothing here is combined into a score.

Two stages, run concurrently (CPU decode in a process pool, GPU work in this process):

  iqa   GPU, on the cached embedded preview capped at 1024 px long side
        -> topiq_nr, musiq, clipiqa          (nima / laion_aes already live in photos)
  half  CPU, rawpy half_size decode of src_path (same params as rawscreener S6)
        -> focus:    log1p Laplacian variance on the whole half image, on the sharpest and
                     median tile of a 4x4 grid (subject-focus proxy), and on the largest
                     face crop. The preview is blind to misfocus below ~1.5 full-res px;
                     half is not, so these are THE focus signals.
        -> faces:    YuNet on the half image (downscaled for detection): count, largest
                     face width in FULL-frame px, largest face area fraction, best score.
                     Eyes are skipped: the eye-openness model (mediapipe) is not installed
                     in this interpreter.
        -> exposure: mean luminance, clip_hi (>=250), clip_lo (<=5) on the half image.
        -> composition proxy: centroid of Laplacian energy on a 512 px blur-robust
                     thumbnail; distance to nearest rule-of-thirds point and to center.
                     A crude proxy, not a composition model.

Idempotent per stage: a stage is skipped for a row once its marker column is non-null
(`topiq_nr` for iqa, `half_ok` for half; half_ok=0 records a failed decode so it is not
retried forever -- delete the row or reset half_ok to NULL to retry).

Usage:
    python tools/features.py --cache <dir> [--shoot X] [--limit N] [--workers 6]
                             [--stage all|iqa|half]
"""
from __future__ import annotations

import argparse
import math
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor

try:  # GBK console on this box
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
YUNET_CANDIDATES = [
    os.path.join(os.path.dirname(HERE), "tmp", "yunet.onnx"),
    os.path.join(os.environ.get("TEMP", ""), "yunet.onnx"),
    r"C:\Users\phnjs\AppData\Local\Temp\yunet.onnx",
]

IQA_CAP = 1024          # AGENTS.md: transformer IQA OOMs uncapped (39 GB on 8K)
FACE_DET_LONG = 1920    # YuNet input long side (half is ~3984): 60 full-px faces ~ 14 px here
FACE_SCORE = 0.6        # same threshold as the EXP 5 face scans
GRID = 4
COMMIT_EVERY = 50

# libraw sizes.flip -> preview rotation (the preview JPEG carries no orientation).
# Mirrors rawscreener.ORIENT_ROT; rawpy.postprocess already orients the half image.
ORIENT_ROT = {0: None, 3: 2, 5: -1, 6: 1}

# column -> SQL type. All features are REAL (counts included) so the ranker can treat
# the table as one numeric matrix.
COLUMNS = [
    # iqa stage (preview, 1024 cap)
    ("topiq_nr", "REAL"), ("musiq", "REAL"), ("clipiqa", "REAL"),
    ("t_iqa_f", "REAL"),
    # half stage
    ("half_ok", "REAL"), ("half_w", "REAL"), ("half_h", "REAL"),
    ("lapvar_half_log", "REAL"),        # log1p var(Laplacian), whole half image
    ("lapvar_half_tile_max", "REAL"),   # log1p, sharpest of 4x4 tiles
    ("lapvar_half_tile_med", "REAL"),   # log1p, median tile (tile_max - tile_med = isolation)
    ("tile_max_cx", "REAL"), ("tile_max_cy", "REAL"),   # sharpest tile centre, 0..1
    ("lapvar_face", "REAL"),            # log1p, largest face crop; NULL if no face
    # log1p var(Laplacian) on a small patch around each YuNet eye landmark (radius 0.12 x face
    # width), sharper / softer eye. The whole-face crop is fooled by sharp props and hair near the
    # face (2025-05-17 _NJS2637-2642: face crop ranked a soft frame 3rd of 6; eye patches separate
    # the 4 soft frames, 8.7-10.3, from the 2 sharp ones, 30.6-34.2). NULL if no face.
    ("lapvar_eye_max", "REAL"), ("lapvar_eye_min", "REAL"),
    ("eyes_v", "REAL"),                 # set when the eye-patch features were computed
    ("face_count", "REAL"),
    ("face_max_px", "REAL"),            # largest face width, FULL-frame px; 0 if none
    ("face_area_frac", "REAL"),         # largest face area / frame area; 0 if none
    ("face_score_max", "REAL"),         # YuNet confidence of best face; NULL if none
    ("face_cx", "REAL"), ("face_cy", "REAL"),          # largest face centre, 0..1
    ("mean_half", "REAL"), ("clip_hi_half", "REAL"), ("clip_lo_half", "REAL"),
    ("subj_cx", "REAL"), ("subj_cy", "REAL"),          # Laplacian-energy centroid, 0..1
    ("subj_thirds_dist", "REAL"),       # dist to nearest thirds point (frame-diag units)
    ("subj_center_dist", "REAL"),       # dist to frame centre (frame-diag units)
    ("t_half_f", "REAL"),
]


def find_yunet():
    for p in YUNET_CANDIDATES:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("yunet.onnx not found in: " + ", ".join(YUNET_CANDIDATES))


def ensure_table(con):
    con.execute("""CREATE TABLE IF NOT EXISTS features (
                     id INTEGER PRIMARY KEY REFERENCES photos(id))""")
    have = {r[1] for r in con.execute("PRAGMA table_info(features)")}
    for name, typ in COLUMNS:
        if name not in have:
            con.execute(f"ALTER TABLE features ADD COLUMN {name} {typ}")
    con.commit()


def upsert(con, pid, vals: dict):
    cols = list(vals)
    q = (f"INSERT INTO features(id,{','.join(cols)}) VALUES(?{',?' * len(cols)}) "
         f"ON CONFLICT(id) DO UPDATE SET " + ",".join(f"{c}=excluded.{c}" for c in cols))
    con.execute(q, (pid, *[vals[c] for c in cols]))


# ===========================================================================
# half stage -- runs in worker processes
# ===========================================================================

_DET = None


def _init_worker(yunet_path):
    global _DET
    import cv2
    cv2.setNumThreads(1)      # 6 processes; don't let each spawn 32 threads
    _DET = (yunet_path, None)


def _thirds_dist(cx, cy, w, h):
    diag = math.hypot(w, h)
    pts = [(a * w, b * h) for a in (1 / 3, 2 / 3) for b in (1 / 3, 2 / 3)]
    x, y = cx * w, cy * h
    d3 = min(math.hypot(x - px, y - py) for px, py in pts) / diag
    dc = math.hypot(x - w / 2, y - h / 2) / diag
    return d3, dc


def _half_worker(args):
    pid, src = args
    t0 = time.time()
    try:
        import cv2
        import numpy as np
        import rawpy
        global _DET
        with rawpy.imread(src) as raw:
            # identical params to rawscreener S6, so lapvar_half_log ~ log1p(photos.lapvar_half)
            rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
        h, w = rgb.shape[:2]
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        out = {"half_ok": 1.0, "half_w": float(w), "half_h": float(h)}

        lap = cv2.Laplacian(g, cv2.CV_32F)
        out["lapvar_half_log"] = math.log1p(float(lap.var()))
        tiles = []
        for i in range(GRID):
            for j in range(GRID):
                y0, y1 = h * i // GRID, h * (i + 1) // GRID
                x0, x1 = w * j // GRID, w * (j + 1) // GRID
                tiles.append((float(lap[y0:y1, x0:x1].var()), (j + 0.5) / GRID, (i + 0.5) / GRID))
        tv = sorted(t[0] for t in tiles)
        best = max(tiles, key=lambda t: t[0])
        out["lapvar_half_tile_max"] = math.log1p(best[0])
        out["lapvar_half_tile_med"] = math.log1p(0.5 * (tv[len(tv) // 2 - 1] + tv[len(tv) // 2]))
        out["tile_max_cx"], out["tile_max_cy"] = best[1], best[2]
        del lap

        out["mean_half"] = float(g.mean())
        out["clip_hi_half"] = float((g >= 250).mean())
        out["clip_lo_half"] = float((g <= 5).mean())

        # composition proxy: Laplacian-energy centroid on a small, smoothed thumbnail
        s = 512 / max(h, w)
        th = cv2.resize(g, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        th = cv2.GaussianBlur(th, (3, 3), 0)
        e = np.abs(cv2.Laplacian(th, cv2.CV_32F))
        e = cv2.GaussianBlur(e, (0, 0), 4) ** 2
        tot = float(e.sum())
        if tot > 0:
            ys, xs = np.mgrid[0:e.shape[0], 0:e.shape[1]]
            cx = float((e * xs).sum() / tot + 0.5) / e.shape[1]
            cy = float((e * ys).sum() / tot + 0.5) / e.shape[0]
            out["subj_cx"], out["subj_cy"] = cx, cy
            out["subj_thirds_dist"], out["subj_center_dist"] = _thirds_dist(cx, cy, w, h)

        # faces: YuNet on a downscaled copy of the half image
        ypath, det = _DET
        ds = min(1.0, FACE_DET_LONG / max(h, w))
        dw, dh = max(1, int(round(w * ds))), max(1, int(round(h * ds)))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        small = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA) if ds < 1 else bgr
        if det is None:
            det = cv2.FaceDetectorYN.create(ypath, "", (dw, dh), FACE_SCORE, 0.3, 5000)
            _DET = (ypath, det)
        det.setInputSize((dw, dh))
        _, faces = det.detect(small)
        del small, bgr, rgb
        n = 0 if faces is None else len(faces)
        out["face_count"] = float(n)
        if n:
            f = max(faces, key=lambda r: r[2] * r[3])
            fx, fy, fw, fh = (float(v) / ds for v in f[:4])     # half-image px
            out["face_max_px"] = fw * 2.0                         # full frame = half x 2
            out["face_area_frac"] = (fw * fh) / float(w * h)
            out["face_score_max"] = float(max(r[-1] for r in faces))
            out["face_cx"] = (fx + fw / 2) / w
            out["face_cy"] = (fy + fh / 2) / h
            x0, y0 = max(0, int(fx)), max(0, int(fy))
            x1, y1 = min(w, int(fx + fw)), min(h, int(fy + fh))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                crop = g[y0:y1, x0:x1]
                out["lapvar_face"] = math.log1p(float(cv2.Laplacian(crop, cv2.CV_32F).var()))
            r = max(12, int(fw * 0.12))
            eyes = []
            for ex, ey in ((f[4], f[5]), (f[6], f[7])):
                cx, cy = int(float(ex) / ds), int(float(ey) / ds)
                patch = g[max(0, cy - r): cy + r, max(0, cx - r): cx + r]
                if patch.shape[0] >= 8 and patch.shape[1] >= 8:
                    eyes.append(math.log1p(float(cv2.Laplacian(patch, cv2.CV_32F).var())))
            if eyes:
                out["lapvar_eye_max"], out["lapvar_eye_min"] = max(eyes), min(eyes)
        else:
            out["face_max_px"] = 0.0
            out["face_area_frac"] = 0.0
        out["eyes_v"] = 1.0
        out["t_half_f"] = time.time() - t0
        return pid, out, None
    except Exception as e:
        return pid, {"half_ok": 0.0, "t_half_f": time.time() - t0}, f"{type(e).__name__}: {e}"


# ===========================================================================
# iqa stage -- GPU, main process
# ===========================================================================

class IQA:
    NAMES = ("topiq_nr", "musiq", "clipiqa")

    def __init__(self):
        import torch
        import pyiqa
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if self.dev == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.80, 0)
            torch.cuda.empty_cache()
        self.models = {n: pyiqa.create_metric(n, device=self.dev) for n in self.NAMES}

    def load(self, cpath, orient):
        import cv2
        img = cv2.imread(cpath, cv2.IMREAD_COLOR)
        if img is None:
            return None
        k = ORIENT_ROT.get(int(orient or 0))
        if k in (1, -1):
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if k == 1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif k == 2:
            img = cv2.rotate(img, cv2.ROTATE_180)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        s = min(1.0, IQA_CAP / max(h, w))
        if s < 1.0:
            rgb = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return rgb

    def __call__(self, rgb):
        torch = self.torch
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.dev) / 255.0
        with torch.no_grad():
            r = {n: float(m(t).item()) for n, m in self.models.items()}
        del t
        return r


# ===========================================================================
# driver
# ===========================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description="component features for the AL ranker")
    ap.add_argument("--cache", required=True, help="dir holding rawscreener's index.sqlite")
    ap.add_argument("--shoot", default=None)
    ap.add_argument("--limit", type=int, default=None, help="max rows per stage")
    ap.add_argument("--workers", type=int, default=6, help="half-decode processes")
    ap.add_argument("--stage", choices=["all", "iqa", "half"], default="all")
    a = ap.parse_args(argv)

    db = os.path.join(a.cache, "index.sqlite")
    if not os.path.exists(db):
        print(f"no index at {db}; run rawscreener.py first")
        return 2
    con = sqlite3.connect(db, timeout=120)
    con.execute("PRAGMA journal_mode=WAL")
    ensure_table(con)

    where, params = "p.prev_cache IS NOT NULL", []
    if a.shoot:
        where += " AND p.shoot=?"
        params.append(a.shoot)
    lim = f" LIMIT {int(a.limit)}" if a.limit else ""
    iqa_work = half_work = []
    if a.stage in ("all", "iqa"):
        iqa_work = list(con.execute(
            f"""SELECT p.id, p.prev_cache, p.orient FROM photos p
                 LEFT JOIN features f ON f.id=p.id
                WHERE {where} AND f.topiq_nr IS NULL ORDER BY p.id{lim}""", params))
    if a.stage in ("all", "half"):
        half_work = list(con.execute(
            f"""SELECT p.id, p.src_path FROM photos p
                 LEFT JOIN features f ON f.id=p.id
                WHERE {where} AND (f.half_ok IS NULL OR (f.half_ok = 1 AND f.eyes_v IS NULL))
                ORDER BY p.id{lim}""", params))
    print(f"features: iqa {len(iqa_work)} to do, half {len(half_work)} to do "
          f"({a.workers} decode workers)")
    if not iqa_work and not half_work:
        return 0

    t_start = time.time()
    stats = {"half": [0, 0, None, 0.0], "iqa": [0, 0, None, 0.0]}   # ok, err, t_end, sum t
    pending = 0
    since_commit = 0

    def take_half(fut):
        nonlocal pending, since_commit
        pid, vals, err = fut.result()
        upsert(con, pid, vals)
        pending -= 1
        since_commit += 1
        st = stats["half"]
        if err:
            st[1] += 1
            print(f"  half FAIL {pid}: {err}")
        else:
            st[0] += 1
            st[3] += vals.get("t_half_f", 0.0)
            if st[0] % 200 == 0:
                print(f"  half {st[0]}/{len(half_work)}  {time.time()-t_start:.0f}s")
        if not pending:
            st[2] = time.time()

    ex = None
    futs = []
    if half_work:
        ex = ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(find_yunet(),))
        futs = [ex.submit(_half_worker, w) for w in half_work]
        pending = len(futs)

    def drain(block=False):
        nonlocal futs, since_commit
        keep = []
        for f in futs:
            if block or f.done():
                take_half(f)
            else:
                keep.append(f)
        futs = keep
        if since_commit >= COMMIT_EVERY:
            con.commit()
            since_commit = 0

    try:
        if iqa_work:
            t_load = time.time()
            iqa = IQA()
            print(f"iqa: models loaded on {iqa.dev} in {time.time()-t_load:.1f}s")
            t_iqa0 = time.time()
            st = stats["iqa"]
            for k, (pid, cpath, orient) in enumerate(iqa_work):
                ti = time.time()
                try:
                    rgb = iqa.load(cpath, orient)
                    if rgb is None:
                        raise ValueError("unreadable preview")
                    vals = iqa(rgb)
                    vals["t_iqa_f"] = time.time() - ti
                    upsert(con, pid, vals)
                    st[0] += 1
                    st[3] += vals["t_iqa_f"]
                    since_commit += 1
                except Exception as e:
                    st[1] += 1
                    print(f"  iqa FAIL {pid}: {type(e).__name__}: {e}")
                if k % 25 == 0:
                    drain()
                if st[0] and st[0] % 500 == 0:
                    print(f"  iqa {st[0]}/{len(iqa_work)}  {time.time()-t_iqa0:.0f}s")
            st[2] = time.time()
            stats["iqa_t0"] = t_iqa0
            con.commit()
            del iqa
        # remaining half results, in completion order
        from concurrent.futures import as_completed
        for f in as_completed(futs):
            take_half(f)
            if since_commit >= COMMIT_EVERY:
                con.commit()
                since_commit = 0
        futs = []
        con.commit()
    finally:
        if ex is not None:
            ex.shutdown(wait=True, cancel_futures=True)
        con.commit()

    wall = time.time() - t_start
    print("-" * 70)
    for name in ("iqa", "half"):
        ok, err, t_end, tsum = stats[name]
        if not ok and not err:
            continue
        t0 = stats.get("iqa_t0", t_start) if name == "iqa" else t_start
        el = (t_end or time.time()) - t0
        print(f"{name:5s}: {ok} ok, {err} failed, stage wall {el:.0f}s -> {ok/max(el,1e-9):.2f} img/s"
              f"  (mean {1000*tsum/max(ok,1):.0f} ms/img per {'GPU proc' if name=='iqa' else 'worker'})")
    if iqa_work and half_work:
        print("       (stages overlap: half decodes in the pool while the GPU scores previews)")
    print(f"total wall {wall:.0f}s")
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
