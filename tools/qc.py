#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Focus / exposure QC for portrait shoots: flag frames whose subject is out of focus or badly
exposed, for the viewer (table `qc`) and as a plain list. Nothing is deleted or suggested for
deletion here; the flags only point at frames worth a look.

Calibrated by eye on 2026-10-18 (1,317 frames, one couple/wedding portrait shoot -- provisional):

  focus      the largest face is <= FOCUS_HARD x as sharp (Laplacian variance of the face crop on
             the half decode, features.lapvar_face) as the SAME face in a same-shot sibling.
             Same face = same place (+-0.08 of the frame), same size (0.8-1.25x), confident
             detection (>= 0.85) and a look-alike grey thumbnail (corr >= 0.6) -- without the
             last two, couple shots compared the bride with the groom and sunsets with "faces".
             At <= 0.30 nearly every flagged face was visibly softer at 1:1.
  focus?     0.30-0.45x (about half visibly softer), or -- when no sibling has the same face --
             a face far softer than faces of its size across the shoot (robust z <= -2; this
             also catches intentional foreground blur, hence only a look).
  exposure   the frame AND the face are both >= 0.7 stop off their same-shot siblings in the
             same direction. Measured on the camera preview (the half decode is auto-brightened
             by rawpy and cannot see exposure, HANDOVER 8.10); brightness is linearised with
             gamma 2.2 so the numbers are approximate stops. Either measure alone was mostly
             fooled by reframing (more sky, a dark sofa) or the face turning out of the light.
  exposure?  either measure >= 1 stop off, or >= 10% of the inner face (central 60% of the box,
             so the window behind the head does not count) clipped to white.

    python tools/qc.py --cache D:\\rawscreen_al run --shoot 2026-10-18 [--list out.txt]
"""
from __future__ import annotations

import argparse
import math
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cull  # noqa: E402
import rawscreener as rs  # noqa: E402

FOCUS_HARD, FOCUS_SOFT, FOCUS_Z = 0.30, 0.45, -2.0
EXPO_BOTH, EXPO_ONE, FACE_CLIP = 0.7, 1.0, 0.10
FACE_SCORE, FACE_POS, FACE_SIZE, FACE_CORR, FACE_MIN_PX = 0.85, 0.08, 1.25, 0.6, 250

SCHEMA = """
CREATE TABLE IF NOT EXISTS qc (
  id INTEGER PRIMARY KEY,        -- photos.id; only flagged frames have a row
  kind TEXT,                     -- worst flag: focus | exposure | focus? | exposure?
  reasons TEXT,                  -- human-readable, '; '-separated
  ts REAL
);
"""
lin = lambda m: (m / 255.0) ** 2.2


def face_stats(con, i, fcx, fcy, fpx, half_w):
    """Grey face crop on the camera preview: mean, inner-face clip fraction, normalised thumbnail."""
    import cv2
    im = rs.load_preview(con, i)
    H, W = im.shape[:2]
    fw = (fpx / 2.0) / half_w * W
    x0, x1 = int(fcx * W - fw / 2), int(fcx * W + fw / 2)
    y0, y1 = int(fcy * H - fw * 0.6), int(fcy * H + fw * 0.6)
    crop = cv2.cvtColor(im[max(0, y0):max(0, y1), max(0, x0):max(0, x1)], cv2.COLOR_BGR2GRAY)
    if crop.size <= 64:
        return None
    h, w = crop.shape
    inner = crop[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    t = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return {"mean": float(crop.mean()), "clip": float((inner >= 250).mean()) if inner.size else 0.0,
            "thumb": (t - t.mean()) / (t.std() + 1e-6)}


def run(con, shoot):
    con.executescript(SCHEMA)
    rows = cull.load(con, shoot)
    if not rows:
        sys.exit(f"qc: no frames for shoot {shoot}")
    scenes = cull.build_scenes(rows)
    X = {r[0]: r[1:] for r in con.execute(
        """SELECT p.id, p.base, p.mean_prev, f.lapvar_face, f.face_max_px, f.face_cx, f.face_cy, f.half_w,
                  f.face_score_max FROM photos p LEFT JOIN features f ON f.id=p.id WHERE p.shoot=?""", (shoot,))}
    t0 = time.time()
    F = {}
    for r in rows:
        base, mp, lf, fpx, fcx, fcy, hw, fsc = X[r["id"]]
        if fpx and fcx is not None and hw:
            F[r["id"]] = face_stats(con, r["id"], fcx, fcy, fpx, hw)
    by = defaultdict(list)
    for r in rows:
        by[scenes[r["id"]]].append(r)

    def siblings(r):
        return [o for o in by[scenes[r["id"]]] if o is not r and o["emb"] is not None and r["emb"] is not None
                and float(r["emb"] @ o["emb"]) >= cull.SAME_SHOT]

    def same_face(i, j):
        a, b = X[i], X[j]
        if a[2] is None or b[2] is None or not a[3] or not b[3] or (a[7] or 0) < FACE_SCORE or (b[7] or 0) < FACE_SCORE:
            return False
        if not (1 / FACE_SIZE <= b[3] / a[3] <= FACE_SIZE and abs(a[4] - b[4]) <= FACE_POS and abs(a[5] - b[5]) <= FACE_POS):
            return False
        return bool(F.get(i) and F.get(j)) and float(F[i]["thumb"] @ F[j]["thumb"]) / F[i]["thumb"].size >= FACE_CORR

    # absolute face softness for its size, over the shoot's confident faces
    conf = [i for i in X if X[i][2] is not None and (X[i][3] or 0) >= FACE_MIN_PX and (X[i][7] or 0) >= FACE_SCORE]
    zabs = {}
    if len(conf) >= 30:
        x = np.log([X[i][3] for i in conf]); y = np.array([X[i][2] for i in conf])
        res = y - np.polyval(np.polyfit(x, y, 1), x)
        sd = 1.4826 * float(np.median(np.abs(res - np.median(res)))) or 1.0
        zabs = dict(zip(conf, (res - np.median(res)) / sd))

    flags = {}
    for r in rows:
        i, sib = r["id"], siblings(r)
        base, mp = X[i][0], X[i][1]
        out = []
        same = [o["id"] for o in sib if same_face(i, o["id"])]
        if same:
            j = max(same, key=lambda k: X[k][2])
            ratio = math.exp(X[i][2] - X[j][2])
            if ratio <= FOCUS_HARD:
                out.append(("focus", f"face {ratio:.2f}x as sharp as in {X[j][0]}"))
            elif ratio <= FOCUS_SOFT:
                out.append(("focus?", f"face {ratio:.2f}x as sharp as in {X[j][0]}"))
        elif zabs.get(i) is not None and zabs[i] <= FOCUS_Z:
            out.append(("focus?", f"face soft for its size across the shoot (z {zabs[i]:.1f})"))
        er = fe = None
        sm = [X[o["id"]][1] for o in sib if X[o["id"]][1]]
        if mp and sm:
            er = math.log2(lin(mp) / float(np.median([lin(v) for v in sm])))
        fm = [F[k]["mean"] for k in same if F.get(k)]
        if F.get(i) and fm:
            fe = math.log2(lin(F[i]["mean"]) / lin(float(np.median(fm))))
        if er is not None and fe is not None and abs(er) >= EXPO_BOTH and abs(fe) >= EXPO_BOTH and er * fe > 0:
            out.append(("exposure", f"{'over' if er > 0 else 'under'}exposed: frame {er:+.1f}, face {fe:+.1f} stops vs same-shot frames"))
        elif (er is not None and abs(er) >= EXPO_ONE) or (fe is not None and abs(fe) >= EXPO_ONE):
            v = er if er is not None and abs(er) >= EXPO_ONE else fe
            out.append(("exposure?", f"{'brighter' if v > 0 else 'darker'} than same-shot frames "
                                     f"(frame {er or 0:+.1f}, face {fe or 0:+.1f} stops)"))
        if F.get(i) and F[i]["clip"] >= FACE_CLIP:
            out.append(("exposure?", f"{F[i]['clip']:.0%} of the face clipped white"))
        if out:
            kinds = [k for k, _ in out]
            worst = next(k for k in ("focus", "exposure", "focus?", "exposure?") if k in kinds)
            flags[i] = (worst, "; ".join(f"{k} {t}" for k, t in out))
    ids = [r["id"] for r in rows]
    con.execute(f"DELETE FROM qc WHERE id IN ({','.join('?' * len(ids))})", ids)
    now = time.time()
    con.executemany("INSERT INTO qc(id, kind, reasons, ts) VALUES(?,?,?,?)", [(i, k, t, now) for i, (k, t) in flags.items()])
    con.commit()
    c = Counter(k for k, _ in flags.values())
    print(f"qc: {shoot}: {len(flags)} of {len(rows)} frames flagged ({len(flags)/len(rows):.0%}) in {time.time()-t0:.0f}s: "
          + ", ".join(f"{k} {c[k]}" for k in ("focus", "exposure", "focus?", "exposure?") if c[k]))
    return flags


def write_list(con, shoot, path):
    rows = con.execute("""SELECT p.base, COALESCE(p.target_path, p.src_path), q.kind, q.reasons FROM qc q
                          JOIN photos p ON p.id=q.id WHERE p.shoot=?
                          ORDER BY CASE q.kind WHEN 'focus' THEN 0 WHEN 'exposure' THEN 1 WHEN 'focus?' THEN 2 ELSE 3 END,
                                   p.capture_time""", (shoot,)).fetchall()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# focus / exposure QC, shoot {shoot}: {len(rows)} frames\n"
                 "# focus / exposure = clear problem; focus? / exposure? = worth a look\n")
        for base, p, kind, why in rows:
            fh.write(f"{kind:<10}\t{base}\t{p}\t{why}\n")
    print(f"qc: wrote {len(rows)} lines to {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="focus / exposure QC flags for the viewer")
    ap.add_argument("--cache", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--shoot", required=True)
    p.add_argument("--list", default=None, help="also write a tab-separated list here")
    a = ap.parse_args(argv)
    con = sqlite3.connect(os.path.join(a.cache, "index.sqlite"), timeout=60)
    run(con, a.shoot)
    if a.list:
        write_list(con, a.shoot, a.list)


if __name__ == "__main__":
    main()
