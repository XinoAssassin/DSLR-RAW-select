#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rapid first-pass culling: reject obvious flaws inside each burst, then flag near-duplicate
groups for the photographer to choose from by hand. No taste model, no auto-pick.

Rules are RELATIVE to the burst (a soft low-light burst is not rejected wholesale) and
deliberately conservative -- this is a first screen, not a final selection:

  focus    the frame's sharpest 4x4 tile (half decode, Laplacian) is <= FOCUS_RATIO x the
           burst's sharpest frame. Tuned on the user's portrait data (`tune --portrait`,
           2026-10-14): the eye-patch measure rejected an exported frame at every setting and
           agreed with the user's choices only 44-64%; tile at 0.15 rejected ~1% of portrait
           frames and none of 22 exported ones. (0.35 = ~1 px of blur proved too eager.)
  eyes     a reliably measured face (>= 250 px, landmark fit) with blink >= BLINK_T while another
           frame of the same burst has the same face with open eyes (blink <= 0.3).
  exposure mean brightness more than EXPO_STOPS stops from the burst median.
  (focus is compared only between frames of the same composition, DINOv2 cos >= SAME_SHOT)
  groups   among the survivors, frames chained by DINOv2 cosine >= SIM_T form a "choose one"
           group (users answered "too similar" 52% of the time at 0.97-0.98, 79% at >= 0.98).

Reads tools/rawscreener.py's index (photos: burst, emb) and tools/features.py's `features`.
Writes table `cull` (id, verdict, reasons, grp) and photos.verdict.

    python tools/cull.py --cache D:\\rawscreen_al run [--shoot 2025-05-17]
    python tools/cull.py --cache D:\\rawscreen_al report --weak D:\\rawscreen_al\\weak_labels.json
    python tools/cull.py --cache D:\\rawscreen_al sheet --shoot 2025-07-12 --limit 12
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from collections import Counter, defaultdict

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FOCUS_RATIO = 0.15
BLINK_T = 0.6
OPEN_T = 0.3
EYE_FACE_MIN = 250.0
EXPO_STOPS = 1.0
SIM_T = 0.97
SAME_SHOT = 0.90   # focus is only compared between frames of the same composition
FOCUS_MEASURE = "tile"

SCHEMA = """
CREATE TABLE IF NOT EXISTS cull (
  id      INTEGER PRIMARY KEY,   -- photos.id
  verdict TEXT,                  -- 'reject' | 'choose' | 'keep'
  reasons TEXT,                  -- comma list for rejects: focus, eyes, exposure
  grp     TEXT,                  -- near-duplicate group id for 'choose'
  focus   REAL,                  -- focus ratio vs the burst's sharpest (1.0 = sharpest)
  ts      REAL,
  stars   INTEGER,               -- model rating, see model_stars()
  suggest REAL                   -- within-group quality z (topiq_nr + musiq) used for the 4-star pick
);
"""


def ensure_schema(con):
    con.executescript(SCHEMA)
    have = {r[1] for r in con.execute("PRAGMA table_info(cull)")}
    for col, typ in (("stars", "INTEGER"), ("suggest", "REAL")):
        if col not in have:
            con.execute(f"ALTER TABLE cull ADD COLUMN {col} {typ}")
    con.commit()


def model_stars(res, rows):
    """Coarse model rating, a HINT for the viewer -- never written to files or Lightroom.
      1 = rejected (obvious flaw)       2 = in a choose-group, not the suggestion
      3 = unique keep                   4 = the suggested frame of its choose-group
    The suggestion is the best mean within-group z of topiq_nr and musiq: the two single
    scores that agreed most with the user on the random test set (68% / 63% of 41 pairs).
    Within near-duplicates that is only a weak preference -- hence no 5 stars."""
    R = {r["id"]: r for r in rows}
    groups = defaultdict(list)
    for i, (v, _, g, _) in res.items():
        if v == "choose":
            groups[g].append(i)
    suggest = {}
    for g, ids in groups.items():
        z = np.zeros(len(ids))
        for k in ("topiq", "musiq"):
            v = np.array([R[i][k] if R[i][k] is not None else np.nan for i in ids], float)
            if np.isfinite(v).sum() >= 2 and np.nanstd(v) > 1e-9:
                z += np.nan_to_num((v - np.nanmean(v)) / np.nanstd(v))
        for i, zz in zip(ids, z):
            suggest[i] = float(zz)
    stars = {}
    for i, (v, _, g, _) in res.items():
        if v == "reject":
            stars[i] = 1
        elif v == "keep":
            stars[i] = 3
        else:
            ids = groups[g]
            stars[i] = 4 if i == max(ids, key=lambda j: suggest.get(j, 0.0)) else 2
    return stars, suggest


def load(con, shoot=None):
    q = """SELECT p.id, p.shoot, p.base, p.burst, p.emb,
                  f.lapvar_half_tile_max, f.lapvar_eye_max, f.lm_fit, f.blink, f.head_yaw, f.lapvar_half_log,
                  f.face_max_px, f.face_cx, f.face_cy, f.mean_half, f.clip_hi_half, f.topiq_nr, f.musiq
             FROM photos p LEFT JOIN features f ON f.id = p.id
            WHERE p.burst IS NOT NULL AND p.prev_cache IS NOT NULL"""
    args = []
    if shoot:
        q += " AND p.shoot = ?"
        args.append(shoot)
    cols = ["id", "shoot", "base", "burst", "emb", "tile", "eye", "lm_fit", "blink", "yaw", "whole",
            "face_px", "fcx", "fcy", "mean", "clip_hi", "topiq", "musiq"]
    rows = []
    for r in con.execute(q, args):
        d = dict(zip(cols, r))
        e = np.frombuffer(d["emb"], np.float32) if d["emb"] else None
        d["emb"] = e / np.linalg.norm(e) if e is not None and np.linalg.norm(e) > 0 else None
        rows.append(d)
    return rows


def eye_ok(r):
    return (r["eye"] is not None and r["lm_fit"] == 1 and r["blink"] is not None and r["blink"] < 0.5
            and r["yaw"] is not None and r["yaw"] < 45 and (r["face_px"] or 0) >= EYE_FACE_MIN)


def same_face(a, b):
    if None in (a["face_px"], b["face_px"], a["fcx"], b["fcx"]) or not a["face_px"] or not b["face_px"]:
        return False
    return abs(math.log(a["face_px"] / b["face_px"])) < 0.25 and math.hypot(a["fcx"] - b["fcx"], a["fcy"] - b["fcy"]) < 0.12


def cull_burst(frames, focus_ratio=FOCUS_RATIO, blink_t=BLINK_T, sim_t=SIM_T, measure=None):
    """-> {id: (verdict, reasons, group, focus_ratio)} for one burst.
    measure: 'tile' (sharpest 4x4 tile), 'whole' (whole half image), 'eye' (eye patches where
    >= 2 frames have a valid eye measure, else tile)."""
    measure = measure or FOCUS_MEASURE
    out = {}
    n = len(frames)
    eyes = [r for r in frames if eye_ok(r)]
    use_eye = measure == "eye" and len(eyes) >= 2
    key = "whole" if measure == "whole" else "tile"
    def ref_best(r, vals):
        """Sharpest value among frames of the SAME composition as r (DINOv2 cos >= SAME_SHOT).
        Burst grouping is by capture time, so one burst can mix a wide shot full of sharp
        foreground heads with close-ups of a sharp speaker (2025-07 stage, _NJS4399 vs
        _NJS4400-4402); comparing across compositions rejected sharp frames."""
        best = None
        for o in frames:
            v = vals(o)
            if v is None:
                continue
            if o is not r and (r["emb"] is None or o["emb"] is None or float(r["emb"] @ o["emb"]) < SAME_SHOT):
                continue
            best = v if best is None else max(best, v)
        return best
    med_mean = np.median([r["mean"] for r in frames if r["mean"]]) if any(r["mean"] for r in frames) else None
    for r in frames:
        reasons, ratio = [], 1.0
        if n >= 2:
            # log1p(var) differences ~ log of the variance ratio
            if use_eye and eye_ok(r):
                be = ref_best(r, lambda o: o["eye"] if eye_ok(o) else None)
                ratio = math.exp(r["eye"] - be) if be is not None else 1.0
            elif r[key] is not None:
                bt = ref_best(r, lambda o: o[key])
                ratio = math.exp(r[key] - bt) if bt is not None else 1.0
            if ratio <= focus_ratio:
                reasons.append("focus")
            if ((r["face_px"] or 0) >= EYE_FACE_MIN and r["lm_fit"] == 1 and r["blink"] is not None
                    and r["blink"] >= blink_t
                    and any(o is not r and o["lm_fit"] == 1 and o["blink"] is not None
                            and o["blink"] <= OPEN_T and same_face(r, o) for o in frames)):
                reasons.append("eyes")
            if r["mean"] and med_mean and abs(math.log2(r["mean"] / med_mean)) > EXPO_STOPS:
                reasons.append("exposure")
        # (an absolute "> 25% blown" rule was dropped: bright skies tripped it on the burst's
        #  sharpest frame, _NJS2806; exposure is judged only relative to the burst)
        out[r["id"]] = ["reject" if reasons else "keep", ",".join(dict.fromkeys(reasons)), None, ratio]
    # near-duplicate groups among survivors
    keep = [r for r in frames if out[r["id"]][0] == "keep" and r["emb"] is not None]
    seen = set()
    for r in keep:
        if r["id"] in seen:
            continue
        comp, stack = [r], [r]
        seen.add(r["id"])
        while stack:
            x = stack.pop()
            for y in keep:
                if y["id"] not in seen and float(x["emb"] @ y["emb"]) >= sim_t:
                    seen.add(y["id"])
                    comp.append(y)
                    stack.append(y)
        if len(comp) >= 2:
            gid = f"{r['burst']}#g{min(c['base'] for c in comp)}"
            for c in comp:
                out[c["id"]][0], out[c["id"]][2] = "choose", gid
    return out


def cmd_run(con, args):
    ensure_schema(con)
    rows = load(con, args.shoot)
    by = defaultdict(list)
    for r in rows:
        by[r["burst"]].append(r)
    import time
    now, res = time.time(), {}
    for frames in by.values():
        res.update(cull_burst(frames, args.focus_ratio, args.blink, args.sim, args.measure))
    stars, suggest = model_stars(res, rows)
    con.executemany("INSERT OR REPLACE INTO cull(id,verdict,reasons,grp,focus,ts,stars,suggest) VALUES(?,?,?,?,?,?,?,?)",
                    [(i, v, rs, g, f, now, stars[i], suggest.get(i)) for i, (v, rs, g, f) in res.items()])
    con.executemany("UPDATE photos SET verdict=? WHERE id=?", [(v, i) for i, (v, _, _, _) in res.items()])
    con.commit()
    c = Counter(v for v, *_ in res.values())
    why = Counter(x for v, rs, *_ in res.values() if v == "reject" for x in rs.split(","))
    groups = {g for v, _, g, _ in res.values() if g}
    print(f"cull: {len(res)} frames in {len(by)} bursts -> reject {c['reject']} ({c['reject']/len(res):.0%}), "
          f"choose-from-group {c['choose']} in {len(groups)} groups, keep {c['keep']}")
    print(f"cull: reject reasons {dict(why)}")
    print(f"cull: model stars {dict(sorted(Counter(stars.values()).items()))}  (1 reject, 2 group member, 3 keep, 4 group suggestion)")


def cmd_report(con, args):
    """Validate against what the user actually did."""
    V = {i: (v, rs) for i, v, rs in con.execute("SELECT id, verdict, reasons FROM cull")}
    if not V:
        sys.exit("no cull results; run `cull.py run` first")
    # 1) exported / individually edited frames that would be rejected
    if args.weak and os.path.exists(args.weak):
        key = {(s, b): i for i, s, b in con.execute("SELECT id, shoot, base FROM photos")}
        L = [x for x in json.load(open(args.weak, encoding="utf-8"))["labels"]
             if x.get("label") == 1 and x.get("weight", 0) >= 0.8 and (x["shoot"], x["base"]) in key]
        ids = [key[(x["shoot"], x["base"])] for x in L]
        rej = [(x["shoot"], x["base"], V[i][1]) for x, i in zip(L, ids) if i in V and V[i][0] == "reject"]
        print(f"report: user's exported/edited frames (w>=0.8) in the index: {sum(i in V for i in ids)}; "
              f"would be REJECTED: {len(rej)}")
        for s, b, why in rej:
            print(f"    {s} {b}: {why}")
    # 2) decided pairs: when exactly one frame is rejected, did the user pick the other?
    agree = disagree = 0
    for a, b, ch in con.execute("SELECT a, b, choice FROM decisions WHERE choice IN ('a','b')"):
        if a not in V or b not in V:
            continue
        ra, rb = V[a][0] == "reject", V[b][0] == "reject"
        if ra == rb:
            continue
        winner_rejected = (ch == "a" and ra) or (ch == "b" and rb)
        disagree += int(winner_rejected)
        agree += int(not winner_rejected)
    n = agree + disagree
    if n:
        print(f"report: decided pairs where exactly one frame is rejected: {n}; user chose the "
              f"non-rejected frame in {agree} ({agree/n:.0%})")
    # 3) 'too similar' answers vs groups
    same = tot = 0
    G = {i: g for i, g in con.execute("SELECT id, grp FROM cull WHERE grp IS NOT NULL")}
    for a, b in con.execute("SELECT a, b FROM decisions WHERE choice='tie'"):
        if a in V and b in V:
            tot += 1
            same += int(G.get(a) is not None and G.get(a) == G.get(b))
    if tot:
        print(f"report: user's 'too similar' pairs that land in the same choose-group: {same}/{tot}")
    c = Counter(v for v, _ in V.values())
    print(f"report: totals {dict(c)}")


def cmd_sheet(con, args):
    """Contact sheets: one row per burst, frames in capture order, coloured by verdict."""
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rawscreener as rs
    q = """SELECT p.id, p.base, p.burst, c.verdict, c.reasons, c.grp, c.focus FROM photos p JOIN cull c ON c.id=p.id
            WHERE p.shoot=? ORDER BY p.capture_time, p.base"""
    by = defaultdict(list)
    for r in con.execute(q, (args.shoot,)):
        by[r[2]].append(r)
    bursts = [b for b in by.values() if len(b) >= 3 and any(x[3] != "keep" for x in b)][:args.limit]
    out_dir = os.path.join(args.cache, "cull_sheets")
    os.makedirs(out_dir, exist_ok=True)
    W = 240
    rows = []
    for b in bursts:
        tiles = []
        gcol = {}
        for pid, base, _, v, why, g, f in b[:8]:
            im = rs.load_preview(con, pid)
            im = cv2.resize(im, (W, int(W * im.shape[0] / im.shape[1])))
            im = cv2.copyMakeBorder(im[:W, :], 0, max(0, W - im.shape[0]), 0, 0, cv2.BORDER_CONSTANT)
            if v == "reject":
                col, label = (0, 0, 255), f"X {why}"
            elif v == "choose":
                gcol.setdefault(g, [(255, 160, 0), (255, 0, 255), (0, 200, 255), (200, 200, 0)][len(gcol) % 4])
                col, label = gcol[g], "choose"
            else:
                col, label = (0, 200, 0), "keep"
            cv2.rectangle(im, (0, 0), (W - 1, W - 1), col, 5)
            cv2.putText(im, f"{base} {label}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
            cv2.putText(im, f"focus {f:.2f}", (6, W - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(im)
        while len(tiles) < 8:
            tiles.append(np.zeros((W, W, 3), np.uint8))
        rows.append(np.hstack(tiles))
    if not rows:
        print("sheet: no bursts with rejects or groups in that shoot")
        return
    p = os.path.join(out_dir, f"{args.shoot}.jpg")
    cv2.imwrite(p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"sheet: {len(rows)} bursts -> {p}")


def _verdicts(rows, ratio, blink, sim, measure):
    by = defaultdict(list)
    for r in rows:
        by[r["burst"]].append(r)
    res = {}
    for frames in by.values():
        res.update(cull_burst(frames, ratio, blink, sim, measure))
    return res


def cmd_tune(con, args):
    """Grid-search the cull parameters on what the user actually did, then report the chosen
    setting on the fixed random test set (decisions with reason='test'), which tuning never sees.

    Objective for the reject rules: among decided pairs where exactly one frame is rejected, the
    user should have chosen the other one (precision); exported/edited frames must not be
    rejected. For the near-duplicate threshold: group the user's 'too similar' pairs (recall)
    without grouping pairs the user could tell apart."""
    rows = load(con)
    R = {r["id"]: r for r in rows}
    portrait = lambda i: i in R and (R[i]["face_px"] or 0) >= EYE_FACE_MIN

    def pairs(where):
        out = []
        for a, b, ch in con.execute(f"SELECT a, b, choice FROM decisions WHERE {where}"):
            if a in R and b in R and (not args.portrait or (portrait(a) and portrait(b))):
                out.append((a, b, ch))
        return out
    train = pairs("choice IN ('a','b') AND COALESCE(reason,'') != 'test'")
    test = pairs("choice IN ('a','b') AND reason = 'test'")
    ties = pairs("choice = 'tie'")
    exports = []
    if args.weak and os.path.exists(args.weak):
        key = {(r["shoot"], r["base"]): r["id"] for r in rows}
        exports = [key[(x["shoot"], x["base"])] for x in json.load(open(args.weak, encoding="utf-8"))["labels"]
                   if x.get("label") == 1 and x.get("weight", 0) >= 0.8 and (x["shoot"], x["base"]) in key
                   and (not args.portrait or portrait(key[(x["shoot"], x["base"])]))]
    print(f"tune: {'PORTRAIT frames (face >= 250 px) only; ' if args.portrait else ''}"
          f"train pairs {len(train)}, test pairs {len(test)}, too-similar pairs {len(ties)}, exports {len(exports)}")

    def score(V, ps):
        ok = n = 0
        for a, b, ch in ps:
            ra, rb = V[a][0] == "reject", V[b][0] == "reject"
            if ra != rb:
                n += 1
                ok += int(not ((ch == "a" and ra) or (ch == "b" and rb)))
        return ok, n

    res = []
    for measure in ("tile", "whole", "eye"):
        for ratio in (0.10, 0.15, 0.20, 0.25, 0.35):
            for blink in (0.5, 0.6, 0.7, 1.01):
                V = _verdicts(rows, ratio, blink, SIM_T, measure)
                ok, n = score(V, train)
                ex = sum(V[i][0] == "reject" for i in exports)
                rate = np.mean([v[0] == "reject" for v in V.values()])
                res.append((measure, ratio, blink, ok, n, ex, rate))
    print(f"  {'measure':<7}{'ratio':>6}{'blink':>6}{'train agree':>14}{'exports rejected':>18}{'reject rate':>13}")
    for m, r, b, ok, n, ex, rate in sorted(res, key=lambda x: (-(x[3] / x[4] if x[4] else 0), x[5])):
        if n >= args.min_pairs:
            print(f"  {m:<7}{r:>6.2f}{b:>6.2f}{ok:>6}/{n:<3} {ok/n:>4.0%}{ex:>12}{rate:>13.1%}")
    ok_res = [x for x in res if x[4] >= args.min_pairs and x[5] == 0]
    if not ok_res:
        print("tune: no setting rejects zero exported frames with enough decided pairs")
        return
    best = max(ok_res, key=lambda x: (x[3] / x[4], x[4]))
    m, r, b = best[:3]
    print(f"tune: best with 0 exported frames rejected: measure={m} ratio={r} blink={b} "
          f"train {best[3]}/{best[4]} = {best[3]/best[4]:.0%}")
    V = _verdicts(rows, r, b, SIM_T, m)
    ok, n = score(V, test)
    print(f"tune: on the held-out random TEST set: {ok}/{n}" + (f" = {ok/n:.0%}" if n else " (no test pair has exactly one reject)"))
    # near-duplicate threshold
    dec = pairs("choice IN ('a','b')")
    for sim in (0.94, 0.95, 0.96, 0.97, 0.98):
        Vs = _verdicts(rows, r, b, sim, m)
        g = lambda i: Vs[i][2]
        tr = sum(1 for a, c, _ in ties if g(a) and g(a) == g(c))
        fd = sum(1 for a, c, _ in dec if g(a) and g(a) == g(c))
        share = np.mean([v[0] == "choose" for v in Vs.values()])
        print(f"  sim {sim:.2f}: too-similar pairs grouped {tr}/{len(ties)}, decided pairs grouped "
              f"{fd}/{len(dec)}, frames in choose-groups {share:.0%}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="first-pass culling: reject obvious flaws, group near-duplicates")
    ap.add_argument("--cache", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--shoot", default=None)
    p.add_argument("--focus-ratio", type=float, default=FOCUS_RATIO)
    p.add_argument("--blink", type=float, default=BLINK_T)
    p.add_argument("--sim", type=float, default=SIM_T)
    p.add_argument("--measure", choices=["tile", "whole", "eye"], default=FOCUS_MEASURE)
    p = sub.add_parser("report")
    p.add_argument("--weak", default=None)
    p = sub.add_parser("tune", help="fit the thresholds to the user's decisions/exports")
    p.add_argument("--weak", default=None)
    p.add_argument("--portrait", action="store_true", help="only frames with a face >= 250 px")
    p.add_argument("--min-pairs", type=int, default=10)
    p = sub.add_parser("sheet")
    p.add_argument("--shoot", required=True)
    p.add_argument("--limit", type=int, default=12)
    a = ap.parse_args(argv)
    con = sqlite3.connect(os.path.join(a.cache, "index.sqlite"), timeout=60)
    {"run": cmd_run, "report": cmd_report, "sheet": cmd_sheet, "tune": cmd_tune}[a.cmd](con, a)


if __name__ == "__main__":
    main()
