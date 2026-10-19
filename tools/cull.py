#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rapid first-pass culling: reject obvious flaws inside each burst, then flag near-duplicate
groups for the photographer to choose from by hand. No taste model, no auto-pick.

Rules are RELATIVE to the burst (a soft low-light burst is not rejected wholesale) and
deliberately conservative -- this is a first screen, not a final selection:

  focus    the frame's sharpest 4x4 tile (half decode, Laplacian) is <= FOCUS_RATIO x the
           burst's sharpest frame. Tuned on the user's portrait data (`tune --portrait`,
           2026-10-14, re-run 2026-10-15 on scene grouping): the eye-patch measure agrees with
           the user's choices only 39-58% (on 12-14 pairs), tile at 0.15 rejects ~1% of portrait
           frames and none of 22 exported ones. (0.35 = ~1 px of blur proved too eager.)
  eyes     a reliably measured face (>= 250 px, landmark fit) with blink >= BLINK_T while another
           frame of the same burst has the same face with open eyes (blink <= 0.3).
  exposure mean brightness more than EXPO_STOPS stops from the median of its same-shot siblings.
  (focus and exposure are compared only between frames of the same composition, DINOv2
   cos >= SAME_SHOT)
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
SCENE_GAP_S = 60.0   # frames chain into one scene within this capture-time gap ...
SCENE_SIM = 0.85     # ... when they look like the same subject (cos to one of the last few)
ABS_FOCUS = 0.15     # no comparable sibling: sharpest tile <= this x the shoot median -> check
ABS_BLINK = 0.8      # no open-eyed sibling: blink >= this -> check
ABS_EXPO_STOPS = 1.5 # no sibling: brightness more than this from the shoot median -> check
FOCUS_MEASURE = "tile"
# A frame tools/category.py has not classified yet. It gets the conservative documentary/landscape
# treatment (only out-of-focus marks), not the full portrait cull: defaulting to portrait gave a
# new shoot culled before `category.py run` near-duplicate groups and suggested deletes on its
# landscapes and documentary frames.
UNCAT = "uncategorised"
CATS = ("portrait", "documentary", "landscape", UNCAT)

SCHEMA = """
CREATE TABLE IF NOT EXISTS cull (
  id      INTEGER PRIMARY KEY,   -- photos.id
  verdict TEXT,                  -- 'reject' | 'choose' | 'keep'
  reasons TEXT,                  -- comma list for rejects: focus, eyes, exposure
  grp     TEXT,                  -- near-duplicate group id for 'choose'
  focus   REAL,                  -- focus ratio vs the burst's sharpest (1.0 = sharpest)
  ts      REAL,
  stars   INTEGER,               -- model rating, see model_stars()
  suggest REAL,                  -- within-group quality z (topiq_nr + musiq) used for the 4-star pick
  scene   TEXT,                  -- scene id: frames chained by time gap and visual similarity
  quality REAL,                  -- own quality: mean shoot-percentile of topiq_nr and musiq (0..1)
  deletable INTEGER DEFAULT 0,   -- model suggests deleting: confirmed flaw, or a worse near-duplicate
  category TEXT                  -- portrait | documentary | landscape (tools/category.py) | uncategorised
);
CREATE TABLE IF NOT EXISTS shoot_opts (
  shoot TEXT, k TEXT, v TEXT,    -- per-shoot switches, e.g. ignore_eyes=1 (set with `cull.py opt`)
  PRIMARY KEY (shoot, k)
);
"""


def ensure_schema(con):
    con.executescript(SCHEMA)
    have = {r[1] for r in con.execute("PRAGMA table_info(cull)")}
    for col, typ in (("stars", "INTEGER"), ("suggest", "REAL"), ("scene", "TEXT"),
                     ("quality", "REAL"), ("deletable", "INTEGER"), ("category", "TEXT")):
        if col not in have:
            con.execute(f"ALTER TABLE cull ADD COLUMN {col} {typ}")
    con.commit()


def shoot_opt(con, shoot, k):
    """A per-shoot switch from table shoot_opts (None when unset or the table does not exist)."""
    if not con.execute("SELECT name FROM sqlite_master WHERE name='shoot_opts'").fetchone():
        return None
    r = con.execute("SELECT v FROM shoot_opts WHERE shoot=? AND k=?", (shoot, k)).fetchone()
    return r[0] if r else None


STAR_CUTS = ((0.90, 5), (0.65, 4), (0.30, 3))   # quality percentile -> stars; below -> 2
# A group member is auto-marked deletable only when it is CLEARLY worse than the group's best.
# Marking every non-best member hit 12 of the user's 28 exported frames and matched the user's
# choices at chance (46%); a 0.15 score gap hit 1/28 with 82% agreement, 0.25 hit 0/28 with 90%
# (tuned on the same data -- optimistic). Similarity alone ("near-identical") was no better.
DELETE_GAP = 0.20


def quality(rows):
    """Own quality of each frame = mean of its shoot-percentiles of topiq_nr and musiq (the two
    single scores that agreed most with the user on the random test set, 68% / 63% of 41 pairs).
    Percentiles are per shoot, so a dim indoor shoot is not graded against a sunny one."""
    by = defaultdict(list)
    for r in rows:
        by[r["shoot"]].append(r)
    q = {}
    for fr in by.values():
        cols = []
        for k in ("topiq", "musiq"):
            v = np.array([r[k] if r[k] is not None else np.nan for r in fr], float)
            ok = np.isfinite(v)
            pct = np.full(len(v), np.nan)
            if ok.sum() >= 2:
                order = v[ok].argsort().argsort()
                pct[ok] = order / (ok.sum() - 1)
            cols.append(pct)
        m = np.nanmean(np.vstack(cols), axis=0)
        for r, x in zip(fr, m):
            q[r["id"]] = float(x) if np.isfinite(x) else 0.5
    return q


def stars_from_quality(x):
    for cut, st in STAR_CUTS:
        if x >= cut:
            return st
    return 2


def model_stars(res, rows):
    """Model rating -- a HINT for the viewer, never written to files or Lightroom.

    Single shots / unique frames: stars from their OWN quality (shoot percentile):
        5 = top 10%, 4 = top 35%, 3 = top 70%, 2 = the rest; a possible flaw with nothing to
        compare against gets 'check' (2 stars) but is never auto-marked deletable.
    Near-duplicate groups: ranked inside the group by own quality minus a focus penalty
        (log focus ratio vs the sharpest same-shot sibling); every member keeps its own quality
        stars, capped one below the group's best (min 2); members at least DELETE_GAP below the
        best are marked DELETABLE and get 1 star (the rest are left for the user to choose among).
    1 star always means "the model suggests deleting this" (confirmed flaw or clearly worse duplicate).
    Confirmed flaws (verdict reject): 1 star, deletable.
    Returns (stars, rank_score, quality, deletable)."""
    q = quality(rows)
    groups = defaultdict(list)
    for i, (v, _, g, _) in res.items():
        if v == "choose":
            groups[g].append(i)
    score = {}
    for i, (v, _, _, f) in res.items():
        score[i] = q[i] + 0.15 * math.log(max(f or 1.0, 1e-3))
    stars, deletable = {}, {}
    for i, (v, _, g, _) in res.items():
        own = stars_from_quality(q[i])
        if v == "reject":
            stars[i], deletable[i] = 1, 1
        elif v == "check":
            stars[i], deletable[i] = 2, 0
        elif v == "keep":
            stars[i], deletable[i] = own, 0
        else:
            best = max(groups[g], key=lambda j: score[j])
            if i == best:
                stars[i], deletable[i] = own, 0
            else:
                deletable[i] = int(score[best] - score[i] >= DELETE_GAP)
                # 1 star is reserved for frames the model suggests deleting
                stars[i] = 1 if deletable[i] else max(2, min(own, stars_from_quality(q[best]) - 1))
    return stars, score, q, deletable


def load(con, shoot=None):
    q = """SELECT p.id, p.shoot, p.base, p.burst, p.capture_time, p.emb,
                  f.lapvar_half_tile_max, f.lapvar_eye_max, f.lm_fit, f.blink, f.head_yaw, f.lapvar_half_log,
                  f.face_max_px, f.face_cx, f.face_cy, f.mean_half, f.clip_hi_half, f.topiq_nr, f.musiq
             FROM photos p LEFT JOIN features f ON f.id = p.id
            WHERE p.prev_cache IS NOT NULL"""
    args = []
    if shoot:
        q += " AND p.shoot = ?"
        args.append(shoot)
    cols = ["id", "shoot", "base", "burst", "ctime", "emb", "tile", "eye", "lm_fit", "blink", "yaw", "whole",
            "face_px", "fcx", "fcy", "mean", "clip_hi", "topiq", "musiq"]
    cats = {}
    if con.execute("SELECT name FROM sqlite_master WHERE name='category'").fetchone():
        cats = dict(con.execute("SELECT id, cat FROM category"))
    # ignore_eyes (user, 2026-10-19): on a second-camera shoot the subjects look at the main
    # photographer, so downcast / averted / posed-closed eyes are normal, not a flaw. Dropping
    # the blink value switches off the eyes reject, the "eyes?" check and the eye-patch focus gate.
    no_eyes = set()
    if con.execute("SELECT name FROM sqlite_master WHERE name='shoot_opts'").fetchone():
        no_eyes = {s for s, in con.execute("SELECT shoot FROM shoot_opts WHERE k='ignore_eyes' AND v='1'")}
    rows = []
    for r in con.execute(q, args):
        d = dict(zip(cols, r))
        d["cat"] = cats.get(d["id"]) or UNCAT
        if d["shoot"] in no_eyes:
            d["blink"] = None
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
    def sib_mean(r):
        """Median brightness of r's same-shot siblings (cos >= SAME_SHOT, r excluded), None if it
        has none. A scene chains frames up to 60 s apart at cos >= 0.85, which can span different
        compositions and light; the median of the whole scene rejected deliberately darker or
        brighter frames against unrelated ones."""
        if r["emb"] is None:
            return None
        v = [o["mean"] for o in frames if o is not r and o["mean"] and o["emb"] is not None
             and float(r["emb"] @ o["emb"]) >= SAME_SHOT]
        return float(np.median(v)) if v else None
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
            med_mean = sib_mean(r) if r["mean"] else None
            if med_mean and abs(math.log2(r["mean"] / med_mean)) > EXPO_STOPS:
                reasons.append("exposure")
        # (an absolute "> 25% blown" rule was dropped: bright skies tripped it on the burst's
        #  sharpest frame, _NJS2806; exposure is judged only relative to same-shot siblings)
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
            gid = f"{r['shoot']}#g{min(c['base'] for c in comp)}"
            for c in comp:
                out[c["id"]][0], out[c["id"]][2] = "choose", gid
    return out


def _epoch(ct):
    import time as _t
    try:
        return _t.mktime(_t.strptime(ct[:19], "%Y-%m-%dT%H:%M:%S"))
    except Exception:
        return None


def build_scenes(rows):
    """Every frame belongs to a scene: frames in capture order chain into one scene while the
    gap is <= SCENE_GAP_S and the frame looks like one of the previous few (cos >= SCENE_SIM).
    Bursts (<= 2 s) only covered sequences; a pose repeated 10 s later is the same choice."""
    by_shoot = defaultdict(list)
    for r in rows:
        by_shoot[r["shoot"]].append(r)
    scenes = {}
    for shoot, fr in by_shoot.items():
        fr.sort(key=lambda r: (r["ctime"] or "", r["base"]))
        cur, last_t = [], None
        def flush():
            if cur:
                sid = f"{shoot}#{cur[0]['base']}"
                for x in cur:
                    scenes[x["id"]] = sid
        for r in fr:
            t = _epoch(r["ctime"]) if r["ctime"] else None
            linked = False
            if cur and t is not None and last_t is not None and t - last_t <= SCENE_GAP_S and r["emb"] is not None:
                linked = any(o["emb"] is not None and float(r["emb"] @ o["emb"]) >= SCENE_SIM for o in cur[-5:])
            if not linked:
                flush()
                cur = []
            cur.append(r)
            last_t = t if t is not None else last_t
        flush()
    return scenes


def absolute_checks(rows, res, scenes):
    """Frames with no comparable sibling in their scene (no other frame at cos >= SAME_SHOT)
    cannot be rejected relative to anything. They are checked against the whole shoot and get
    the softer verdict 'check' (2 stars) -- a look, not a reject."""
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[scenes[r["id"]]].append(r)
    shoot_tile = defaultdict(list)
    shoot_mean = defaultdict(list)
    for r in rows:
        if r["tile"] is not None:
            shoot_tile[r["shoot"]].append(r["tile"])
        if r["mean"]:
            shoot_mean[r["shoot"]].append(r["mean"])
    med_tile = {k: float(np.median(v)) for k, v in shoot_tile.items()}
    med_mean = {k: float(np.median(v)) for k, v in shoot_mean.items()}
    n = 0
    for r in rows:
        v = res[r["id"]]
        if v[0] == "reject":
            continue
        sib = [o for o in by_scene[scenes[r["id"]]] if o is not r and o["emb"] is not None and r["emb"] is not None
               and float(r["emb"] @ o["emb"]) >= SAME_SHOT]
        if sib:
            continue
        why = []
        if r["tile"] is not None and r["shoot"] in med_tile and math.exp(r["tile"] - med_tile[r["shoot"]]) <= ABS_FOCUS:
            why.append("focus?")
        if ((r["face_px"] or 0) >= EYE_FACE_MIN and r["lm_fit"] == 1 and r["blink"] is not None
                and r["blink"] >= ABS_BLINK):
            why.append("eyes?")
        if r["mean"] and r["shoot"] in med_mean and abs(math.log2(r["mean"] / med_mean[r["shoot"]])) > ABS_EXPO_STOPS:
            why.append("exposure?")
        if why and v[0] == "keep":
            v[0], v[1] = "check", ",".join(why)
            n += 1
    return n


def only_focus(rows, res):
    """Documentary and landscape frames are not culled for taste (user, 2026-10-14): only the bad
    ones are marked, i.e. out of focus. Drop near-duplicate groups, the eyes and exposure rules
    and 'check' flags other than focus for them; keep focus rejects and focus checks.
    Uncategorised frames (category.py not run yet) get the same conservative treatment."""
    for r in rows:
        if r["cat"] == "portrait":
            continue
        v = res[r["id"]]
        reasons = [x for x in (v[1] or "").split(",") if x.startswith("focus")]
        if v[0] == "reject" and "focus" in reasons:
            v[0], v[1], v[2] = "reject", "focus", None
        elif v[0] == "check" and reasons:
            v[0], v[1], v[2] = "check", ",".join(reasons), None
        else:
            v[0], v[1], v[2] = "keep", "", None


def cmd_run(con, args):
    ensure_schema(con)
    rows = load(con, args.shoot)
    scenes = build_scenes(rows)
    by = defaultdict(list)
    for r in rows:
        by[scenes[r["id"]]].append(r)
    import time
    now, res = time.time(), {}
    for frames in by.values():
        res.update(cull_burst(frames, args.focus_ratio, args.blink, args.sim, args.measure))
    n_check = absolute_checks(rows, res, scenes)
    only_focus(rows, res)
    stars, suggest, qual, deletable = model_stars(res, rows)
    catof = {r["id"]: r["cat"] for r in rows}
    # remember the thresholds, so a re-cull from the viewer (K) uses the same ones
    con.execute("INSERT OR REPLACE INTO meta(k, v) VALUES('cull_args', ?)", (json.dumps(
        {"focus_ratio": args.focus_ratio, "blink": args.blink, "sim": args.sim, "measure": args.measure}),))
    con.executemany("""INSERT OR REPLACE INTO cull(id,verdict,reasons,grp,focus,ts,stars,suggest,scene,quality,deletable,category)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [(i, v, rs, g, f, now, stars[i], suggest.get(i), scenes[i], qual[i], deletable[i], catof[i])
                     for i, (v, rs, g, f) in res.items()])
    con.executemany("UPDATE photos SET verdict=? WHERE id=?", [(v, i) for i, (v, _, _, _) in res.items()])
    con.commit()
    c = Counter(v for v, *_ in res.values())
    why = Counter(x for v, rs, *_ in res.values() if v == "reject" for x in rs.split(","))
    groups = {g for v, _, g, _ in res.values() if g}
    print(f"cull: {len(res)} frames in {len(by)} scenes ({sum(len(v) == 1 for v in by.values())} single-frame) -> "
          f"reject {c['reject']} ({c['reject']/len(res):.0%}), check {c['check']}, "
          f"choose-from-group {c['choose']} in {len(groups)} groups, keep {c['keep']}")
    print(f"cull: reject reasons {dict(why)}")
    cc = Counter((r["cat"], res[r["id"]][0]) for r in rows)
    for cat in CATS:
        if any(cc[(cat, v)] for v in ("reject", "check", "choose", "keep")):
                print(f"cull: {cat:<13} " + ", ".join(f"{v} {cc[(cat, v)]}" for v in ("reject", "check", "choose", "keep") if cc[(cat, v)]))
    print(f"cull: model stars {dict(sorted(Counter(stars.values()).items()))}; "
          f"deletable {sum(deletable.values())} ({sum(deletable.values())/len(res):.0%})")
    n_uncat = sum(r["cat"] == UNCAT for r in rows)
    if n_uncat:
        print(f"cull: WARNING {n_uncat} of {len(rows)} frames have no category yet; only their out-of-focus "
              f"frames were marked (as for documentary/landscape: no near-duplicate groups, no other flags). Run "
              f"`tools/category.py --cache ... run` (it needs the cull scenes from this run), "
              f"then `tools/cull.py --cache ... run` again.")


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


def _verdicts(rows, scenes, ratio, blink, sim, measure):
    """cull_burst over the same scenes `run` uses (build_scenes). Grouping by the 2-s capture
    bursts here, as before, tuned the thresholds on a different grouping than they are applied to."""
    by = defaultdict(list)
    for r in rows:
        by[scenes[r["id"]]].append(r)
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
    scenes = build_scenes(rows)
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
                V = _verdicts(rows, scenes, ratio, blink, SIM_T, measure)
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
    V = _verdicts(rows, scenes, r, b, SIM_T, m)
    ok, n = score(V, test)
    print(f"tune: on the held-out random TEST set: {ok}/{n}" + (f" = {ok/n:.0%}" if n else " (no test pair has exactly one reject)"))
    # near-duplicate threshold
    dec = pairs("choice IN ('a','b')")
    for sim in (0.94, 0.95, 0.96, 0.97, 0.98):
        Vs = _verdicts(rows, scenes, r, b, sim, m)
        g = lambda i: Vs[i][2]
        tr = sum(1 for a, c, _ in ties if g(a) and g(a) == g(c))
        fd = sum(1 for a, c, _ in dec if g(a) and g(a) == g(c))
        share = np.mean([v[0] == "choose" for v in Vs.values()])
        print(f"  sim {sim:.2f}: too-similar pairs grouped {tr}/{len(ties)}, decided pairs grouped "
              f"{fd}/{len(dec)}, frames in choose-groups {share:.0%}")


def last_args(con):
    """CLI flags of the last `run` on this index (default thresholds if it never ran)."""
    r = con.execute("SELECT v FROM meta WHERE k='cull_args'").fetchone()
    a = json.loads(r[0]) if r else {}
    return ["--focus-ratio", str(a.get("focus_ratio", FOCUS_RATIO)), "--blink", str(a.get("blink", BLINK_T)),
            "--sim", str(a.get("sim", SIM_T)), "--measure", a.get("measure", FOCUS_MEASURE)]


def cmd_opt(con, args):
    ensure_schema(con)
    con.execute("INSERT OR REPLACE INTO shoot_opts(shoot, k, v) VALUES(?, 'ignore_eyes', ?)",
                (args.shoot, "1" if args.ignore_eyes == "on" else "0"))
    con.commit()
    print(f"cull: {args.shoot}: ignore_eyes {args.ignore_eyes}; re-run `cull.py run --shoot {args.shoot}`")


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
    p = sub.add_parser("opt", help="per-shoot switches (then re-run `run --shoot`)")
    p.add_argument("--shoot", required=True)
    p.add_argument("--ignore-eyes", choices=["on", "off"], required=True,
                   help="second-camera shoot: no closed-eyes rejects or eye checks")
    p = sub.add_parser("sheet")
    p.add_argument("--shoot", required=True)
    p.add_argument("--limit", type=int, default=12)
    a = ap.parse_args(argv)
    con = sqlite3.connect(os.path.join(a.cache, "index.sqlite"), timeout=60)
    {"run": cmd_run, "report": cmd_report, "sheet": cmd_sheet, "tune": cmd_tune, "opt": cmd_opt}[a.cmd](con, a)


if __name__ == "__main__":
    main()
