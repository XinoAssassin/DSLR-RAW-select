#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Personal score: learned from the user's own marks in tools/viewer.py, shown only when it
beats the model's own score on the fixed random test set.

Why from viewer marks: the active-learning loop asked about the hardest pairs, and a model
trained on those did not transfer to ordinary pairs (41-49% on the random test set, vs 68% for
the plain quality score). Marks made while browsing come from ordinary frames -- the
distribution the score is actually used on.

Training pairs (within a scene, never across): two frames the user rated differently --
pick vs reject, or different 0-5 stars. Marks copied from the model's suggestions with the
viewer's A key (marks.source = 'accept') are excluded, so the model never learns its own
suggestions back. The active-learning decisions can be added at a lower weight (--loop-weight).

Model: tools/activelearn.py's pairwise linear model on within-scene normalised features
(L2 strength chosen by CV). Gate: the score is published (table `personal`, 0-100 percentile
inside its scene) only if it has >= MIN_PAIRS user pairs AND beats the plain quality score on
the random test pairs. Status lives in table `personal_meta`.

    python tools/personal.py --cache D:\\rawscreen_al fit
    python tools/personal.py --cache D:\\rawscreen_al status
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import time

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import activelearn as al  # noqa: E402

MIN_PAIRS = 100

SCHEMA = """
CREATE TABLE IF NOT EXISTS personal (id INTEGER PRIMARY KEY, score REAL);
CREATE TABLE IF NOT EXISTS personal_meta (k TEXT PRIMARY KEY, v TEXT);
"""


def ensure_marks_source(con):
    have = {r[1] for r in con.execute("PRAGMA table_info(marks)")}
    if have and "source" not in have:
        con.execute("ALTER TABLE marks ADD COLUMN source TEXT DEFAULT 'user'")
        con.commit()


class SceneData(al.Data):
    """activelearn.Data, but grouped and normalised by cull scene instead of burst."""

    def __init__(self, con):
        super().__init__(con)
        scene = dict(con.execute("SELECT id, scene FROM cull"))
        self.burst = [scene.get(int(i)) or f"single#{int(i)}" for i in self.ids]
        self.groups = {}
        for k, b in enumerate(self.burst):
            self.groups.setdefault(b, []).append(k)
        self.groups = {b: np.array(v) for b, v in self.groups.items() if len(v) >= 2}
        self.z, self.pct = self._within_burst()


def mark_pairs(con, d: SceneData):
    """(row_a, row_b, y, w) for frames in the same scene that the user rated differently."""
    util = {}
    for i, pick, stars in con.execute(
            "SELECT id, pick, stars FROM marks WHERE COALESCE(source,'user') = 'user'"):
        if i not in d.row:
            continue
        if stars is not None:
            u = float(stars)
        elif pick == 1:
            u = 4.0
        elif pick == -1:
            u = 1.0
        else:
            continue
        util[d.row[i]] = u
    by = {}
    for k, u in util.items():
        by.setdefault(d.burst[k], []).append((k, u))
    out = []
    for frames in by.values():
        for x in range(len(frames)):
            for y in range(x + 1, len(frames)):
                (a, ua), (b, ub) = frames[x], frames[y]
                if ua != ub:
                    out.append((a, b, int(ua > ub), 1.0))
    return out


def accuracy(scorefn, pairs):
    ok = n = 0
    for a, b, y, _ in pairs:
        sa, sb = scorefn(a), scorefn(b)
        if sa is None or sb is None or sa == sb:
            continue
        n += 1
        ok += int((sa > sb) == bool(y))
    return ok, n


def _plain(v):
    """JSON-safe plain Python: numpy scalars -> int/float/bool, NaN/inf -> None. The viewer
    serialises this with json.dumps, and a bare NaN there is invalid JSON for the browser."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def _pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def cmd_fit(con, args):
    con.executescript(SCHEMA)
    ensure_marks_source(con)
    d = SceneData(con)
    mp = mark_pairs(con, d)
    lp = [(a, b, y, args.loop_weight) for a, b, y, _ in al.user_pairs(con, d)] if args.loop_weight > 0 else []
    test = al.test_pairs(con, d)
    q = dict(con.execute("SELECT id, quality FROM cull"))
    base_ok, base_n = accuracy(lambda k: q.get(int(d.ids[k])), test)
    baseline = base_ok / base_n if base_n else None
    meta = {"user_pairs": len(mp), "loop_pairs": len(lp), "test_pairs": len(test),
            "min_pairs": MIN_PAIRS, "baseline_acc": baseline, "test_acc": None, "l2": None,
            "active": False, "ts": time.time()}
    # Gate: >= MIN_PAIRS user pairs AND beats the quality score on the random test pairs.
    # Every failing condition is reported, in words the viewer shows as they are.
    reasons = []
    if len(mp) < MIN_PAIRS:
        reasons.append(f"{len(mp)} of {MIN_PAIRS} pairs")
    if not test:
        reasons.append("no random test pairs yet — run activelearn.py label --test")
    acc = s = None
    if len(mp) + len(lp) >= 8:                # PairModel.fit needs >= 8 pairs to fit anything
        m = al.PairModel(d, "linear").fit(mp + lp, n_boot=0)
        meta["l2"] = m.l2
        if test:
            acc = _plain(al.pair_accuracy(m, test))
            meta["test_acc"] = acc
        s = m.scores()                        # utility within its scene (mean P(win) vs siblings)
    if not reasons and (acc is None or not acc > (baseline or 0)):
        reasons.append(f"test accuracy {_pct(acc)} vs baseline {_pct(baseline)} "
                       f"(n={len(test)}) — does not beat the model score")
    good = not reasons and s is not None
    meta["active"] = good
    if not good:
        meta["reason"] = "; ".join(reasons) or "model could not be fitted"
    con.execute("DELETE FROM personal")       # no stale scores survive a failed gate
    if good:
        rows = []
        for idx in d.groups.values():
            order = idx[np.argsort(s[idx])]
            for r, k in enumerate(order):
                rows.append((int(d.ids[k]), round(100 * r / max(1, len(order) - 1))))
        con.executemany("INSERT INTO personal(id, score) VALUES(?,?)", rows)
    meta = {k: _plain(v) for k, v in meta.items()}
    con.execute("DELETE FROM personal_meta")  # no keys left over from an earlier fit
    con.executemany("INSERT INTO personal_meta(k, v) VALUES(?,?)",
                    [(k, json.dumps(v, allow_nan=False)) for k, v in meta.items()])
    con.commit()
    print("personal:", json.dumps(meta, indent=1, ensure_ascii=False))
    return meta


def status(con):
    """The last fit's meta, JSON-safe: rows written by older versions may hold NaN or bad JSON."""
    con.executescript(SCHEMA)
    out = {}
    for k, v in con.execute("SELECT k, v FROM personal_meta"):
        try:
            out[k] = _plain(json.loads(v))
        except (TypeError, ValueError):
            out[k] = None
    out["active"] = bool(out.get("active"))
    if not out["active"] and not out.get("reason"):
        out["reason"] = "not trained yet"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="personal score from the user's viewer marks")
    ap.add_argument("--cache", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--loop-weight", type=float, default=0.0,
                   help="include active-learning decisions at this weight (0 = viewer marks only)")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    con = sqlite3.connect(os.path.join(a.cache, "index.sqlite"), timeout=60)
    if a.cmd == "fit":
        cmd_fit(con, a)
    else:
        print(json.dumps(status(con), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
