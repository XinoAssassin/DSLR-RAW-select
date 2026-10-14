#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Active-learning loop that teaches the fused keep/delete score the user's taste.

The Lightroom catalog has no usable ratings (50,139 of 50,173 unrated), so the ranker is
bootstrapped from pairwise decisions the user makes on the pairs the current model is
LEAST certain about, plus free weak labels (individually developed / exported frames).

    prior     equal-weight within-burst z-score of the component scores (no labels)
    select    pick the next batch of within-burst pairs:
                near-ties under the current model, component disagreement
                (e.g. sharp-but-weak-aesthetics vs soft-but-strong), committee spread;
                pairs that decide a burst's pick are weighted up
    label     local web page: two frames side by side, arrow keys decide, click = 1:1
              crop from a half_size decode (the preview cannot show slight misfocus)
    fit       pairwise model on within-burst feature differences (LightGBM if installed,
              else sklearn HistGradientBoosting), user decisions + weighted weak pairs;
              writes a learned score + rank per frame
    curve     learning curve over the user's decisions in the order they were made, with
              a stopping rule (pick stability + held-out accuracy plateau)
    simulate  same loop against a SYNTHETIC user (hidden preference over the components
              plus answer noise) to size the label budget before spending user time.
              It measures the loop's query efficiency, not the user's taste.

Everything reads the index written by tools/rawscreener.py (`photos` table) and, if
present, the extra component scores written by tools/features.py (`features` table).
Decisions are stored in the same index.sqlite (`decisions` table) the moment they are made.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rawscreener as rs  # noqa: E402

# Raw per-image columns taken from `photos`. Anything numeric in `features` is added on top.
PHOTO_COLS = ["iqa_prev", "aes_prev", "lapvar_prev", "clip_hi_prev", "clip_lo_prev", "mean_prev"]
# Never features: timings and image geometry are not quality, and the finalist-only S6 columns
# (photos.iqa_half / lapvar_half) exist only where the old score was already high -- their mere
# presence leaks the old ranking. features.py recomputes half-size sharpness for every frame.
# Stage markers (eyes_v, content_v, ...) are constants -- not features.
EXCLUDE = {"iqa_half", "lapvar_half", "aes_half", "mean_half_photos", "t_iqa_f", "t_half_f",
           "half_ok", "half_w", "half_h", "eyes_v", "content_v", "people_v", "pdet_v", "person_v"}
# Feature freeze (2026-10-14): ~60 columns vs ~106 decided pairs. Both companion/bystander
# heuristics failed visual review (face-based: wrong main subject; person-based: companions
# right in ~4 of 12 hard cases), so their columns are stored but kept out of the model until
# `curve` on many more decisions can show they move held-out accuracy.
SHELVED = {"companions", "bystanders", "bystander_salience", "bystander_lookcam", "main_yaw5",
           "p_count", "p_main_h", "p_main_sharp", "p_main_facing", "p_companions",
           "p_bystanders", "p_byst_salience", "p_byst_lookcam", "p_byst_central"}
EXCLUDE |= SHELVED
# eye-patch focus counts only for open, visible, near-frontal eyes (see Data.__init__)
EYE_GATE_BLINK, EYE_GATE_YAW = 0.5, 45.0
# Columns that are monotone "higher is better" quality judgements; the prior averages these.
# Only those present are used. Heavy-tailed sharpness values are log-transformed first.
PRIOR_COMPONENTS = ["iqa_prev", "aes_prev", "topiq_nr", "musiq", "clipiqa",
                    "lapvar_half_tile_max", "lapvar_half_log"]
LOG_COLS = {"lapvar_prev", "lapvar_half"}
LOWER_IS_BETTER = {"clip_hi_prev", "clip_lo_prev", "brisque"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
  id      INTEGER PRIMARY KEY,
  ts      REAL,
  a       INTEGER NOT NULL,       -- photos.id shown on the LEFT
  b       INTEGER NOT NULL,       -- photos.id shown on the RIGHT
  choice  TEXT NOT NULL,          -- 'a' | 'b' | 'tie' | 'skip'
  batch   INTEGER,
  reason  TEXT,                   -- why the pair was selected
  ms      INTEGER                 -- time the user took
);
CREATE TABLE IF NOT EXISTS learned (
  id        INTEGER PRIMARY KEY,  -- photos.id
  score     REAL,                 -- utility within the burst (mean P(win) vs siblings)
  rank      INTEGER,
  model     TEXT,
  n_user    INTEGER,
  n_weak    INTEGER,
  ts        REAL
);
"""


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

class Data:
    """Frames grouped by burst, with within-burst normalised features."""

    def __init__(self, con, shoot=None):
        self.con = con
        feat_cols = []
        has_feat = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='features'").fetchone()
        if has_feat:
            for _, name, typ, *_ in con.execute("PRAGMA table_info(features)"):
                if (name != "id" and name not in EXCLUDE and not name.startswith("t_")
                        and (typ or "").upper() in ("REAL", "INTEGER", "NUMERIC", "")):
                    feat_cols.append(name)
        sel = ", ".join([f"p.{c}" for c in PHOTO_COLS] + [f"f.{c}" for c in feat_cols])
        join = "LEFT JOIN features f ON f.id = p.id" if has_feat else ""
        if not has_feat:
            sel = ", ".join(f"p.{c}" for c in PHOTO_COLS)
        q = f"""SELECT p.id, p.shoot, p.base, p.burst, p.cv_reject, {sel}
                  FROM photos p {join}
                 WHERE p.burst IS NOT NULL AND p.prev_cache IS NOT NULL"""
        args = []
        if shoot:
            q += " AND p.shoot = ?"
            args.append(shoot)
        rows = list(con.execute(q, args))
        self.cols = PHOTO_COLS + feat_cols
        self.ids = np.array([r[0] for r in rows], dtype=np.int64)
        self.shoot = [r[1] for r in rows]
        self.base = [r[2] for r in rows]
        self.burst = [r[3] for r in rows]
        raw = np.array([[np.nan if v is None else float(v) for v in r[5:]] for r in rows], dtype=np.float64)
        if raw.size == 0:
            raw = raw.reshape(0, len(self.cols))
        for j, c in enumerate(self.cols):
            if c in LOG_COLS:
                raw[:, j] = np.log1p(np.clip(raw[:, j], 0, None))
            if c in LOWER_IS_BETTER:
                raw[:, j] = -raw[:, j]
        # Eye-patch sharpness is only a focus measure when the eyes are visible and open.
        # Unconditioned, the user's chosen frame had the LOWER value in 63% of 92 pairs
        # (p=0.016); the crops showed why: blinks put a hard lash line in the patch, glasses
        # add glare edges, and with no eye visible the patch lands on hair. Gated to
        # lm_fit=1, blink<0.5, |yaw|<45 the effect drops to 41% of 56 (p=0.23).
        ix = {c: j for j, c in enumerate(self.cols)}
        if {"lapvar_eye_max", "lm_fit", "blink", "head_yaw"} <= ix.keys():
            fit, bl, yaw = raw[:, ix["lm_fit"]], raw[:, ix["blink"]], raw[:, ix["head_yaw"]]
            bad = ~((fit == 1) & (bl < EYE_GATE_BLINK) & (yaw < EYE_GATE_YAW))
            for cname in ("lapvar_eye_max", "lapvar_eye_min"):
                if cname in ix:
                    raw[bad, ix[cname]] = np.nan
        # drop columns that are entirely empty
        keep = [j for j in range(raw.shape[1]) if np.isfinite(raw[:, j]).any()]
        self.cols = [self.cols[j] for j in keep]
        self.raw = raw[:, keep]
        self.row = {int(i): k for k, i in enumerate(self.ids)}
        self.groups = {}
        for k, b in enumerate(self.burst):
            self.groups.setdefault(b, []).append(k)
        self.groups = {b: np.array(v) for b, v in self.groups.items() if len(v) >= 2}
        self.z, self.pct = self._within_burst()
        # DINOv2 embeddings (unit norm) -- used only to avoid asking about near-duplicates
        E = {i: np.frombuffer(e, np.float32) for i, e in con.execute(
            "SELECT id, emb FROM photos WHERE emb IS NOT NULL")}
        dim = len(next(iter(E.values()))) if E else 0
        self.emb = np.zeros((len(self.ids), dim), np.float32)
        for k, i in enumerate(self.ids):
            v = E.get(int(i))
            if v is not None and np.linalg.norm(v) > 0:
                self.emb[k] = v / np.linalg.norm(v)

    def _within_burst(self):
        import warnings
        from scipy.stats import rankdata
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        z = np.zeros_like(self.raw)
        pct = np.full_like(self.raw, 0.5)
        for idx in self.groups.values():
            x = self.raw[idx]
            mu = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0)
            sd = np.nanstd(np.where(np.isfinite(x), x, np.nan), axis=0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
            zz = (x - mu) / sd
            zz[~np.isfinite(zz)] = 0.0              # missing value = burst average
            z[idx] = zz
            for j in range(x.shape[1]):
                col = np.where(np.isfinite(x[:, j]), x[:, j], np.nanmedian(x[:, j]) if np.isfinite(x[:, j]).any() else 0)
                # average ranks: tied values (constant columns, counts, missing -> median) must
                # get equal pct. A plain argsort-of-argsort ranks ties by row order, i.e. by
                # frame order inside the burst -- that leaked capture order as a "feature".
                order = rankdata(col, method="average") - 1.0
                pct[idx, j] = order / max(1, len(idx) - 1)
        return z, pct

    def pair_x(self, ia, ib):
        """Antisymmetric pair features for rows ia, ib (arrays)."""
        return np.hstack([self.z[ia] - self.z[ib], self.pct[ia] - self.pct[ib]])

    def prior_scores(self):
        comps = [j for j, c in enumerate(self.cols) if c in PRIOR_COMPONENTS]
        if not comps:
            comps = list(range(len(self.cols)))
        return self.z[:, comps].mean(axis=1), [self.cols[j] for j in comps]


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

GBM_MIN_PAIRS = 150   # below this many labelled pairs, trees overfit; use the linear model


class _Logit:
    """Weighted L2 logistic regression without intercept (scipy only, no sklearn needed).
    No intercept + mirrored pairs makes the pairwise model exactly antisymmetric."""

    def __init__(self, l2=2.0):
        self.l2 = l2
        self.w = None

    def fit(self, X, y, sample_weight=None):
        from scipy.optimize import minimize
        X = np.nan_to_num(np.asarray(X, float)); y = np.asarray(y, float)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        sw = sw / sw.mean()

        def f(w):
            z = X @ w
            loss = np.sum(sw * (np.logaddexp(0, z) - y * z)) + 0.5 * self.l2 * w @ w
            g = X.T @ (sw * (1 / (1 + np.exp(-z)) - y)) + self.l2 * w
            return loss, g
        self.w = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-(np.nan_to_num(np.asarray(X, float)) @ self.w)))
        return np.c_[1 - p, p]


class _LGB:
    """LightGBM binary classifier through lgb.train (its sklearn wrapper needs scikit-learn)."""

    def __init__(self, seed, n):
        self.params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 7,
                       "min_data_in_leaf": max(5, min(20, n // 20)), "bagging_fraction": 0.8,
                       "bagging_freq": 1, "feature_fraction": 0.8, "lambda_l2": 1.0,
                       "seed": seed, "verbose": -1}
        self.rounds = 200 if n > 300 else 120
        self.booster = None

    def fit(self, X, y, sample_weight=None):
        import lightgbm as lgb
        ds = lgb.Dataset(np.asarray(X, float), label=np.asarray(y), weight=sample_weight)
        self.booster = lgb.train(self.params, ds, num_boost_round=self.rounds)
        return self

    def predict_proba(self, X):
        p = self.booster.predict(np.asarray(X, float))
        return np.c_[1 - p, p]


L2_GRID = (2.0, 20.0, 100.0, 500.0, 2000.0)


def _make_clf(seed=0, n=0, kind="auto", l2=2.0):
    if kind == "linear" or (kind == "auto" and n < GBM_MIN_PAIRS):
        return _Logit(l2), "linear"
    try:
        import lightgbm  # noqa: F401  (native API: no scikit-learn dependency)
        return _LGB(seed, n), "lightgbm"
    except ImportError:
        pass
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.06, max_leaf_nodes=7,
            min_samples_leaf=max(5, min(20, n // 20)), l2_regularization=1.0,
            random_state=seed), "sklearn-hgb"
    except ImportError:
        return _Logit(), "linear (no GBM library installed)"


class PairModel:
    """P(a preferred over b) from within-burst feature differences, made antisymmetric."""

    def __init__(self, data: Data, kind="auto"):
        self.d = data
        self.models = []
        self.kind = "prior"
        self.want = kind
        self.l2 = 2.0

    def fit(self, pairs, n_boot=0, seed=0):
        """pairs: list of (row_a, row_b, y in {0,1}, weight[, "tie"]). Pairs tagged "tie"
        (see tie_pairs) are trained on but never scored as cross-validation test items."""
        pairs = [p for p in pairs if p[3] > 0]          # weight-0 pairs carry no information
        if len(pairs) < 8 or len({p[2] for p in pairs}) < 2:
            self.models = []
            self.kind = "prior"
            return self
        a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
        y = np.array([p[2] for p in pairs], dtype=int)
        w = np.array([p[3] for p in pairs], dtype=float)
        X = self.d.pair_x(a, b)
        # CV folds are whole bursts (Data.burst; personal.SceneData stores the cull scene there):
        # pairs of one burst share frames, so pair-level folds leak a frame into its own test fold
        grp = [self.d.burst[int(i)] for i in a]
        testable = np.array([not (len(p) > 4 and p[4] == "tie") for p in pairs])
        # mirror every pair: (b, a) with the opposite label
        X2 = np.vstack([X, -X]); y2 = np.r_[y, 1 - y]; w2 = np.r_[w, w]
        rng = np.random.default_rng(seed)
        want = self.want
        # Shrinkage chosen by cross-validation inside every fit: at 142 decided pairs LOO went
        # 55% (l2=2) -> 62% (l2=500), i.e. the signal is weak and spread over many columns.
        self.l2, self.cv_acc = (self._cv_l2(X, y, w, grp, testable, seed) if len(y) >= 30
                                else (2.0, float("nan")))
        if want == "auto":
            # threshold on effective label mass, so down-weighted weak pairs cannot by themselves
            # push a few dozen real decisions into tree-model territory
            want = ("linear" if w.sum() < GBM_MIN_PAIRS
                    else self._cv_choose(X, y, w, grp, testable, seed))
        self.models = []
        for k in range(max(1, n_boot)):
            if n_boot:
                s = rng.integers(0, len(y), len(y))
                s = np.r_[s, s + len(y)]
            else:
                s = np.arange(len(y2))
            clf, self.kind = _make_clf(seed + k, len(y), want, self.l2)
            clf.fit(X2[s], y2[s], sample_weight=w2[s])
            self.models.append(clf)
        return self

    @staticmethod
    def _folds(grp, folds, seed):
        """Fold id per pair; each burst (group) goes to one fold as a whole."""
        keys = sorted(set(grp), key=str)
        g = dict(zip(keys, np.random.default_rng(seed).integers(0, folds, len(keys))))
        return np.array([g[k] for k in grp])

    @staticmethod
    def _cv_l2(X, y, w, grp, testable, seed, folds=5):
        """Pick the linear model's L2 strength by k-fold CV over ORIGINAL pairs, folded by burst
        (a pair, its mirror and every other pair of its burst stay in one fold); only testable
        (non-tie) pairs are scored. Returns (l2, its CV accuracy)."""
        fold = PairModel._folds(grp, folds, seed)
        best, best_acc = L2_GRID[0], -1.0
        for l2 in L2_GRID:
            hits = []
            for f in range(folds):
                tr, te = fold != f, (fold == f) & testable
                if te.sum() == 0 or len(set(y[tr])) < 2:
                    continue
                clf = _Logit(l2).fit(np.vstack([X[tr], -X[tr]]), np.r_[y[tr], 1 - y[tr]],
                                     sample_weight=np.r_[w[tr], w[tr]])
                p = 0.5 * (clf.predict_proba(X[te])[:, 1] + 1 - clf.predict_proba(-X[te])[:, 1])
                hits.append(float((((p > 0.5).astype(int) == y[te]) * w[te]).sum() / w[te].sum()))
            acc = float(np.mean(hits)) if hits else 0.0
            if acc > best_acc + 1e-9:
                best, best_acc = l2, acc
        return best, best_acc

    @staticmethod
    def _cv_choose(X, y, w, grp, testable, seed, folds=4):
        """Pick linear vs GBM by mirrored-pair cross-validated accuracy (the real taste may or
        may not be linear in the components; let the user's own decisions decide). Folded by
        burst, ties never scored -- as in _cv_l2."""
        fold = PairModel._folds(grp, folds, seed)
        acc = {}
        for kind in ("linear", "gbm"):
            hits = []
            for f in range(folds):
                tr, te = fold != f, (fold == f) & testable
                if te.sum() == 0 or len(set(y[tr])) < 2:
                    continue
                clf, _ = _make_clf(seed, int(tr.sum()), kind)
                clf.fit(np.vstack([X[tr], -X[tr]]), np.r_[y[tr], 1 - y[tr]], sample_weight=np.r_[w[tr], w[tr]])
                p = 0.5 * (clf.predict_proba(X[te])[:, 1] + 1 - clf.predict_proba(-X[te])[:, 1])
                hits.append(((p > 0.5).astype(int) == y[te]).mean())
            acc[kind] = float(np.mean(hits)) if hits else 0.0
        return "gbm" if acc["gbm"] > acc["linear"] + 0.01 else "linear"

    def proba(self, ia, ib, each=False):
        ia = np.atleast_1d(ia); ib = np.atleast_1d(ib)
        if not self.models:
            s, _ = self.d.prior_scores()
            p = 1.0 / (1.0 + np.exp(-1.5 * (s[ia] - s[ib])))
            return (p[None, :] if each else p)
        X = self.d.pair_x(ia, ib)
        ps = []
        for m in self.models:
            p1 = m.predict_proba(X)[:, 1]
            p2 = m.predict_proba(-X)[:, 1]
            ps.append(0.5 * (p1 + 1.0 - p2))
        ps = np.array(ps)
        return ps if each else ps.mean(axis=0)

    def scores(self):
        """Utility per frame = mean P(win) against every sibling in its burst."""
        out = np.full(len(self.d.ids), np.nan)
        for idx in self.d.groups.values():
            n = len(idx)
            A = np.repeat(idx, n); B = np.tile(idx, n)
            m = A != B
            p = self.proba(A[m], B[m])
            out[idx] = p.reshape(n, n - 1).mean(axis=1)
        return out


def ranks(data: Data, s):
    r = np.zeros(len(s), dtype=int)
    for idx in data.groups.values():
        order = idx[np.argsort(-s[idx])]
        r[order] = np.arange(1, len(idx) + 1)
    return r


# ---------------------------------------------------------------------------
# labels: user decisions + weak supervision
# ---------------------------------------------------------------------------

TEST_REASON = "test"   # decisions on the fixed random test set: never trained on, never re-asked


def user_pairs(con, data: Data, upto=None):
    q = f"SELECT a, b, choice FROM decisions WHERE choice IN ('a','b') AND COALESCE(reason,'') != '{TEST_REASON}' ORDER BY id"
    out = []
    for a, b, c in con.execute(q):
        if a in data.row and b in data.row:
            out.append((data.row[a], data.row[b], 1 if c == "a" else 0, 1.0))
    return out[:upto] if upto is not None else out


def test_pairs(con, data: Data):
    """Decided pairs of the fixed random test set (see `label --test`)."""
    out = []
    for a, b, c in con.execute("SELECT a, b, choice FROM decisions WHERE choice IN ('a','b') AND reason=? ORDER BY id",
                               (TEST_REASON,)):
        if a in data.row and b in data.row:
            out.append((data.row[a], data.row[b], 1 if c == "a" else 0, 1.0))
    return out


def select_test_batch(data: Data, seen: set, n=60, seed=12345):
    """Uniformly random within-burst pairs, NOT chosen by any model: bursts drawn uniformly, then
    a random pair inside, near-duplicates (cosine >= SIM_SKIP) excluded, each image once.
    Accuracy on these is an unbiased progress measure -- the actively selected pairs get harder
    as the model improves, so accuracy on them understates progress."""
    rng = np.random.default_rng(seed)
    bursts = list(data.groups.values())
    picked, used, tries = [], set(), 0
    while len(picked) < n and tries < 50 * n:
        tries += 1
        idx = bursts[rng.integers(len(bursts))]
        a, b = (int(x) for x in rng.choice(idx, 2, replace=False))
        key = (min(data.ids[a], data.ids[b]), max(data.ids[a], data.ids[b]))
        if key in seen or a in used or b in used:
            continue
        if data.emb.shape[1] and float(data.emb[a] @ data.emb[b]) >= SIM_SKIP:
            continue
        picked.append((a, b, 0.0, TEST_REASON, 0.5))
        used.update((a, b))
        seen.add(key)
    return picked


def tie_pairs(con, data: Data):
    """'Too similar' answers (stored as choice='tie'): the user judged the two frames
    interchangeable. Trained as a soft tie -- the pair in both directions at half weight,
    i.e. a target of P(a beats b) = 0.5 -- so the model learns those differences don't matter.
    Tagged "tie" (5th element): PairModel trains on them but never scores them in CV."""
    out = []
    for a, b in con.execute(f"SELECT a, b FROM decisions WHERE choice='tie' AND COALESCE(reason,'') != '{TEST_REASON}' ORDER BY id"):
        if a in data.row and b in data.row:
            ra, rb = data.row[a], data.row[b]
            out += [(ra, rb, 1, 0.5, "tie"), (ra, rb, 0, 0.5, "tie")]
    return out


def weak_pairs(data: Data, path, min_weight=0.0, scale=0.5):
    """Positive frame vs each non-positive sibling in its burst, down-weighted."""
    if not path or not os.path.exists(path) or scale <= 0:
        return [], 0
    labels = json.load(open(path, encoding="utf-8")).get("labels", [])
    key = {(s, b): k for k, (s, b) in enumerate(zip(data.shoot, data.base))}
    pos = {}
    for L in labels:
        if L.get("label") != 1 or float(L.get("weight", 0)) < min_weight:
            continue
        k = key.get((L["shoot"], L["base"]))
        if k is not None:
            pos[k] = max(pos.get(k, 0.0), float(L.get("weight", 1.0)))
    out = []
    for k, w in pos.items():
        idx = data.groups.get(data.burst[k])
        if idx is None:
            continue
        for j in idx:
            if j != k and j not in pos:
                out.append((k, int(j), 1, w * scale))
    return out, len(pos)


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

def component_disagreement(data: Data, ia, ib):
    """1 = components split evenly on which frame is better, 0 = unanimous."""
    comps = [j for j, c in enumerate(data.cols) if c in PRIOR_COMPONENTS] or list(range(len(data.cols)))
    d = data.z[ia][:, comps] - data.z[ib][:, comps]
    w = np.minimum(np.abs(d), 2.0)
    tot = w.sum(axis=1)
    net = np.abs((np.sign(d) * w).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = 1.0 - np.where(tot > 1e-9, net / tot, 1.0)
    return r


EXPLORE_DECAY_AT = 100   # decisions after which exploration drops to 10%

# P(user answers "too similar") by DINOv2 cosine of the pair, measured on the user's first
# 120 answers: <0.95 2% (n=40), 0.95-0.97 30% (n=20), 0.97-0.98 52% (n=31), >=0.98 79% (n=29).
SIM_KNOTS = np.array([0.95, 0.96, 0.975, 0.985])
SIM_P = np.array([0.02, 0.30, 0.52, 0.79])
SIM_SKIP = 0.98          # never ask above this; either frame is fine per the user


def p_too_similar(cos):
    return np.interp(cos, SIM_KNOTS, SIM_P)


def select_batch(data: Data, model: PairModel, seen: set, n=40, per_burst=2, top_k=8,
                 explore=0.3, seed=0):
    """Highest-acquisition within-burst pairs not yet asked, with a fraction `explore` of the
    batch drawn uniformly from the same candidate set. Pure uncertainty sampling starts from
    near-ties of a near-chance prior and learned less than random pairs for the first ~100
    decisions in simulation; the random share fixes that cold start."""
    s = model.scores()
    cand_a, cand_b = [], []
    for idx in data.groups.values():
        order = idx[np.argsort(-s[idx])][:top_k]
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                a, b = int(order[i]), int(order[j])
                key = (min(data.ids[a], data.ids[b]), max(data.ids[a], data.ids[b]))
                if key not in seen:
                    cand_a.append(a); cand_b.append(b)
    if not cand_a:
        return []
    A = np.array(cand_a); B = np.array(cand_b)
    if data.emb.shape[1]:
        cos = np.einsum("ij,ij->i", data.emb[A], data.emb[B])
        keep = cos < SIM_SKIP
        A, B, cos = A[keep], B[keep], cos[keep]
        if not len(A):
            return []
    else:
        cos = np.zeros(len(A))
    each = model.proba(A, B, each=True)
    p = each.mean(axis=0)
    tie = 1.0 - 2.0 * np.abs(p - 0.5)
    dis = component_disagreement(data, A, B)
    spread = np.minimum(each.std(axis=0) / 0.25, 1.0) if each.shape[0] > 1 else np.zeros_like(p)
    r = ranks(data, s)
    importance = np.where(np.minimum(r[A], r[B]) <= 2, 1.0, 0.6)
    # expected information: an answer the user can actually give
    acq = (0.45 * tie + 0.35 * dis + 0.20 * spread) * importance * (1.0 - p_too_similar(cos))
    rng = np.random.default_rng(seed + len(seen))
    # decaying exploration: the full share while the model is cold, 0.1 after EXPLORE_DECAY_AT
    share = explore if len(seen) < EXPLORE_DECAY_AT else min(explore, 0.1)
    n_explore = int(round(n * share))
    picked, per, used, taken = [], {}, set(), set()

    def take(order, limit, label):
        for k in order:
            if len(picked) >= limit:
                return
            a, b = int(A[k]), int(B[k])
            bid = data.burst[a]
            if k in taken or per.get(bid, 0) >= per_burst or a in used or b in used:
                continue
            if label is None:
                why = "tie" if tie[k] >= max(dis[k], spread[k]) else ("disagree" if dis[k] >= spread[k] else "committee")
            else:
                why = label
            picked.append((a, b, float(acq[k]), why, float(p[k])))
            per[bid] = per.get(bid, 0) + 1
            used.update((a, b))
            taken.add(k)

    take(rng.permutation(len(A)), n_explore, "explore")      # pass 1: uniform exploration
    take(np.argsort(-acq), n, None)                           # pass 2: most informative
    return picked


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def pair_accuracy(model: PairModel, pairs):
    if not pairs:
        return float("nan")
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    y = np.array([p[2] for p in pairs])
    return float(((model.proba(a, b) > 0.5).astype(int) == y).mean())


def pick_agreement(data: Data, s1, s2):
    agree = [int(np.argmax(s1[idx]) == np.argmax(s2[idx])) for idx in data.groups.values()]
    return float(np.mean(agree)) if agree else float("nan")


def weak_hits(data: Data, s, path, min_weight=0.8):
    """Top-1 hit rate and MRR of weak positives inside their bursts (an independent yardstick
    when the weak labels are NOT used for training)."""
    if not path or not os.path.exists(path):
        return None
    labels = json.load(open(path, encoding="utf-8")).get("labels", [])
    key = {(sh, b): k for k, (sh, b) in enumerate(zip(data.shoot, data.base))}
    r = ranks(data, s)
    rr, hits = [], []
    for L in labels:
        if L.get("label") != 1 or float(L.get("weight", 0)) < min_weight:
            continue
        k = key.get((L["shoot"], L["base"]))
        if k is None or data.burst[k] not in data.groups:
            continue
        rr.append(1.0 / r[k]); hits.append(int(r[k] == 1))
    if not rr:
        return None
    return {"n": len(rr), "mrr": float(np.mean(rr)), "top1": float(np.mean(hits))}


def weak_report(data: Data, path, scores):
    """Top-1 / MRR of weak positives under several scorings, plus the random baseline."""
    out = {}
    for name, sc in scores.items():
        out[name] = weak_hits(data, sc, path)
    labels = json.load(open(path, encoding="utf-8")).get("labels", [])
    key = {(sh, b): k for k, (sh, b) in enumerate(zip(data.shoot, data.base))}
    sizes = [len(data.groups[data.burst[key[(L["shoot"], L["base"])]]])
             for L in labels if L.get("label") == 1 and float(L.get("weight", 0)) >= 0.8
             and (L["shoot"], L["base"]) in key and data.burst[key[(L["shoot"], L["base"])]] in data.groups]
    if sizes:
        out["random (chance)"] = {"n": len(sizes), "top1": float(np.mean([1 / n for n in sizes])),
                                  "mrr": float(np.mean([np.mean([1 / r for r in range(1, n + 1)]) for n in sizes]))}
    return out


def learning_curve(data: Data, upairs, wpairs, steps=None, test_frac=0.25, kind="auto", fixed=None):
    """Fit on the first n user decisions (+ weak), test on the LAST test_frac of decisions."""
    n_all = len(upairs)
    n_test = max(10, int(n_all * test_frac))
    train_pool, test = upairs[:n_all - n_test], upairs[n_all - n_test:]
    if steps is None:
        steps = sorted({k for k in [0, 10, 20, 40, 60, 80, 100, 150, 200, 250, 300, 400, 500, 700, 1000]
                        if k <= len(train_pool)} | {len(train_pool)})
    rows, prev = [], None
    full = PairModel(data, kind).fit(train_pool + wpairs).scores()
    for n in steps:
        m = PairModel(data, kind).fit(train_pool[:n] + wpairs)
        s = m.scores()
        rows.append({"n_user": n, "acc_heldout": pair_accuracy(m, test),
                     "acc_test": pair_accuracy(m, fixed) if fixed else float("nan"),
                     "pick_vs_final": pick_agreement(data, s, full),
                     "pick_vs_prev": pick_agreement(data, s, prev) if prev is not None else float("nan"),
                     "model": m.kind})
        prev = s
    return rows, len(test)


def plateau(rows, acc_eps=0.01, stab=0.95):
    """First n after which held-out accuracy gains < acc_eps over the next two steps AND the
    burst picks agree with the previous step on >= stab of bursts."""
    for i in range(1, len(rows) - 2):
        a0 = rows[i]["acc_heldout"]
        gain = max(rows[i + 1]["acc_heldout"], rows[i + 2]["acc_heldout"]) - a0
        if gain < acc_eps and rows[i + 1]["pick_vs_prev"] >= stab:
            return rows[i]["n_user"]
    return None


# ---------------------------------------------------------------------------
# labelling UI
# ---------------------------------------------------------------------------

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>rawscreener - which is better?</title>
<style>
body{background:#1b1b1b;color:#ddd;font:14px system-ui,sans-serif;margin:0}
#bar{padding:8px 14px;background:#111;display:flex;gap:18px;align-items:center}
#wrap{display:flex;gap:8px;padding:8px;height:calc(100vh - 150px)}
.side{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;position:relative}
.side img{max-width:100%;max-height:100%;object-fit:contain;cursor:crosshair;border:3px solid transparent}
.side img.win{border-color:#3c3}
#zoom{display:flex;gap:8px;justify-content:center;height:0;overflow:hidden}
#zoom.on{height:auto;padding:6px}
#zoom img{width:46vw;max-width:600px}
kbd{background:#333;border-radius:3px;padding:1px 5px}
.meta{font-size:12px;color:#999;margin-top:4px}
</style></head><body>
<div id="bar"><b id="prog"></b>
<span><kbd>&larr;</kbd> left better &nbsp; <kbd>&rarr;</kbd> right better &nbsp; <kbd>&darr;</kbd> too similar (either is fine)
&nbsp; <kbd>s</kbd> skip &nbsp; <kbd>Backspace</kbd> undo &nbsp; <b>click</b> a point = 1:1 crop of both (focus check)</span></div>
<div id="wrap"><div class="side"><img id="A"><div class="meta" id="mA"></div></div>
<div class="side"><img id="B"><div class="meta" id="mB"></div></div></div>
<div id="zoom"><img id="zA"><img id="zB"></div>
<script>
let cur=null,t0=0;
async function next(){
  const r=await (await fetch('/next')).json();
  if(r.done){document.body.innerHTML='<h2 style="padding:30px">Batch done ('+r.n+' decisions). Return to the terminal.</h2>';return}
  cur=r;t0=performance.now();
  document.getElementById('A').src='/img/'+r.a.id;document.getElementById('B').src='/img/'+r.b.id;
  document.getElementById('mA').textContent=r.a.base;document.getElementById('mB').textContent=r.b.base;
  document.getElementById('prog').textContent=(r.i+1)+' / '+r.n+'  ('+r.burst+')';
  document.getElementById('zoom').className='';
}
async function decide(c){
  if(!cur)return;
  await fetch('/decide',{method:'POST',body:JSON.stringify({k:cur.k,choice:c,ms:Math.round(performance.now()-t0)})});
  next();
}
document.addEventListener('keydown',e=>{
  if(e.key=='ArrowLeft')decide('a');else if(e.key=='ArrowRight')decide('b');
  else if(e.key=='ArrowDown')decide('tie');else if(e.key=='s')decide('skip');
  else if(e.key=='Backspace'){fetch('/undo',{method:'POST'}).then(next)}
});
for(const side of ['A','B']){
  document.getElementById(side).addEventListener('click',ev=>{
    const im=ev.target,r=im.getBoundingClientRect();
    const fx=(ev.clientX-r.left)/r.width,fy=(ev.clientY-r.top)/r.height;
    document.getElementById('zA').src='/zoom/'+cur.a.id+'?x='+fx+'&y='+fy;
    document.getElementById('zB').src='/zoom/'+cur.b.id+'?x='+fx+'&y='+fy;
    document.getElementById('zoom').className='on';
  });
}
next();
</script></body></html>"""


class LabelSession:
    def __init__(self, con_path, data: Data, batch, batch_no):
        self.con_path = con_path
        self.d = data
        self.batch = batch            # list of (a_row, b_row, acq, why, p)
        self.batch_no = batch_no
        self.i = 0
        self.done_ids = []
        self.lock = threading.Lock()
        self._half = {}
        # Random placement, fresh every session. Alternating by pair index put the model's
        # favourite on a fixed side and repeated the same placement on a retest; the user
        # measurably favours the right-hand frame (42/61 over two sessions, independent of
        # where the prior's favourite was), so placement must not correlate with content.
        rng = np.random.default_rng()
        self.swap = rng.random(len(batch)) < 0.5

    def con(self):
        c = sqlite3.connect(self.con_path, timeout=30)
        return c

    def preview_jpeg(self, pid):
        import cv2
        c = self.con()
        img = rs.load_preview(c, pid)
        c.close()
        if img is None:
            return None
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return buf.tobytes() if ok else None

    def zoom_jpeg(self, pid, fx, fy, size=600):
        """1:1 crop from the half_size decode (rawpy applies orientation itself)."""
        import cv2
        with self.lock:
            arr = self._half.get(pid)
        if arr is None:
            try:
                import rawpy
            except ImportError:
                rawpy = None
            c = self.con()
            src = c.execute("SELECT src_path FROM photos WHERE id=?", (pid,)).fetchone()[0]
            if rawpy is None:
                # Fallback: the preview cannot show slight misfocus; label the crop so the user knows.
                arr = rs.load_preview(c, pid)
                c.close()
                arr = cv2.resize(arr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                cv2.putText(arr, "PREVIEW x2 (rawpy missing) - not a focus check", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                c.close()
                with rawpy.imread(src) as raw:
                    rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
                arr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            with self.lock:
                if len(self._half) > 6:
                    self._half.pop(next(iter(self._half)))
                self._half[pid] = arr
        h, w = arr.shape[:2]
        cx, cy = int(fx * w), int(fy * h)
        x0 = min(max(0, cx - size // 2), max(0, w - size)); y0 = min(max(0, cy - size // 2), max(0, h - size))
        ok, buf = cv2.imencode(".jpg", arr[y0:y0 + size, x0:x0 + size], [cv2.IMWRITE_JPEG_QUALITY, 95])
        return buf.tobytes() if ok else None

    def next_payload(self):
        if self.i >= len(self.batch):
            return {"done": True, "n": len(self.done_ids)}
        a, b, acq, why, p = self.batch[self.i]
        if self.swap[self.i]:              # random side per pair (see LabelSession.__init__)
            a, b = b, a
        d = self.d
        return {"done": False, "k": self.i, "i": self.i, "n": len(self.batch), "burst": d.burst[a],
                "a": {"id": int(d.ids[a]), "base": d.base[a]}, "b": {"id": int(d.ids[b]), "base": d.base[b]},
                "why": why}

    def decide(self, k, choice, ms):
        if k != self.i or choice not in ("a", "b", "tie", "skip"):
            return
        a, b, acq, why, p = self.batch[k]
        if self.swap[k]:
            a, b = b, a
        c = self.con()
        cur = c.execute("INSERT INTO decisions(ts,a,b,choice,batch,reason,ms) VALUES(?,?,?,?,?,?,?)",
                        (time.time(), int(self.d.ids[a]), int(self.d.ids[b]), choice, self.batch_no, why, ms))
        c.commit()
        self.done_ids.append(cur.lastrowid)
        c.close()
        self.i += 1

    def undo(self):
        if not self.done_ids:
            return
        c = self.con()
        c.execute("DELETE FROM decisions WHERE id=?", (self.done_ids.pop(),))
        c.commit()
        c.close()
        self.i = max(0, self.i - 1)


def serve(session: LabelSession, port, host="127.0.0.1"):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path == "/":
                    return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                if u.path == "/next":
                    return self._send(200, json.dumps(session.next_payload()).encode(), "application/json")
                if u.path.startswith("/img/"):
                    b = session.preview_jpeg(int(u.path[5:]))
                    return self._send(200 if b else 404, b or b"", "image/jpeg")
                if u.path.startswith("/zoom/"):
                    q = parse_qs(u.query)
                    b = session.zoom_jpeg(int(u.path[6:]), float(q["x"][0]), float(q["y"][0]))
                    return self._send(200 if b else 404, b or b"", "image/jpeg")
            except Exception as e:
                return self._send(500, str(e).encode(), "text/plain")
            self._send(404, b"", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            if self.path == "/decide":
                j = json.loads(body)
                session.decide(int(j["k"]), j["choice"], int(j.get("ms", 0)))
            elif self.path == "/undo":
                session.undo()
            self._send(200, b"{}", "application/json")

    httpd = ThreadingHTTPServer((host, port), H)
    shown = host if host not in ("0.0.0.0", "") else "<this machine's IP>"
    print(f"label: open http://{shown}:{port}/  ({len(session.batch)} pairs). Ctrl-C to stop early;"
          f" every decision is saved as it is made.")
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        while session.i < len(session.batch):
            time.sleep(0.5)
        time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nlabel: stopped early")
    httpd.shutdown()


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def open_index(cache):
    db = os.path.join(cache, "index.sqlite")
    if not os.path.exists(db):
        sys.exit(f"no index at {db}; run tools/rawscreener.py --cache {cache} run --shoot ... first")
    con = sqlite3.connect(db, timeout=60)
    con.executescript(SCHEMA)
    con.commit()
    return con, db


def seen_pairs(con, data):
    out = set()
    for a, b in con.execute("SELECT a, b FROM decisions"):
        out.add((min(a, b), max(a, b)))
    return out


def fit_model(con, data, weak, weak_scale, n_boot=5, upto=None, kind="auto"):
    up = user_pairs(con, data, upto)
    wp, npos = weak_pairs(data, weak, scale=weak_scale) if weak else ([], 0)
    m = PairModel(data, kind).fit(up + tie_pairs(con, data) + wp, n_boot=n_boot if len(up) >= 20 else 0)
    return m, up, wp, npos


def cmd_prior(con, data, weak=None):
    s, comps = data.prior_scores()
    sizes = [len(v) for v in data.groups.values()]
    print(f"prior: {len(data.ids)} frames in {len(data.groups)} bursts with >=2 frames "
          f"(median size {int(np.median(sizes)) if sizes else 0}, max {max(sizes) if sizes else 0})")
    print(f"prior: features available: {', '.join(data.cols)}")
    print(f"prior: fused score = mean within-burst z of: {', '.join(comps)}")
    comps_j = [data.cols.index(c) for c in comps]
    if len(comps_j) >= 2:
        z = data.z[:, comps_j]
        print("prior: within-burst rank agreement between components (Spearman):")
        from scipy.stats import spearmanr
        R = spearmanr(z).correlation
        R = np.atleast_2d(R)
        print("    " + "".join(f"{c[:10]:>11}" for c in comps))
        for i, c in enumerate(comps):
            print(f"    {c[:10]:<10}" + "".join(f"{R[i, j]:>11.2f}" for j in range(len(comps))))
    if weak:
        sc = {"fused prior": s}
        for c in data.cols:
            sc[c] = data.z[:, data.cols.index(c)]
        rep = weak_report(data, weak, sc)
        print("prior: how often each scoring puts the user's exported/edited frame (w>=0.8) first in its burst:")
        for name, r in sorted(rep.items(), key=lambda kv: -(kv[1] or {"mrr": -1})["mrr"]):
            if r:
                print(f"    {name:<24} top-1 {r['top1']:>5.0%}   MRR {r['mrr']:.2f}   (n={r['n']})")


def cmd_select(con, data, args, model=None):
    model = model or fit_model(con, data, args.weak, args.weak_scale, kind=args.model)[0]
    batch = select_batch(data, model, seen_pairs(con, data), n=args.batch, per_burst=args.per_burst,
                         explore=args.explore)
    from collections import Counter
    print(f"select: {len(batch)} pairs (model={model.kind}); reasons {dict(Counter(b[3] for b in batch))}")
    for a, b, acq, why, p in batch[:args.show]:
        print(f"    {data.burst[a]:<28} {data.base[a]:<12} vs {data.base[b]:<12} p={p:.2f} acq={acq:.2f} {why}")
    return batch, model


def cmd_fit(con, data, args, quiet=False):
    m, up, wp, npos = fit_model(con, data, args.weak, args.weak_scale, kind=args.model)
    s = m.scores()
    r = ranks(data, s)
    now = time.time()
    con.executemany("INSERT OR REPLACE INTO learned(id,score,rank,model,n_user,n_weak,ts) VALUES(?,?,?,?,?,?,?)",
                    [(int(data.ids[k]), float(s[k]), int(r[k]), m.kind, len(up), npos, now)
                     for k in range(len(s)) if np.isfinite(s[k])])
    con.commit()
    prior, _ = data.prior_scores()
    if not quiet:
        print(f"fit: model={m.kind} user_pairs={len(up)} weak_positives={npos} weak_pairs={len(wp)}")
        fx = test_pairs(con, data)
        if fx:
            k = int(round(pair_accuracy(m, fx) * len(fx)))
            pk = sum(int((prior[a] > prior[b]) == y) for a, b, y, _ in fx)
            print(f"fit: fixed random test set (n={len(fx)}): learned {k}/{len(fx)} = {k/len(fx):.0%}, "
                  f"unlabelled prior {pk}/{len(fx)} = {pk/len(fx):.0%}")
        print(f"fit: burst picks that differ from the unlabelled prior: "
              f"{1 - pick_agreement(data, s, prior):.0%} of {len(data.groups)} bursts")
        wh_p = weak_hits(data, prior, args.weak); wh_l = weak_hits(data, s, args.weak)
        if wh_p:
            tag = "TRAINED ON these, not independent" if args.weak and args.weak_scale > 0 else "held out"
            print(f"fit: weak positives (w>=0.8) top-1 / MRR in their bursts -- prior {wh_p['top1']:.0%} / "
                  f"{wh_p['mrr']:.2f}, learned {wh_l['top1']:.0%} / {wh_l['mrr']:.2f}  (n={wh_p['n']}; {tag})")
    return m


def cmd_curve(con, data, args):
    up = user_pairs(con, data)
    wp, npos = weak_pairs(data, args.weak, scale=args.weak_scale) if args.weak else ([], 0)
    wp = wp + tie_pairs(con, data)       # ties train the model but are never test items
    if len(up) < 30:
        print(f"curve: only {len(up)} user decisions; need >= 30 for a held-out curve")
        return
    fixed = test_pairs(con, data)
    rows, n_test = learning_curve(data, up, wp, kind=args.model, fixed=fixed)
    print(f"curve: held-out = the last {n_test} decided pairs (time order); extra training pairs (weak + too-similar): {len(wp)}")
    print(f"curve: fixed random test set: {len(fixed)} decided pairs"
          + ("" if fixed else " -- none yet; label one with `label --test 60` (unbiased progress measure)"))
    print(f"  {'n_user':>7}{'acc_heldout':>13}{'acc_test':>10}{'pick_vs_prev':>14}{'pick_vs_final':>15}  model")
    for r in rows:
        print(f"  {r['n_user']:>7}{r['acc_heldout']:>13.3f}{r['acc_test']:>10.3f}{r['pick_vs_prev']:>14.3f}"
              f"{r['pick_vs_final']:>15.3f}  {r['model']}")
    n = plateau(rows)
    print(f"curve: plateau at ~{n} decisions" if n is not None else
          "curve: no plateau yet -- keep labelling")
    ties = con.execute("SELECT SUM(choice='tie'), SUM(choice='skip'), COUNT(*), AVG(ms) FROM decisions").fetchone()
    print(f"curve: {ties[2]} decisions logged ({ties[0] or 0} too-similar, {ties[1] or 0} skipped), "
          f"mean {int(ties[3] or 0)} ms per decision")


def cmd_label(con, db, data, args):
    batch_no = (con.execute("SELECT MAX(batch) FROM decisions").fetchone()[0] or 0) + 1
    if args.test:
        batch = select_test_batch(data, seen_pairs(con, data), n=args.test)
        print(f"label: fixed random TEST batch of {len(batch)} pairs (never trained on)")
        serve(LabelSession(db, data, batch, batch_no), args.port, args.host)
        cmd_fit(con, data, args)
        return
    for rnd in range(args.rounds):
        batch, model = cmd_select(con, data, args)
        if not batch:
            print("label: no unasked pairs left")
            break
        sess = LabelSession(db, data, batch, batch_no + rnd)
        serve(sess, args.port, args.host)
        cmd_fit(con, data, args)
        if sess.i < len(batch):
            break
    cmd_curve(con, data, args)


def _synthetic_user(data: Data, seed):
    """Hidden taste: random weights over the within-burst component z-scores, with
    aesthetics and half-size sharpness weighted up so it disagrees with the equal-weight
    prior, plus one mild nonlinear interaction. Returns per-frame true utility."""
    rng = np.random.default_rng(1000 + seed)
    nc = data.z.shape[1]
    w = rng.normal(0, 1, nc)
    for j, c in enumerate(data.cols):
        if c in ("aes_prev", "laion_aes"):
            w[j] = 2.0
        if c.startswith("lapvar_half"):
            w[j] = 1.5
    w /= np.linalg.norm(w)
    util = data.z @ w * 3.0
    i, j = rng.integers(0, nc, 2)
    return util + 0.5 * np.tanh(data.z[:, i]) * data.z[:, j]


def _sim_run(data: Data, util, mode, args, seed):
    rng = np.random.default_rng(seed)

    def answer(a, b):
        if rng.random() < args.flip:
            return int(rng.random() < 0.5)
        return int(rng.random() < 1 / (1 + np.exp(-(util[a] - util[b]) / args.temp)))

    all_pairs = [(int(idx[i]), int(idx[j])) for idx in data.groups.values()
                 for i in range(len(idx)) for j in range(i + 1, len(idx))]
    key = lambda a, b: (min(data.ids[a], data.ids[b]), max(data.ids[a], data.ids[b]))
    labelled, seen, m, curve = [], set(), PairModel(data, args.model), []
    while len(labelled) < args.max_labels:
        batch = []
        if mode == "active":
            batch = [(a, b) for a, b, *_ in select_batch(data, m, seen, n=args.batch, per_burst=args.per_burst,
                                                         explore=args.explore, seed=seed)]
        # random mode, or topping up a short active batch so every run hits the same n
        taken = {key(a, b) for a, b in batch}
        pool = [p for p in all_pairs if key(*p) not in seen and key(*p) not in taken]
        need = args.batch - len(batch)
        if need > 0 and pool:
            batch += [pool[i] for i in rng.choice(len(pool), size=min(need, len(pool)), replace=False)]
        if not batch:
            break
        for a, b in batch:
            seen.add(key(a, b))
            labelled.append((a, b, answer(a, b), 1.0))
        m = PairModel(data, args.model).fit(labelled, n_boot=3 if mode == "active" and len(labelled) >= 20 else 0,
                                            seed=seed + len(labelled))
        curve.append((len(labelled), pick_agreement(data, m.scores(), util)))
    return curve


def cmd_simulate(con, data, args):
    """Synthetic-user runs, averaged over seeds, active selection vs random pairs.
    This sizes the loop's label budget; it does NOT measure the real user's taste."""
    n_pairs = sum(len(v) * (len(v) - 1) // 2 for v in data.groups.values())
    print(f"simulate: {len(data.groups)} bursts, {n_pairs} candidate pairs, answer noise temp={args.temp} "
          f"random-flip={args.flip:.0%}, batch={args.batch}, seeds={args.seeds}, model={args.model}")
    prior, _ = data.prior_scores()
    curves = {"active": [], "random": []}
    prior_acc = []
    for sd in range(args.seed, args.seed + args.seeds):
        util = _synthetic_user(data, sd)
        prior_acc.append(pick_agreement(data, prior, util))
        for mode in curves:
            curves[mode].append(_sim_run(data, util, mode, args, sd))
        print(f"  seed {sd}: prior {prior_acc[-1]:.1%} | active@{curves['active'][-1][-1][0]} "
              f"{curves['active'][-1][-1][1]:.1%} | random {curves['random'][-1][-1][1]:.1%}", flush=True)
    print(f"simulate: unlabelled prior picks the synthetic user's choice in {np.mean(prior_acc):.1%} of bursts")
    print(f"  {'n':>5}{'active':>16}{'random':>16}   (burst-pick accuracy, mean +- sd over seeds)")
    summary = {}
    for mode, cs in curves.items():
        L = min(len(c) for c in cs)
        ns = [c[k][0] for k in range(L) for c in cs[:1]]
        acc = np.array([[c[k][1] for k in range(L)] for c in cs])
        summary[mode] = (ns, acc.mean(0), acc.std(0))
    ns = summary["active"][0]
    for k, n in enumerate(ns):
        cells = []
        for mode in ("active", "random"):
            mns, mu, sdv = summary[mode]
            cells.append(f"{mu[k]:>9.1%} +-{sdv[k]:4.1%}" if k < len(mns) else " " * 16)
        print(f"  {n:>5}" + "".join(f"{c:>16}" for c in cells))
    for mode in ("active", "random"):
        mns, mu, _ = summary[mode]
        final = mu[-1]
        n_ok = next((n for n, a in zip(mns, mu) if a >= final - 0.02), None)
        print(f"simulate: {mode}: reaches within 2 pts of its {mns[-1]}-label accuracy ({final:.1%}) by n={n_ok}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Active-learning ranker for rawscreener")
    ap.add_argument("--cache", default=rs.DEFAULT_CACHE)
    ap.add_argument("--shoot", default=None, help="restrict to one shoot folder")
    ap.add_argument("--weak", default=None, help="weak_labels.json from tools/weak_labels.py")
    ap.add_argument("--model", choices=["auto", "linear", "gbm"], default="auto",
                    help=f"pairwise model; auto = linear below {GBM_MIN_PAIRS} labelled pairs, then GBM")
    ap.add_argument("--explore", type=float, default=0.5,
                    help="share of each batch drawn at random for the first 100 decisions "
                         "(then 0.1); fixes the cold start of pure uncertainty sampling")
    ap.add_argument("--weak-scale", type=float, default=0.5,
                    help="multiplier on weak-label weights in training (0 = use them for evaluation only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prior", help="show the unlabelled fused score and component agreement")
    for name in ("select", "label"):
        p = sub.add_parser(name)
        p.add_argument("--batch", type=int, default=40)
        p.add_argument("--per-burst", type=int, default=2)
        p.add_argument("--show", type=int, default=15)
        if name == "label":
            p.add_argument("--port", type=int, default=8765)
            p.add_argument("--host", default="127.0.0.1",
                           help="bind address; 0.0.0.0 serves the page to the LAN (no authentication)")
            p.add_argument("--rounds", type=int, default=1, help="batches in a row (refit between)")
            p.add_argument("--test", type=int, default=0,
                           help="serve N uniformly random pairs as the fixed test set instead")
    sub.add_parser("fit", help="fit on decisions + weak labels, write learned scores")
    sub.add_parser("curve", help="learning curve over the user's decisions")
    p = sub.add_parser("simulate", help="synthetic-user run to size the label budget")
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--per-burst", type=int, default=2)
    p.add_argument("--max-labels", type=int, default=400)
    p.add_argument("--temp", type=float, default=0.5, help="answer noise (logistic temperature)")
    p.add_argument("--flip", type=float, default=0.10, help="fraction of random answers")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=5, help="synthetic users to average over")
    a = ap.parse_args(argv)

    con, db = open_index(a.cache)
    data = Data(con, a.shoot)
    if not len(data.groups):
        sys.exit("no bursts with >= 2 frames in the index (run rawscreener `run` first)")
    if a.cmd == "prior":
        cmd_prior(con, data, a.weak)
    elif a.cmd == "select":
        cmd_select(con, data, a)
    elif a.cmd == "label":
        cmd_label(con, db, data, a)
    elif a.cmd == "fit":
        cmd_fit(con, data, a)
    elif a.cmd == "curve":
        cmd_curve(con, data, a)
    elif a.cmd == "simulate":
        cmd_simulate(con, data, a)
    con.close()


if __name__ == "__main__":
    main()
