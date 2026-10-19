#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Burst viewer with model-assisted ratings -- a browser app over the rawscreener index.

Shows each shoot scene by scene (frames chained by time and look, tools/cull.py) with the
model's rating: single shots are rated 2-5 stars on their own quality; inside near-duplicate
groups the clearly worse frames are marked deletable (1 star, trash badge). You mark your own
picks / rejects / stars; they are stored ONLY in the index (table `marks`). Nothing is written
to image files, sidecars or Lightroom.

    python tools/viewer.py --cache D:\\rawscreen_al [--port 8770] [--host 0.0.0.0]

Keys:  <- -> frame   up/down scene   P pick   X reject   U clear   0-5 your stars
       A accept the model's delete suggestions for this scene (your own marks win)
       Stars and pick are independent (5 on your own reject keeps the reject), except on a frame
       rejected only by A: rating it clears that copied reject -- only X confirms a delete.
       Z zoom 1:1 at centre (or click the image)   C compare with the group's best
       G next scene with a group   F toggle "hide deletable"
       K change the scene's category (portrait -> documentary -> landscape); the shoot is re-culled
Export (buttons): plain lists of file paths -- your picks, or the delete list (your rejects plus
model suggestions you did not override). The viewer never touches Lightroom or the files.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sqlite3
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rawscreener as rs  # noqa: E402
import iccprofiles  # noqa: E402
import personal  # noqa: E402
import qc  # noqa: E402
import cull  # noqa: E402

SCHEMA = """
CREATE TABLE IF NOT EXISTS marks (
  id    INTEGER PRIMARY KEY,   -- photos.id
  pick  INTEGER DEFAULT 0,     -- 1 pick, -1 reject, 0 none
  stars INTEGER,               -- the user's own 0-5 rating (NULL = not rated)
  ts    REAL
);
"""


class Store:
    def __init__(self, cache, display="native"):
        self.display = display
        self.db = os.path.join(cache, "index.sqlite")
        if not os.path.exists(self.db):
            sys.exit(f"no index at {self.db}")
        c = self.con()
        c.executescript(SCHEMA)
        c.executescript(personal.SCHEMA)
        c.executescript(qc.SCHEMA)            # focus / exposure flags (tools/qc.py); empty until it runs
        personal.ensure_marks_source(c)
        if not c.execute("SELECT name FROM sqlite_master WHERE name='cull'").fetchone():
            sys.exit("no cull results in this index; run tools/cull.py --cache ... run first")
        c.close()
        self.lock = threading.Lock()
        self.thumbs = OrderedDict()
        self.halves = OrderedDict()

    def con(self):
        c = sqlite3.connect(self.db, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    # ---- data -------------------------------------------------------------------------
    def shoots(self):
        c = self.con()
        rows = c.execute("""SELECT p.shoot, COUNT(*) n, SUM(k.deletable=1) dele, SUM(k.verdict='choose') ch,
                                   COUNT(DISTINCT k.scene) scenes, SUM(m.pick=1) picks
                              FROM photos p JOIN cull k ON k.id=p.id LEFT JOIN marks m ON m.id=p.id
                             GROUP BY p.shoot ORDER BY p.shoot""").fetchall()
        c.close()
        return [dict(r) for r in rows]

    def bursts(self, shoot):
        c = self.con()
        rows = c.execute("""SELECT p.id, p.base, k.scene AS burst, p.capture_time, p.target_path, p.src_path,
                                   k.verdict, k.reasons, k.grp, k.focus, k.stars, k.suggest,
                                   k.quality, COALESCE(k.deletable,0) deletable, COALESCE(k.category,'uncategorised') category,
                                   COALESCE(m.pick,0) pick, m.stars mystars, m.id IS NOT NULL marked,
                                   ps.score personal, qc.kind qc, qc.reasons qc_why
                              FROM photos p JOIN cull k ON k.id=p.id LEFT JOIN marks m ON m.id=p.id
                              LEFT JOIN personal ps ON ps.id=p.id LEFT JOIN qc ON qc.id=p.id
                             WHERE p.shoot=? ORDER BY p.capture_time, p.base""", (shoot,)).fetchall()
        sub = breakdown(c, shoot, eyes=cull.shoot_opt(c, shoot, "ignore_eyes") != "1")
        c.close()
        out, idx = [], {}
        for r in rows:
            d = dict(r)
            d["sub"] = sub.get(d["id"], {})
            if d["burst"] not in idx:
                idx[d["burst"]] = len(out)
                out.append({"burst": d["burst"], "frames": []})
            out[idx[d["burst"]]]["frames"].append(d)
        return out

    def mark(self, pid, pick=None, stars=None, clear_stars=False):
        c = self.con()
        if pick == 0 and clear_stars:
            # U = clear: remove the row, so the model's suggestion (if any) applies again
            c.execute("DELETE FROM marks WHERE id=?", (pid,))
            c.commit()
            c.close()
            return {"id": pid, "pick": 0, "mystars": None, "marked": 0}
        # one UPSERT that touches only the columns this request carries: requests run on their
        # own threads, and a read-then-write lets a quick P then 5 lose the pick
        r = c.execute("""INSERT INTO marks(id,pick,stars,ts,source) VALUES(:id,COALESCE(:pick,0),:stars,:ts,'user')
                         ON CONFLICT(id) DO UPDATE SET
                           -- stars alone on an accepted model delete drop that reject: rating a
                           -- frame must not confirm a delete the user never chose (X does)
                           pick = CASE WHEN :pick IS NOT NULL THEN :pick
                                       WHEN marks.source = 'accept' THEN 0 ELSE marks.pick END,
                           stars = CASE WHEN :clr THEN NULL ELSE COALESCE(:stars, marks.stars) END,
                           ts = excluded.ts, source = 'user'
                         RETURNING pick, stars""",
                      {"id": pid, "pick": pick, "stars": None if clear_stars else stars,
                       "clr": int(bool(clear_stars)), "ts": time.time()}).fetchone()
        c.commit()
        c.close()
        return {"id": pid, "pick": r["pick"], "mystars": r["stars"], "marked": 1}

    def accept_deletes(self, scene):
        """Copy the model's delete suggestions of one scene into the user's marks, without
        touching frames the user has already marked."""
        c = self.con()
        ids = [r[0] for r in c.execute("""SELECT k.id FROM cull k LEFT JOIN marks m ON m.id=k.id
                                          WHERE k.scene=? AND k.deletable=1 AND m.id IS NULL""", (scene,))]
        now = time.time()
        # source='accept': copied from the model -- never used to train the personal score
        c.executemany("INSERT INTO marks(id,pick,stars,ts,source) VALUES(?,-1,NULL,?,'accept')", [(i, now) for i in ids])
        c.commit()
        c.close()
        return ids

    def set_category(self, scene, cat):
        """User override of one scene's category (category.manual=1, kept by later smoothing);
        then re-run the cull for the shoot so the verdicts follow the new routing."""
        import category
        import cull
        if cat not in category.CATS:
            raise ValueError(cat)
        c = self.con()
        c.executescript(category.SCHEMA)
        rows = c.execute("SELECT k.id, p.shoot FROM cull k JOIN photos p ON p.id=k.id WHERE k.scene=?",
                         (scene,)).fetchall()
        c.executemany("""INSERT INTO category(id, frame_cat, cat, manual) VALUES(?,?,?,1)
                         ON CONFLICT(id) DO UPDATE SET cat=excluded.cat, manual=1""",
                      [(r[0], cat, cat) for r in rows])
        c.commit()
        flags = cull.last_args(c)      # same thresholds as the last cull run, not the defaults
        c.close()
        if rows:
            cull.main(["--cache", os.path.dirname(self.db), "run", "--shoot", rows[0][1]] + flags)
            # 'accept' rows only cache the model's opinion: once the re-cull stops suggesting a
            # frame (e.g. a non-portrait scene keeps only focus rejects), its copied reject goes too
            c = self.con()
            c.execute("""DELETE FROM marks WHERE source='accept'
                          AND id NOT IN (SELECT id FROM cull WHERE deletable=1)""")
            c.commit()
            c.close()
        return len(rows)

    def personal_fit(self):
        import argparse
        c = self.con()
        meta = personal.cmd_fit(c, argparse.Namespace(loop_weight=0.0))
        c.close()
        return meta

    def personal_status(self):
        c = self.con()
        st = personal.status(c)
        n = c.execute("SELECT COUNT(*) FROM marks WHERE COALESCE(source,'user')='user' AND (pick != 0 OR stars IS NOT NULL)").fetchone()[0]
        c.close()
        st["user_marks"] = n
        st["min_pairs"] = personal.MIN_PAIRS
        return st

    def export(self, shoot, kind="picks"):
        """File paths for kind = picks | rejects | stars4 (your rating >= 4) | delete | qc.
        qc = frames tools/qc.py flagged for focus or exposure, with the kind and the reason.
        picks/rejects/stars4 list the catalog identity (the DNG when an ARW/DNG twin exists);
        the delete list names BOTH files of a twin -- deleting only the DNG would leave the ARW."""
        cond = {"picks": "m.pick = 1", "rejects": "m.pick = -1", "stars4": "m.stars >= 4",
                # your rejects + model suggestions you did not override (no mark at all)
                "delete": "(m.pick = -1 OR (m.id IS NULL AND k.deletable = 1))"}.get(kind, "m.pick = 1")
        c = self.con()
        if kind == "qc":
            rows = [f"{k}\t{b}\t{pth}\t{why}" for k, b, pth, why in c.execute(
                """SELECT q.kind, p.base, COALESCE(p.target_path, p.src_path), q.reasons FROM qc q JOIN photos p ON p.id=q.id
                    WHERE p.shoot=? ORDER BY CASE q.kind WHEN 'focus' THEN 0 WHEN 'exposure' THEN 1
                    WHEN 'focus?' THEN 2 ELSE 3 END, p.capture_time""", (shoot,))]
            c.close()
            return rows
        rows = []
        for ident, dng, arw in c.execute(
            f"""SELECT COALESCE(p.target_path, p.src_path), p.dng_path, p.arw_path
                 FROM photos p LEFT JOIN marks m ON m.id = p.id LEFT JOIN cull k ON k.id = p.id
                 WHERE p.shoot = ? AND {cond} ORDER BY p.capture_time, p.base""", (shoot,)):
            rows += [x for x in (dng, arw) if x] if kind == "delete" else [ident]
        c.close()
        return rows

    # ---- images -------------------------------------------------------------------------
    def _native_adobe(self, c, pid):
        """The camera's original Adobe RGB preview, oriented, unconverted (None if unavailable)."""
        import cv2
        row = c.execute("SELECT prev_cache, orient FROM photos WHERE id=?", (pid,)).fetchone()
        if not row or not row[0] or not row[0].endswith("_srgb.jpg"):
            return None
        orig = row[0][:-len("_srgb.jpg")] + ".jpg"
        img = cv2.imread(orig, cv2.IMREAD_COLOR) if os.path.exists(orig) else None
        if img is None:
            return None
        k = rs.ORIENT_ROT.get(int(row[1] or 0))
        if k in (1, -1):
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if k == 1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif k == 2:
            img = cv2.rotate(img, cv2.ROTATE_180)
        return img

    def jpeg(self, pid, width=None):
        """Preview JPEG with an embedded ICC profile so the browser colour-manages it.
        display='native': Adobe RGB previews are sent unconverted, tagged Adobe RGB (full gamut on
        wide-gamut / HDR screens); display='srgb': everything is sent as converted sRGB."""
        import cv2
        key = (pid, width)
        with self.lock:
            if key in self.thumbs:
                self.thumbs.move_to_end(key)
                return self.thumbs[key]
        c = self.con()
        img, icc = None, iccprofiles.srgb_icc()
        cs = c.execute("SELECT prev_cs FROM photos WHERE id=?", (pid,)).fetchone()
        if self.display == "native" and cs and cs[0] == "AdobeRGB":
            img = self._native_adobe(c, pid)
            if img is not None:
                icc = iccprofiles.adobe_rgb_icc()
        if img is None:
            img = rs.load_preview(c, pid)          # sRGB (Adobe RGB previews are cached converted)
        c.close()
        if img is None:
            return None
        if width and img.shape[1] > width:
            img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        data = _encode(img, icc, 88 if width else 92)
        with self.lock:
            self.thumbs[key] = data
            while len(self.thumbs) > 600:
                self.thumbs.popitem(last=False)
        return data

    def zoom(self, pid, fx, fy, size=640):
        """1:1 crop from the rawpy half_size decode (the preview cannot show slight misfocus).
        rawpy renders sRGB by default; the crop is tagged sRGB."""
        import cv2
        import rawpy
        with self.lock:
            arr = self.halves.get(pid)
            if arr is not None:
                self.halves.move_to_end(pid)
        if arr is None:
            c = self.con()
            src = c.execute("SELECT src_path FROM photos WHERE id=?", (pid,)).fetchone()[0]
            c.close()
            with rawpy.imread(src) as raw:
                rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8,
                                      output_color=rawpy.ColorSpace.sRGB)
            arr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            with self.lock:
                self.halves[pid] = arr
                while len(self.halves) > 6:
                    self.halves.popitem(last=False)
        h, w = arr.shape[:2]
        cx, cy = int(fx * w), int(fy * h)
        x0 = min(max(0, cx - size // 2), max(0, w - size))
        y0 = min(max(0, cy - size // 2), max(0, h - size))
        return _encode(arr[y0:y0 + size, x0:x0 + size], iccprofiles.srgb_icc(), 94)


COLORTEST = """<!doctype html><html><head><meta charset="utf-8"><title>colour test</title>
<style>body{background:#202020;color:#ddd;font:14px system-ui;padding:20px}img{width:600px;display:block;margin:6px 0 18px}</style></head><body>
<h3>Colour-management check (Windows display profile)</h3>
<p>Same patches, three encodings. Patch rows: neutral greys, skin/sky/foliage tones (inside sRGB),
then very saturated Adobe RGB colours (outside sRGB).</p>
<p><b>1. Adobe RGB pixels, tagged Adobe RGB</b> (what the viewer sends in native mode)</p><img src="/colortest/adobe">
<p><b>2. Converted to sRGB, tagged sRGB</b></p><img src="/colortest/srgb">
<p><b>3. Adobe RGB pixels, untagged</b> (what the viewer sent before)</p><img src="/colortest/untagged">
<p>Correct: 1 and 2 match on the first two rows; 3 looks duller. On a wide-gamut / HDR display the
last row of 1 is more saturated than in 2 (sRGB clips it). If 1 and 3 look identical, the browser
is not colour-managing - check chrome://flags "Force color profile" is Default and that Windows has
a profile assigned to the monitor.</p></body></html>"""


def colortest_image(kind):
    import numpy as np
    rows = [
        [(i * 255 // 5,) * 3 for i in range(6)],                                   # neutrals
        [(205, 150, 125), (225, 185, 165), (120, 160, 210), (90, 140, 200), (80, 130, 70), (150, 170, 90)],
        [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255), (255, 0, 255), (40, 220, 90)],  # saturated
    ]
    tile = 100
    img = np.zeros((tile * len(rows), tile * 6, 3), np.uint8)
    for r, row in enumerate(rows):
        for c, rgb in enumerate(row):
            img[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = rgb
    bgr = img[..., ::-1].copy()                    # these values are Adobe RGB
    if kind == "srgb":
        return _encode(rs.adobergb_to_srgb(bgr), iccprofiles.srgb_icc(), 95)
    if kind == "untagged":
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "PNG")
        return buf.getvalue()
    return _encode(bgr, iccprofiles.adobe_rgb_icc(), 95)


def _pct(vals):
    """{id: value} -> {id: 0..100 percentile within the given set} (None values skipped)."""
    items = [(i, v) for i, v in vals.items() if v is not None]
    if len(items) < 2:
        return {i: 50 for i, _ in items}
    items.sort(key=lambda t: t[1])
    n = len(items) - 1
    return {i: round(100 * k / n) for k, (i, _) in enumerate(items)}


def breakdown(c, shoot, eyes=True):
    """Display-only sub-scores (0-100) per frame; they do NOT change the stars. Measured against
    the user's random test pairs, none of them beats the main score on its own (aesthetic and
    portrait measures were at chance) -- they explain a rating, they do not improve it."""
    import math
    rows = c.execute("""SELECT p.id, f.topiq_nr, f.musiq, p.iqa_prev, p.aes_prev, f.lapvar_half_tile_max,
                               f.lapvar_face, f.clip_hi_half, f.mean_half, f.face_max_px, f.lm_fit,
                               f.blink, f.gaze_offcenter
                          FROM photos p LEFT JOIN features f ON f.id=p.id WHERE p.shoot=?""", (shoot,)).fetchall()
    col = lambda k: {r["id"]: r[k] for r in rows}
    tq, mq, ni, la = _pct(col("topiq_nr")), _pct(col("musiq")), _pct(col("iqa_prev")), _pct(col("aes_prev"))
    sh, fs = _pct(col("lapvar_half_tile_max")), _pct(col("lapvar_face"))
    means = sorted(r["mean_half"] for r in rows if r["mean_half"])
    med = means[len(means) // 2] if means else None
    out = {}
    for r in rows:
        i, d = r["id"], {}
        if i in tq and i in mq:
            d["technical"] = round((tq[i] + mq[i]) / 2)
        if i in ni and i in la:
            d["aesthetic"] = round((ni[i] + la[i]) / 2)
        if i in sh:
            d["sharpness"] = sh[i]
        if i in fs:
            d["face sharpness"] = fs[i]
        if r["clip_hi_half"] is not None and r["mean_half"] and med:
            stops = abs(math.log2(r["mean_half"] / med))
            d["exposure"] = round(100 * (1 - min(1.0, 3 * r["clip_hi_half"])) * (1 - min(1.0, stops / 2)))
        if eyes and (r["face_max_px"] or 0) >= 250 and r["lm_fit"] == 1:    # off for ignore_eyes shoots
            if r["blink"] is not None:
                d["eyes open"] = round(100 * (1 - min(1.0, r["blink"])))
            if r["gaze_offcenter"] is not None:
                d["gaze to camera"] = round(100 * max(0.0, 1 - r["gaze_offcenter"] / 0.5))
        out[i] = d
    return out


def _encode(bgr, icc, quality):
    """BGR uint8 -> JPEG bytes with the ICC profile embedded (cv2 cannot embed profiles)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(bgr[..., ::-1]).save(buf, "JPEG", quality=quality, icc_profile=icc)
    return buf.getvalue()


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>rawscreener viewer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#161616;color:#ddd;font:13px system-ui,sans-serif;height:100vh;display:flex;flex-direction:column}
#top{display:flex;gap:14px;align-items:center;padding:6px 10px;background:#0e0e0e;border-bottom:1px solid #333}
#top select,#top button,#top label{font:inherit;color:#ddd;background:#222;border:1px solid #444;border-radius:4px;padding:3px 7px}
#main{flex:1;display:flex;min-height:0}
#side{width:250px;overflow-y:auto;border-right:1px solid #333}
.b{padding:5px 8px;border-bottom:1px solid #222;cursor:pointer}.b.cur{background:#2b3a4a}
.b small{color:#999}
#view{flex:1;display:flex;flex-direction:column;min-width:0}
#stage{flex:1;position:relative;display:flex;align-items:center;justify-content:center;min-height:0;background:#111}
#big{max-width:100%;max-height:100%;cursor:crosshair}
#badge{position:absolute;left:10px;top:10px;background:rgba(0,0,0,.65);padding:6px 10px;border-radius:6px;font-size:15px;line-height:1.5}
#zoom{position:absolute;right:10px;top:10px;display:none;gap:6px;background:rgba(0,0,0,.8);padding:6px;border-radius:6px}
#zoom img{width:420px;height:420px;object-fit:cover}#zoom div{font-size:11px;text-align:center}
#strip{height:150px;display:flex;gap:6px;overflow-x:auto;padding:6px;background:#0e0e0e;border-top:1px solid #333}
.t{position:relative;flex:0 0 auto;height:136px;border:3px solid transparent;cursor:pointer}
.t img{height:100%}.t.cur{border-color:#fff}
.t .s{position:absolute;left:3px;bottom:3px;background:rgba(0,0,0,.7);padding:1px 5px;border-radius:3px;font-size:12px}
.t .m{position:absolute;right:3px;top:3px;font-size:16px}
.rej{opacity:.45}.g0{box-shadow:0 -5px 0 #ffa000 inset}.g1{box-shadow:0 -5px 0 #e040fb inset}.g2{box-shadow:0 -5px 0 #00b8d4 inset}.g3{box-shadow:0 -5px 0 #c6c600 inset}
#help{color:#888}
.bd{display:grid;grid-template-columns:auto 90px 28px;gap:1px 6px;font-size:12px;margin-top:6px;align-items:center}
.bd .bar{height:7px;background:#333;border-radius:3px;overflow:hidden}.bd .bar i{display:block;height:100%;background:#8ab}
.star{color:#ffd54f}.mine{color:#80cbc4}
</style></head><body>
<div id="top"><b>rawscreener viewer</b><select id="shoot"></select>
<select id="cat"><option value="">all categories</option><option value="portrait">portraits (full cull)</option>
<option value="documentary">documentary / street (focus only)</option><option value="landscape">landscape (focus only)</option></select>
<label><input type="checkbox" id="hiderej"> hide deletable</label>
<label><input type="checkbox" id="onlygrp"> groups only</label>
<label><input type="checkbox" id="onlyqc"> focus / exposure flags only</label>
<button id="exp">export picks</button><button id="expd">export delete list</button><button id="expq">export focus/exposure list</button><button id="pfit">train personal score</button><span id="pstat" style="color:#999"></span><span id="stat"></span>
<a href="/colortest" target="_blank" style="color:#8ab">colour test</a> <span id="help">&larr;&rarr; frame &uarr;&darr; scene &middot; P pick X reject U clear 0-5 stars &middot; A accept model deletes &middot; Z/click zoom C compare G next group F filter K category</span></div>
<div id="main"><div id="side"></div><div id="view">
<div id="stage"><img id="big"><div id="badge"></div><div id="zoom"><div><img id="z1"><div id="z1t"></div></div><div><img id="z2"><div id="z2t"></div></div></div></div>
<div id="strip"></div></div></div>
<script>
let shoots=[],bursts=[],bi=0,fi=0,zoomOn=false,cmpOn=false,zx=.5,zy=.4;
const TW=Math.round(320*Math.min(2,window.devicePixelRatio||1));   // sharp thumbnails on Retina/HiDPI
const $=id=>document.getElementById(id);
function modelLbl(f){if(f.deletable)return '🗑 suggest delete'+(f.reasons?' ('+f.reasons+')':' (clearly worse than its group\'s best)');
 if(f.verdict==='check')return '⚠ check: '+f.reasons;return f.verdict==='choose'?'near-duplicate group':'single shot / unique'}
function stars(n){return n?'★'.repeat(n)+'<span style="opacity:.25">'+'★'.repeat(5-n)+'</span>':''}
// score N/100 = own quality (shoot percentile of topiq_nr + musiq) x 100
function score(f){return f.quality==null?'':Math.round(f.quality*100)}
function breakdownHtml(f){const s=f.sub||{};const k=Object.keys(s);if(!k.length)return '';
 return '<div class=bd title="explanation only - does not change the stars">'+k.map(n=>`<span>${n}</span><span class=bar><i style="width:${s[n]}%"></i></span><span>${s[n]}</span>`).join('')+'</div>'}
async function j(u,o){return (await fetch(u,o)).json()}
const QCICON={'focus':'🔍','focus?':'🔍?','exposure':'☀','exposure?':'☀?'};
function visible(b){return b.frames.filter(f=>!($('hiderej').checked&&f.deletable&&f.pick!==1)&&(!$('onlyqc').checked||f.qc))}
const CATICON={portrait:'👤',documentary:'📰',landscape:'🏞',uncategorised:'❔'};
function sceneCat(b){const c={};b.frames.forEach(f=>c[f.category]=(c[f.category]||0)+1);return Object.keys(c).sort((x,y)=>c[y]-c[x])[0]}
function vbursts(){const want=$('cat').value;return bursts.filter(b=>visible(b).length&&(!want||sceneCat(b)===want)&&(!$('onlygrp').checked||b.frames.some(f=>f.verdict==='choose')))}
async function loadShoots(){shoots=await j('/api/shoots');$('shoot').innerHTML=shoots.map(s=>`<option value="${s.shoot}">${s.shoot} (${s.n})</option>`).join('');
 const last=localStorage.getItem('shoot');if(last&&shoots.some(s=>s.shoot===last))$('shoot').value=last;await loadBursts()}
async function loadBursts(){localStorage.setItem('shoot',$('shoot').value);bursts=await j('/api/bursts?shoot='+encodeURIComponent($('shoot').value));bi=0;fi=0;render()}
function cur(){const vb=vbursts();if(!vb.length)return null;bi=Math.max(0,Math.min(bi,vb.length-1));const fr=visible(vb[bi]);fi=Math.max(0,Math.min(fi,fr.length-1));return {vb,b:vb[bi],fr,f:fr[fi]}}
function render(){const c=cur();if(!c){$('side').innerHTML='';$('strip').innerHTML='';$('big').src='';$('badge').innerHTML='nothing to show';return}
 $('side').innerHTML=c.vb.map((b,i)=>{const n=b.frames.length,r=b.frames.filter(f=>f.deletable).length,g=new Set(b.frames.filter(f=>f.grp).map(f=>f.grp)).size,p=b.frames.filter(f=>f.pick===1).length;
  return `<div class="b ${i===bi?'cur':''}" onclick="bi=${i};fi=0;render()">${CATICON[sceneCat(b)]||''} ${b.burst.split('#')[1]||b.burst}<br><small>${n} frame${n>1?'s':''}${g?' · '+g+' group'+(g>1?'s':''):''}${r?' · 🗑'+r:''}${b.frames.some(f=>f.qc)?' · 🔍☀'+b.frames.filter(f=>f.qc).length:''}${p?' · <span class=mine>'+p+' picked</span>':''}</small></div>`}).join('');
 const gid={};c.b.frames.forEach(f=>{if(f.grp&&!(f.grp in gid))gid[f.grp]=Object.keys(gid).length%4});
 $('strip').innerHTML=c.fr.map((f,i)=>`<div class="t ${i===fi?'cur':''} ${f.verdict==='reject'?'rej':''} ${f.grp?'g'+gid[f.grp]:''}" onclick="fi=${i};render()"><img loading="lazy" src="/img/${f.id}?w=${TW}"><span class="s"><span class="star">${stars(f.stars)}</span> ${score(f)}</span><span class="m">${f.qc?'<span title="'+f.qc_why+'">'+QCICON[f.qc]+'</span>':''}${f.pick===1?'✅':f.pick===-1?'❌':f.deletable?'🗑':''}${f.mystars!=null?'<span class=mine>'+f.mystars+'</span>':''}</span></div>`).join('');
 const t=$('strip').children[fi];if(t)t.scrollIntoView({block:'nearest',inline:'center'});
 const f=c.f;$('big').src='/img/'+f.id;
 $('badge').innerHTML=`<b>${f.base}</b> &nbsp; ${fi+1}/${c.fr.length} &nbsp; ${CATICON[f.category]||''} ${f.category}${f.category!=='portrait'?' <small>(only out-of-focus frames are marked)</small>':''}<br><span class=star>model: ${stars(f.stars)}</span> <b>${score(f)}</b>/100${f.personal!=null?' &nbsp; <span class=mine>personal <b>'+f.personal+'</b>/100</span>':''} &nbsp; ${modelLbl(f)}${f.quality!=null?'<br><small>score = own quality vs the rest of this shoot (top '+Math.max(1,Math.round((1-f.quality)*100))+'%)':''}${f.focus!=null&&f.focus<0.999?' · focus vs same-shot best '+f.focus.toFixed(2):''}</small><br><span class=mine>you: ${f.pick===1?'PICK':f.pick===-1?'REJECT':'—'}${f.mystars!=null?' · '+f.mystars+'★':''}</span>${f.qc?'<br><b style="color:'+(f.qc.endsWith('?')?'#ffb74d':'#ff5252')+'">'+QCICON[f.qc]+' '+f.qc_why+'</b>':''}`+breakdownHtml(f);
 $('stat').textContent=`${shoots.find(s=>s.shoot===$('shoot').value)?.n||''} frames · burst ${bi+1}/${c.vb.length}`;
 if(zoomOn)showZoom()}
function suggestionOf(c){if(!c.f.grp)return null;return c.b.frames.filter(x=>x.grp===c.f.grp).sort((a,b)=>((b.suggest??-9)-(a.suggest??-9)))[0]}
function showZoom(){const c=cur();if(!c)return;$('zoom').style.display='flex';$('z1').src=`/zoom/${c.f.id}?x=${zx}&y=${zy}`;$('z1t').textContent=c.f.base+' 1:1';
 const s=cmpOn?suggestionOf(c):null;if(s&&s.id!==c.f.id){$('z2').parentElement.style.display='';$('z2').src=`/zoom/${s.id}?x=${zx}&y=${zy}`;$('z2t').textContent=s.base+' (group best)'}else{$('z2').parentElement.style.display='none'}}
function hideZoom(){zoomOn=false;cmpOn=false;$('zoom').style.display='none'}
async function mark(body){const c=cur();if(!c)return;const r=await j('/api/mark',{method:'POST',body:JSON.stringify(Object.assign({id:c.f.id},body))});Object.assign(c.f,r);render()}
$('big').addEventListener('click',e=>{const r=e.target.getBoundingClientRect();zx=(e.clientX-r.left)/r.width;zy=(e.clientY-r.top)/r.height;zoomOn=true;showZoom()});
// browser shortcuts (Ctrl+A select all, Ctrl+C, Alt+arrows...) must not mark or accept anything
document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT'||e.ctrlKey||e.metaKey||e.altKey)return;const c=cur();if(!c)return;const k=e.key;
 if(k==='ArrowRight'){fi=Math.min(fi+1,c.fr.length-1)}else if(k==='ArrowLeft'){fi=Math.max(fi-1,0)}
 else if(k==='ArrowDown'){bi=Math.min(bi+1,c.vb.length-1);fi=0}else if(k==='ArrowUp'){bi=Math.max(bi-1,0);fi=0}
 else if(k==='p'||k==='P'){mark({pick:1});return}else if(k==='x'||k==='X'){mark({pick:-1});return}
 else if(k==='u'||k==='U'){mark({pick:0,clear_stars:true});return}else if(/^[0-5]$/.test(k)){mark({stars:+k});return}
 else if(k==='z'||k==='Z'){if(zoomOn)hideZoom();else{zx=.5;zy=.4;zoomOn=true;showZoom()}return}
 else if(k==='c'||k==='C'){cmpOn=!cmpOn;zoomOn=true;showZoom();return}
 else if(k==='a'||k==='A'){fetch('/api/accept',{method:'POST',body:JSON.stringify({scene:c.b.burst})}).then(r=>r.json()).then(r=>{c.b.frames.forEach(f=>{if(r.marked.includes(f.id))f.pick=-1});render()});return}
 else if(k==='g'||k==='G'){for(let i=bi+1;i<c.vb.length;i++){if(c.vb[i].frames.some(f=>f.verdict==='choose')){bi=i;fi=0;break}}}
 else if(k==='f'||k==='F'){$('hiderej').checked=!$('hiderej').checked}
 else if(k==='k'||k==='K'){const order=['portrait','documentary','landscape'];const nc=order[(order.indexOf(sceneCat(c.b))+1)%3];const keep=c.b.burst;
  $('badge').innerHTML+=' <b>re-culling as '+nc+'…</b>';
  j('/api/category',{method:'POST',body:JSON.stringify({scene:keep,cat:nc})}).then(async()=>{const sb=bi;bursts=await j('/api/bursts?shoot='+encodeURIComponent($('shoot').value));
   const vb=vbursts();const ni=vb.findIndex(b=>b.burst===keep);bi=ni>=0?ni:Math.min(sb,vb.length-1);fi=0;render()});return}
 else if(k==='Escape'){hideZoom();return}else return;
 e.preventDefault();render()});
$('shoot').onchange=loadBursts;$('cat').onchange=()=>{bi=0;fi=0;render()};$('hiderej').onchange=()=>{fi=0;render()};$('onlygrp').onchange=()=>{bi=0;fi=0;render()};
$('exp').onclick=()=>window.open('/api/export?shoot='+encodeURIComponent($('shoot').value)+'&kind=picks');
$('expq').onclick=()=>window.open('/api/export?shoot='+encodeURIComponent($('shoot').value)+'&kind=qc');
$('onlyqc').onchange=()=>{bi=0;fi=0;render()};
$('expd').onclick=()=>window.open('/api/export?shoot='+encodeURIComponent($('shoot').value)+'&kind=delete');
async function pstatus(){const s=await j('/api/personal');
 $('pstat').textContent=s.active?`personal score ON (test ${Math.round(s.test_acc*100)}% vs model ${Math.round(s.baseline_acc*100)}%)`:
  `personal score off: ${s.reason||'not trained yet'} · your marks ${s.user_marks}`}
$('pfit').onclick=async()=>{$('pstat').textContent='training…';await j('/api/personal/fit',{method:'POST',body:'{}'});await pstatus();await loadBursts()};
loadShoots();pstatus();
</script></body></html>"""


def serve(store: Store, host, port):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store" if "json" in ctype or "html" in ctype else "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/":
                    return self.send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                if u.path == "/api/personal":
                    return self.send(200, json.dumps(store.personal_status()).encode(), "application/json")
                if u.path == "/api/shoots":
                    return self.send(200, json.dumps(store.shoots()).encode(), "application/json")
                if u.path == "/api/bursts":
                    return self.send(200, json.dumps(store.bursts(q["shoot"][0])).encode(), "application/json")
                if u.path == "/api/export":
                    rows = store.export(q["shoot"][0], q.get("kind", ["picks"])[0])
                    return self.send(200, ("\n".join(rows) + "\n").encode("utf-8"), "text/plain; charset=utf-8")
                if u.path == "/colortest":
                    return self.send(200, COLORTEST.encode("utf-8"), "text/html; charset=utf-8")
                if u.path.startswith("/colortest/"):
                    kind = u.path.rsplit("/", 1)[1]
                    return self.send(200, colortest_image(kind), "image/png" if kind == "untagged" else "image/jpeg")
                if u.path.startswith("/img/"):
                    w = int(q["w"][0]) if "w" in q else None
                    b = store.jpeg(int(u.path[5:]), w)
                    return self.send(200 if b else 404, b or b"", "image/jpeg")
                if u.path.startswith("/zoom/"):
                    b = store.zoom(int(u.path[6:]), float(q["x"][0]), float(q["y"][0]))
                    return self.send(200 if b else 404, b or b"", "image/jpeg")
            except Exception as e:
                return self.send(500, f"{type(e).__name__}: {e}".encode(), "text/plain")
            self.send(404, b"", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/personal/fit":
                return self.send(200, json.dumps(store.personal_fit()).encode(), "application/json")
            if self.path == "/api/accept":
                ids = store.accept_deletes(body["scene"])
                return self.send(200, json.dumps({"marked": ids}).encode(), "application/json")
            if self.path == "/api/category":
                n = store.set_category(body["scene"], body["cat"])
                return self.send(200, json.dumps({"n": n}).encode(), "application/json")
            if self.path == "/api/mark":
                r = store.mark(int(body["id"]), body.get("pick"), body.get("stars"), bool(body.get("clear_stars")))
                return self.send(200, json.dumps(r).encode(), "application/json")
            self.send(404, b"", "text/plain")

    httpd = ThreadingHTTPServer((host, port), H)
    shown = host if host not in ("0.0.0.0", "") else "<this machine's IP>"
    print(f"viewer: http://{shown}:{port}/   (Ctrl-C to stop; your marks are saved in the index only)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("viewer: stopped")


def main(argv=None):
    ap = argparse.ArgumentParser(description="burst viewer with model-assisted ratings")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve the LAN (no authentication)")
    ap.add_argument("--display", choices=["native", "srgb"], default="native",
                    help="native: Adobe RGB previews sent unconverted with an Adobe RGB profile (best on "
                         "wide-gamut/HDR screens); srgb: everything converted to sRGB")
    a = ap.parse_args(argv)
    serve(Store(a.cache, a.display), a.host, a.port)


if __name__ == "__main__":
    main()
