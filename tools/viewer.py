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
       Z zoom 1:1 at centre (or click the image)   C compare with the group's best
       G next scene with a group   F toggle "hide deletable"
Export (buttons): plain lists of file paths -- your picks, or the delete list (your rejects plus
model suggestions you did not override). The viewer never touches Lightroom or the files.
"""
from __future__ import annotations

import argparse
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

SCHEMA = """
CREATE TABLE IF NOT EXISTS marks (
  id    INTEGER PRIMARY KEY,   -- photos.id
  pick  INTEGER DEFAULT 0,     -- 1 pick, -1 reject, 0 none
  stars INTEGER,               -- the user's own 0-5 rating (NULL = not rated)
  ts    REAL
);
"""


class Store:
    def __init__(self, cache):
        self.db = os.path.join(cache, "index.sqlite")
        if not os.path.exists(self.db):
            sys.exit(f"no index at {self.db}")
        c = self.con()
        c.executescript(SCHEMA)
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
                                   k.quality, COALESCE(k.deletable,0) deletable,
                                   COALESCE(m.pick,0) pick, m.stars mystars, m.id IS NOT NULL marked
                              FROM photos p JOIN cull k ON k.id=p.id LEFT JOIN marks m ON m.id=p.id
                             WHERE p.shoot=? ORDER BY p.capture_time, p.base""", (shoot,)).fetchall()
        c.close()
        out, idx = [], {}
        for r in rows:
            d = dict(r)
            if d["burst"] not in idx:
                idx[d["burst"]] = len(out)
                out.append({"burst": d["burst"], "frames": []})
            out[idx[d["burst"]]]["frames"].append(d)
        return out

    def mark(self, pid, pick=None, stars=None, clear_stars=False):
        c = self.con()
        cur = c.execute("SELECT pick, stars FROM marks WHERE id=?", (pid,)).fetchone()
        p0, s0 = (cur["pick"], cur["stars"]) if cur else (0, None)
        p1 = p0 if pick is None else pick
        s1 = None if clear_stars else (s0 if stars is None else stars)
        c.execute("INSERT OR REPLACE INTO marks(id,pick,stars,ts) VALUES(?,?,?,?)", (pid, p1, s1, time.time()))
        c.commit()
        c.close()
        return {"id": pid, "pick": p1, "mystars": s1}

    def accept_deletes(self, scene):
        """Copy the model's delete suggestions of one scene into the user's marks, without
        touching frames the user has already marked."""
        c = self.con()
        ids = [r[0] for r in c.execute("""SELECT k.id FROM cull k LEFT JOIN marks m ON m.id=k.id
                                          WHERE k.scene=? AND k.deletable=1 AND m.id IS NULL""", (scene,))]
        now = time.time()
        c.executemany("INSERT INTO marks(id,pick,stars,ts) VALUES(?,-1,NULL,?)", [(i, now) for i in ids])
        c.commit()
        c.close()
        return ids

    def export(self, shoot, kind="picks"):
        """File paths (the catalog identity: the DNG when an ARW/DNG twin exists) for
        kind = picks | rejects | stars4 (your rating >= 4)."""
        cond = {"picks": "m.pick = 1", "rejects": "m.pick = -1", "stars4": "m.stars >= 4",
                # your rejects + model suggestions you did not override (no mark at all)
                "delete": "(m.pick = -1 OR (m.id IS NULL AND k.deletable = 1))"}.get(kind, "m.pick = 1")
        c = self.con()
        rows = [r[0] for r in c.execute(
            f"""SELECT COALESCE(p.target_path, p.src_path) FROM photos p LEFT JOIN marks m ON m.id = p.id
                 LEFT JOIN cull k ON k.id = p.id
                 WHERE p.shoot = ? AND {cond} ORDER BY p.capture_time, p.base""", (shoot,))]
        c.close()
        return rows

    # ---- images -------------------------------------------------------------------------
    def jpeg(self, pid, width=None):
        import cv2
        key = (pid, width)
        with self.lock:
            if key in self.thumbs:
                self.thumbs.move_to_end(key)
                return self.thumbs[key]
        c = self.con()
        img = rs.load_preview(c, pid)
        c.close()
        if img is None:
            return None
        if width and img.shape[1] > width:
            img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88 if width else 92])
        data = buf.tobytes() if ok else None
        with self.lock:
            self.thumbs[key] = data
            while len(self.thumbs) > 600:
                self.thumbs.popitem(last=False)
        return data

    def zoom(self, pid, fx, fy, size=640):
        """1:1 crop from the rawpy half_size decode (the preview cannot show slight misfocus)."""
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
                rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
            arr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            with self.lock:
                self.halves[pid] = arr
                while len(self.halves) > 6:
                    self.halves.popitem(last=False)
        h, w = arr.shape[:2]
        cx, cy = int(fx * w), int(fy * h)
        x0 = min(max(0, cx - size // 2), max(0, w - size))
        y0 = min(max(0, cy - size // 2), max(0, h - size))
        ok, buf = cv2.imencode(".jpg", arr[y0:y0 + size, x0:x0 + size], [cv2.IMWRITE_JPEG_QUALITY, 94])
        return buf.tobytes() if ok else None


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
.star{color:#ffd54f}.mine{color:#80cbc4}
</style></head><body>
<div id="top"><b>rawscreener viewer</b><select id="shoot"></select>
<label><input type="checkbox" id="hiderej"> hide deletable</label>
<label><input type="checkbox" id="onlygrp"> groups only</label>
<button id="exp">export picks</button><button id="expd">export delete list</button><span id="stat"></span>
<span id="help">&larr;&rarr; frame &uarr;&darr; scene &middot; P pick X reject U clear 0-5 stars &middot; A accept model deletes &middot; Z/click zoom C compare G next group F filter</span></div>
<div id="main"><div id="side"></div><div id="view">
<div id="stage"><img id="big"><div id="badge"></div><div id="zoom"><div><img id="z1"><div id="z1t"></div></div><div><img id="z2"><div id="z2t"></div></div></div></div>
<div id="strip"></div></div></div>
<script>
let shoots=[],bursts=[],bi=0,fi=0,zoomOn=false,cmpOn=false,zx=.5,zy=.4;
const $=id=>document.getElementById(id);
function modelLbl(f){if(f.deletable)return '🗑 suggest delete'+(f.reasons?' ('+f.reasons+')':' (clearly worse than its group\'s best)');
 if(f.verdict==='check')return '⚠ check: '+f.reasons;return f.verdict==='choose'?'near-duplicate group':'single shot / unique'}
function stars(n){return n?'★'.repeat(n):''}
async function j(u,o){return (await fetch(u,o)).json()}
function visible(b){return b.frames.filter(f=>!($('hiderej').checked&&f.deletable&&f.pick!==1))}
function vbursts(){return bursts.filter(b=>visible(b).length&&(!$('onlygrp').checked||b.frames.some(f=>f.verdict==='choose')))}
async function loadShoots(){shoots=await j('/api/shoots');$('shoot').innerHTML=shoots.map(s=>`<option value="${s.shoot}">${s.shoot} (${s.n})</option>`).join('');
 const last=localStorage.getItem('shoot');if(last&&shoots.some(s=>s.shoot===last))$('shoot').value=last;await loadBursts()}
async function loadBursts(){localStorage.setItem('shoot',$('shoot').value);bursts=await j('/api/bursts?shoot='+encodeURIComponent($('shoot').value));bi=0;fi=0;render()}
function cur(){const vb=vbursts();if(!vb.length)return null;bi=Math.max(0,Math.min(bi,vb.length-1));const fr=visible(vb[bi]);fi=Math.max(0,Math.min(fi,fr.length-1));return {vb,b:vb[bi],fr,f:fr[fi]}}
function render(){const c=cur();if(!c){$('side').innerHTML='';$('strip').innerHTML='';$('big').src='';$('badge').innerHTML='nothing to show';return}
 $('side').innerHTML=c.vb.map((b,i)=>{const n=b.frames.length,r=b.frames.filter(f=>f.deletable).length,g=new Set(b.frames.filter(f=>f.grp).map(f=>f.grp)).size,p=b.frames.filter(f=>f.pick===1).length;
  return `<div class="b ${i===bi?'cur':''}" onclick="bi=${i};fi=0;render()">${b.burst.split('#')[1]||b.burst}<br><small>${n} frame${n>1?'s':''}${g?' · '+g+' group'+(g>1?'s':''):''}${r?' · 🗑'+r:''}${p?' · <span class=mine>'+p+' picked</span>':''}</small></div>`}).join('');
 const gid={};c.b.frames.forEach(f=>{if(f.grp&&!(f.grp in gid))gid[f.grp]=Object.keys(gid).length%4});
 $('strip').innerHTML=c.fr.map((f,i)=>`<div class="t ${i===fi?'cur':''} ${f.verdict==='reject'?'rej':''} ${f.grp?'g'+gid[f.grp]:''}" onclick="fi=${i};render()"><img loading="lazy" src="/img/${f.id}?w=320"><span class="s star">${stars(f.stars)}</span><span class="m">${f.pick===1?'✅':f.pick===-1?'❌':f.deletable?'🗑':''}${f.mystars!=null?'<span class=mine>'+f.mystars+'</span>':''}</span></div>`).join('');
 const t=$('strip').children[fi];if(t)t.scrollIntoView({block:'nearest',inline:'center'});
 const f=c.f;$('big').src='/img/'+f.id;
 $('badge').innerHTML=`<b>${f.base}</b> &nbsp; ${fi+1}/${c.fr.length}<br><span class=star>model: ${stars(f.stars)}</span> ${modelLbl(f)}${f.quality!=null?'<br><small>own quality: top '+Math.max(1,Math.round((1-f.quality)*100))+'% of the shoot':''}${f.focus!=null&&f.focus<0.999?' · focus vs same-shot best '+f.focus.toFixed(2):''}</small><br><span class=mine>you: ${f.pick===1?'PICK':f.pick===-1?'REJECT':'—'}${f.mystars!=null?' · '+f.mystars+'★':''}</span>`;
 $('stat').textContent=`${shoots.find(s=>s.shoot===$('shoot').value)?.n||''} frames · burst ${bi+1}/${c.vb.length}`;
 if(zoomOn)showZoom()}
function suggestionOf(c){if(!c.f.grp)return null;return c.b.frames.filter(x=>x.grp===c.f.grp).sort((a,b)=>((b.suggest??-9)-(a.suggest??-9)))[0]}
function showZoom(){const c=cur();if(!c)return;$('zoom').style.display='flex';$('z1').src=`/zoom/${c.f.id}?x=${zx}&y=${zy}`;$('z1t').textContent=c.f.base+' 1:1';
 const s=cmpOn?suggestionOf(c):null;if(s&&s.id!==c.f.id){$('z2').parentElement.style.display='';$('z2').src=`/zoom/${s.id}?x=${zx}&y=${zy}`;$('z2t').textContent=s.base+' (group best)'}else{$('z2').parentElement.style.display='none'}}
function hideZoom(){zoomOn=false;cmpOn=false;$('zoom').style.display='none'}
async function mark(body){const c=cur();if(!c)return;const r=await j('/api/mark',{method:'POST',body:JSON.stringify(Object.assign({id:c.f.id},body))});Object.assign(c.f,r);render()}
$('big').addEventListener('click',e=>{const r=e.target.getBoundingClientRect();zx=(e.clientX-r.left)/r.width;zy=(e.clientY-r.top)/r.height;zoomOn=true;showZoom()});
document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;const c=cur();if(!c)return;const k=e.key;
 if(k==='ArrowRight'){fi=Math.min(fi+1,c.fr.length-1)}else if(k==='ArrowLeft'){fi=Math.max(fi-1,0)}
 else if(k==='ArrowDown'){bi=Math.min(bi+1,c.vb.length-1);fi=0}else if(k==='ArrowUp'){bi=Math.max(bi-1,0);fi=0}
 else if(k==='p'||k==='P'){mark({pick:1});return}else if(k==='x'||k==='X'){mark({pick:-1});return}
 else if(k==='u'||k==='U'){mark({pick:0,clear_stars:true});return}else if(/^[0-5]$/.test(k)){mark({stars:+k});return}
 else if(k==='z'||k==='Z'){if(zoomOn)hideZoom();else{zx=.5;zy=.4;zoomOn=true;showZoom()}return}
 else if(k==='c'||k==='C'){cmpOn=!cmpOn;zoomOn=true;showZoom();return}
 else if(k==='a'||k==='A'){fetch('/api/accept',{method:'POST',body:JSON.stringify({scene:c.b.burst})}).then(r=>r.json()).then(r=>{c.b.frames.forEach(f=>{if(r.marked.includes(f.id))f.pick=-1});render()});return}
 else if(k==='g'||k==='G'){for(let i=bi+1;i<c.vb.length;i++){if(c.vb[i].frames.some(f=>f.verdict==='choose')){bi=i;fi=0;break}}}
 else if(k==='f'||k==='F'){$('hiderej').checked=!$('hiderej').checked}
 else if(k==='Escape'){hideZoom();return}else return;
 e.preventDefault();render()});
$('shoot').onchange=loadBursts;$('hiderej').onchange=()=>{fi=0;render()};$('onlygrp').onchange=()=>{bi=0;fi=0;render()};
$('exp').onclick=()=>window.open('/api/export?shoot='+encodeURIComponent($('shoot').value)+'&kind=picks');
$('expd').onclick=()=>window.open('/api/export?shoot='+encodeURIComponent($('shoot').value)+'&kind=delete');
loadShoots();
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
                if u.path == "/api/shoots":
                    return self.send(200, json.dumps(store.shoots()).encode(), "application/json")
                if u.path == "/api/bursts":
                    return self.send(200, json.dumps(store.bursts(q["shoot"][0])).encode(), "application/json")
                if u.path == "/api/export":
                    rows = store.export(q["shoot"][0], q.get("kind", ["picks"])[0])
                    return self.send(200, ("\n".join(rows) + "\n").encode("utf-8"), "text/plain; charset=utf-8")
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
            if self.path == "/api/accept":
                ids = store.accept_deletes(body["scene"])
                return self.send(200, json.dumps({"marked": ids}).encode(), "application/json")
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
    a = ap.parse_args(argv)
    serve(Store(a.cache), a.host, a.port)


if __name__ == "__main__":
    main()
