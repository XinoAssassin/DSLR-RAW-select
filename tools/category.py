#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Photo category: portrait / documentary (incl. street, stage, events, group photos) / landscape.

The category decides how tools/cull.py treats a frame (user, 2026-10-14):
  portrait            full cull -- near-duplicate groups, suggested deletes, stars
  documentary,
  landscape           only mark the bad ones: out of focus

Method: CLIP ViT-B/16 zero-shot on the (sRGB) preview, best-matching prompt per category, then
the majority category of each cull scene (one odd frame does not split a sequence).
On CUDA the previews are decoded with nvJPEG (rawscreener.gpu_previews) and CLIP's image
processor -- torchvision-based in transformers 5 -- runs on the GPU tensors: 5.4 -> 0.2 ms of
preprocessing per image, same operations as on PIL input; only the JPEG decoder differs (nvJPEG vs
libjpeg-turbo, 0.19 levels on average).
Measured on 60 hand-labelled 2025 frames: CLIP 56/60 (93%); a person-box rule (dominant person =
portrait) 51/60 (85%) -- it called stage talks and group photos "portrait". Stored in table
`category`; it is a routing label, not a ranking feature.

    python tools/category.py --cache D:\\rawscreen_al run
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rawscreener as rs  # noqa: E402

MODEL = "openai/clip-vit-base-patch16"
PROMPTS = {
    "portrait": ["a portrait photo of a person posing", "a cosplayer posing for a photo",
                 "a portrait photo of a woman", "a close-up portrait of a person"],
    "documentary": ["people on a stage at an event", "a street photograph of people",
                    "a candid documentary photo of an event", "a group photo of many people",
                    "a photo of a crowd", "a still life photo of an object"],
    "landscape": ["a landscape photograph", "a photo of the sea", "a photo of mountains",
                  "a photo of the night sky with stars", "a photo of a sunset"],
}
CATS = list(PROMPTS)

SCHEMA = """
CREATE TABLE IF NOT EXISTS category (
  id INTEGER PRIMARY KEY,        -- photos.id
  frame_cat TEXT,                -- CLIP's best category for this frame
  cat TEXT,                      -- final: majority of the frame's cull scene (falls back to frame_cat)
  s_portrait REAL, s_documentary REAL, s_landscape REAL,   -- best prompt similarity per category
  manual INTEGER DEFAULT 0       -- 1 = set by the user in the viewer; never overwritten
);
"""


def run(con, batch=32, redo=False):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    con.executescript(SCHEMA)
    todo = list(con.execute(f"""SELECT p.id, p.prev_cache, p.orient FROM photos p LEFT JOIN category c ON c.id=p.id
                                   WHERE p.prev_cache IS NOT NULL {"" if redo else "AND c.id IS NULL"}"""))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.80, 0)
    print(f"category: {len(todo)} frames to classify on {dev}")
    if todo:
        model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
        proc = CLIPProcessor.from_pretrained(MODEL)
        texts = [t for c in CATS for t in PROMPTS[c]]
        owner = np.array([CATS.index(c) for c in CATS for _ in PROMPTS[c]])
        feat = lambda o: getattr(o, "pooler_output", o)       # transformers 5 returns an output object
        with torch.no_grad():
            tf = feat(model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True).to(dev)))
            tf = tf / tf.norm(dim=-1, keepdim=True)
        t0 = time.time()
        for k in range(0, len(todo), batch):
            chunk = todo[k:k + batch]
            if dev == "cuda":
                got = rs.gpu_previews(chunk, dev)
                ids, ims = [g[0] for g in got], [g[1] for g in got]
            else:
                ids, ims = [], []
                for i, _, _ in chunk:
                    im = rs.load_preview(con, i)
                    if im is not None:
                        ids.append(i)
                        ims.append(Image.fromarray(im[..., ::-1]))
            if not ims:
                continue
            with torch.no_grad():
                f = feat(model.get_image_features(**proc(images=ims, return_tensors="pt").to(dev)))
                f = f / f.norm(dim=-1, keepdim=True)
                sim = (f @ tf.T).float().cpu().numpy()
            rows = []
            for i, srow in zip(ids, sim):
                best = [float(srow[owner == j].max()) for j in range(len(CATS))]
                rows.append((i, CATS[int(np.argmax(best))], *best))
            # a re-run (--redo) refreshes CLIP's frame label and scores; the final cat and a
            # manual label are left to smooth()
            con.executemany("""INSERT INTO category(id, frame_cat, s_portrait, s_documentary, s_landscape)
                               VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET frame_cat=excluded.frame_cat,
                               s_portrait=excluded.s_portrait, s_documentary=excluded.s_documentary,
                               s_landscape=excluded.s_landscape""", rows)
            con.commit()
            if (k // batch) % 20 == 0:
                print(f"  {k + len(chunk)}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
        print(f"category: {len(todo)} frames in {time.time()-t0:.0f}s")
    smooth(con)


def smooth(con):
    """Final category = majority frame category of the frame's cull scene (manual labels kept)."""
    scene = dict(con.execute("SELECT id, scene FROM cull")) if con.execute(
        "SELECT name FROM sqlite_master WHERE name='cull'").fetchone() else {}
    rows = list(con.execute("SELECT id, frame_cat, manual, cat FROM category"))
    votes = defaultdict(list)
    for i, fc, man, cat in rows:
        votes[scene.get(i, f"single#{i}")].append(fc)
    maj = {s: Counter(v).most_common(1)[0][0] for s, v in votes.items()}
    con.executemany("UPDATE category SET cat=? WHERE id=? AND COALESCE(manual,0)=0",
                    [(maj[scene.get(i, f"single#{i}")], i) for i, fc, man, cat in rows])
    con.commit()
    c = Counter(r[0] for r in con.execute("SELECT cat FROM category"))
    print(f"category: {dict(c)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="portrait / documentary / landscape categories (CLIP zero-shot)")
    ap.add_argument("--cache", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="classify new frames, then re-smooth by scene")
    p.add_argument("--redo", action="store_true", help="re-classify every frame (manual labels are kept)")
    sub.add_parser("smooth", help="only re-apply the scene majority (after cull.py run)")
    a = ap.parse_args(argv)
    con = sqlite3.connect(os.path.join(a.cache, "index.sqlite"), timeout=60)
    con.executescript(SCHEMA)
    run(con, redo=a.redo) if a.cmd == "run" else smooth(con)


if __name__ == "__main__":
    main()
