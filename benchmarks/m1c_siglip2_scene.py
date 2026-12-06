"""M1-C: scene routing (SigLIP 2 vs CLIP), burst grouping (vs DINOv2-S), zh/en search, nvJPEG.

Models: openai/clip-vit-base-patch16 (the current tools/category.py baseline),
google/siglip2-base-patch16-384 and google/siglip2-so400m-patch14-384. Every cached sRGB preview in
D:\\rawscreen_al (4,968 frames, 8 shoots) is embedded once per model on the nvJPEG path the tools
use (rawscreener.gpu_previews -> the model's own image processor on the GPU tensors), then:

  A  60 hand-labelled 2025 frames (tmp/category_eval*.py): legacy vs portrait-aware prompts,
     best-prompt (max) and prompt-mean aggregation, per frame and after the cull-scene vote
  B  2026-10-18 couple/wedding shoot (1,317 frames, user-set portrait): portrait recall per frame,
     per scene and after the vote; drift = how many 2025 documentary / landscape frames turn
     portrait
  C  burst fidelity on ~500 frames: same-burst vs different-burst AUC, bursts defined by capture
     time alone (gap <= 1 s) so DINOv2 is not graded on its own grouping; plus the 254 decided /
     "tie" pairs of the decisions table: tie-vs-decided AUC and Spearman vs the stored DINOv2-S
  D  600-frame stratified sample: 8 Chinese + 8 English queries, zh/en top-10 overlap, proxy
     relevance of the top 5 (contact sheets written for a visual check), nvJPEG vs cv2 cosine
  E  throughput over the full 4,968-frame pass (read + nvJPEG + preprocess + model; previews
     prefetched into the page cache first, so no model pays for cold disk), load time, peak VRAM

Read-only on the index (mode=ro&immutable=1) and on the previews. Scratch (embedding caches,
contact sheets) goes to %TEMP%/rawselect_m1c. Shares the GPU: 0.35 memory fraction, one model at
a time. Run with the backend venv:

    backend/.venv/Scripts/python.exe benchmarks/m1c_siglip2_scene.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import itertools
import json
import random
import sqlite3
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

if torch.cuda.is_available():                    # another benchmark shares the 16 GB card
    torch.cuda.set_per_process_memory_fraction(0.35, 0)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
rs = importlib.import_module("rawscreener")     # tools/: the production preview decoders

sys.stdout.reconfigure(encoding="utf-8")

INDEX = "file:D:/rawscreen_al/index.sqlite?mode=ro&immutable=1"
SCRATCH = Path(tempfile.gettempdir()) / "rawselect_m1c"
OUT_JSON = REPO / "benchmarks" / "results" / "m1c_siglip2_scene.json"
EVAL_IDS = REPO / "tmp" / "category_eval_ids.json"
SEED = 20261206
DEV = "cuda"
DTYPE = torch.float16
BATCH = 32

MODELS = {
    "clip-b16": "openai/clip-vit-base-patch16",
    "siglip2-b16-384": "google/siglip2-base-patch16-384",
    "siglip2-so400m-384": "google/siglip2-so400m-patch14-384",
}
DINO = "vit_small_patch14_dinov2.lvd142m"
CATS = ["portrait", "documentary", "landscape"]

# tmp/category_eval.py: agent-made labels for the 60 ids of tmp/category_eval_ids.json
LAB = list("LDLLLLLLLLLLLLLLLLPPPPPPPPDPPP" "PPPDPPPDPDDDDPPPPPPPPPPPLDDLDP")
LAB_MAP = {"P": "portrait", "D": "documentary", "L": "landscape"}

PROMPTS = {
    "legacy": {                                  # tools/category.py, verbatim
        "portrait": ["a portrait photo of a person posing", "a cosplayer posing for a photo",
                     "a portrait photo of a woman", "a close-up portrait of a person"],
        "documentary": ["people on a stage at an event", "a street photograph of people",
                        "a candid documentary photo of an event", "a group photo of many people",
                        "a photo of a crowd", "a still life photo of an object"],
        "landscape": ["a landscape photograph", "a photo of the sea", "a photo of mountains",
                      "a photo of the night sky with stars", "a photo of a sunset"],
    },
    "portrait_aware": {                          # written for the 2026-10-18 failure: not blind
        "portrait": ["a portrait photo of a person posing", "a portrait photo of a woman",
                     "a portrait photo of a man", "a close-up portrait of a person",
                     "a couple posing together for a photo", "a wedding photo of a bride and groom",
                     "an engagement photo of a couple", "a cosplayer posing for a photo",
                     "an environmental portrait of a person outdoors",
                     "a fashion photo shoot of a model"],
        "documentary": ["people on a stage at an event", "a speaker giving a talk on stage",
                        "a street photograph of people", "a candid documentary photo of an event",
                        "a large group photo of many people", "a photo of a crowd",
                        "an audience at a conference", "a still life photo of an object",
                        "a photo of food on a table"],
        "landscape": ["a landscape photograph", "a photo of the sea", "a seascape with waves",
                      "a photo of mountains", "a photo of a forest",
                      "a photo of the night sky with stars", "a photo of a sunset",
                      "a cityscape photo", "a city at night with lights"],
    },
}

# (zh, en, proxy relevance) -- the proxy is a crude metadata check, the contact sheets are the test
QUERIES = [
    ("婚礼情侣合照", "a wedding photo of a couple", "portrait_2p"),
    ("舞台演讲活动", "a speech on stage at an event", "documentary"),
    ("日落海景", "a sunset over the sea", "landscape"),
    ("女生半身特写人像", "a half-length close-up portrait of a girl", "portrait"),
    ("山川自然风光", "mountains and natural scenery", "landscape"),
    ("夜晚城市灯光", "city lights at night", "dark"),
    ("多人合影", "a group photo of many people", "group"),
    ("室内静物美食", "indoor still life of food", None),
]


def text_hash():
    blob = json.dumps([PROMPTS, QUERIES], ensure_ascii=False).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:8]


def feat(o):
    return getattr(o, "pooler_output", o)       # transformers 5 returns an output object


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


# ---------------------------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------------------------

def load_vlm(name):
    from transformers import AutoModel, AutoProcessor
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    t0 = sync()
    model = AutoModel.from_pretrained(name, dtype=DTYPE).to(DEV).eval()
    proc = AutoProcessor.from_pretrained(name)
    t_load = sync() - t0
    weights = (torch.cuda.memory_allocated() - base) / 2**20
    return model, proc, t_load, weights


def text_features(model, proc, texts, siglip):
    if siglip:                                   # SigLIP was trained on lowercased, 64-token text
        t = proc(text=[s.lower() for s in texts], padding="max_length", max_length=64,
                 truncation=True, return_tensors="pt")
    else:
        t = proc(text=texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        f = feat(model.get_text_features(**t.to(DEV)))
    return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()


def image_features(model, proc, ims):
    px = proc.image_processor(images=ims, return_tensors="pt", device=DEV)["pixel_values"]
    with torch.no_grad():
        f = feat(model.get_image_features(pixel_values=px.to(DEV, DTYPE)))
    return torch.nn.functional.normalize(f.float(), dim=-1)


def embed_gpu(model, proc, items):
    """nvJPEG path over items [(pid, path, orient)]; times every stage, first batch = warm-up."""
    ids, out = [], []
    tim = {"decode": 0.0, "preprocess": 0.0, "model": 0.0, "n": 0}
    torch.cuda.reset_peak_memory_stats()
    t_all = sync()
    for k in range(0, len(items), BATCH):
        t0 = sync()
        got = rs.gpu_previews(items[k:k + BATCH], DEV)
        t1 = sync()
        px = proc.image_processor(images=[g[1] for g in got], return_tensors="pt",
                                  device=DEV)["pixel_values"].to(DEV, DTYPE)
        t2 = sync()
        with torch.no_grad():
            f = feat(model.get_image_features(pixel_values=px))
        f = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()
        t3 = sync()
        if k:
            tim["decode"] += t1 - t0
            tim["preprocess"] += t2 - t1
            tim["model"] += t3 - t2
            tim["n"] += len(got)
        ids += [g[0] for g in got]
        out.append(f)
        del got, px
    wall = sync() - t_all
    n = tim["n"]
    perf = {"frames": len(ids), "batch": BATCH, "wall_s": round(wall, 1),
            "img_per_s_end_to_end": round(len(ids) / wall, 1),
            "ms_per_img": {s: round(1000 * tim[s] / n, 2) for s in ("decode", "preprocess",
                                                                    "model")},
            "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
    if np.isnan(np.concatenate(out)).any():
        raise RuntimeError("NaN in image embeddings (fp16 overflow?)")
    return np.array(ids), np.concatenate(out).astype(np.float32), perf


def embed_cpu(con, model, proc, pids):
    """Same processor and model, but the preview is decoded by cv2 (libjpeg-turbo) on the CPU."""
    out = []
    for k in range(0, len(pids), BATCH):
        ims = []
        for pid in pids[k:k + BATCH]:
            img = rs.load_preview(con, int(pid))
            ims.append(torch.from_numpy(np.ascontiguousarray(img[..., ::-1])).permute(2, 0, 1)
                       .to(DEV))
        out.append(image_features(model, proc, ims).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def run_model(con, key, items, cpu_ids, redo):
    cache = SCRATCH / f"{key}_{text_hash()}.npz"
    perf_path = cache.with_suffix(".json")
    if cache.exists() and perf_path.exists() and not redo:
        z = np.load(cache)
        print(f"{key}: cached {cache}")
        return {k: z[k] for k in z.files}, json.loads(perf_path.read_text(encoding="utf-8"))
    name = MODELS[key]
    siglip = "siglip" in key
    print(f"{key}: loading {name}", flush=True)
    model, proc, t_load, weights = load_vlm(name)
    res = {}
    for ps, cats in PROMPTS.items():
        for c in CATS:
            res[f"txt_{ps}_{c}"] = text_features(model, proc, cats[c], siglip)
    res["q_zh"] = text_features(model, proc, [q[0] for q in QUERIES], siglip)
    res["q_en"] = text_features(model, proc, [q[1] for q in QUERIES], siglip)
    print(f"{key}: embedding {len(items)} previews (nvJPEG)", flush=True)
    res["ids"], res["emb"], perf = embed_gpu(model, proc, items)
    perf.update(load_s=round(t_load, 1), weights_mib=round(weights), dtype=str(DTYPE),
                params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
                vision_params_m=round(sum(p.numel() for p in model.vision_model.parameters())
                                      / 1e6, 1))
    print(f"{key}: {perf}", flush=True)
    print(f"{key}: embedding {len(cpu_ids)} previews (cv2 CPU decode)", flush=True)
    res["cpu_ids"] = np.array(cpu_ids)
    res["cpu_emb"] = embed_cpu(con, model, proc, cpu_ids)
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    np.savez(cache, **res)
    perf_path.write_text(json.dumps(perf), encoding="utf-8")
    return res, perf


def run_dino(items, stored):
    """DINOv2-S on its production path (nvJPEG + cv2-exact Lanczos4 518 px, fp32): throughput,
    VRAM, and a check that it reproduces the stored index embeddings."""
    import timm
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    t0 = sync()
    model = timm.create_model(DINO, pretrained=True, num_classes=0).to(DEV).eval()
    t_load = sync() - t0
    weights = (torch.cuda.memory_allocated() - base) / 2**20
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
    tim = {"decode": 0.0, "preprocess": 0.0, "model": 0.0, "n": 0}
    cos = []
    torch.cuda.reset_peak_memory_stats()
    t_all = sync()
    for k in range(0, len(items), BATCH):
        t0 = sync()
        got = rs.gpu_previews(items[k:k + BATCH], DEV)
        t1 = sync()
        x = (torch.stack([rs.lanczos4_resize_gpu(g[1], 518, 518) for g in got]) - mean) / std
        t2 = sync()
        with torch.no_grad():
            f = torch.nn.functional.normalize(model(x).float(), dim=-1).cpu().numpy()
        t3 = sync()
        if k:
            tim["decode"] += t1 - t0
            tim["preprocess"] += t2 - t1
            tim["model"] += t3 - t2
            tim["n"] += len(got)
        cos += [float(v @ stored[g[0]]) for g, v in zip(got, f, strict=True)]
    wall = sync() - t_all
    n = tim["n"]
    perf = {"frames": len(items), "batch": BATCH, "wall_s": round(wall, 1),
            "img_per_s_end_to_end": round(len(items) / wall, 1),
            "ms_per_img": {s: round(1000 * tim[s] / n, 2) for s in ("decode", "preprocess",
                                                                    "model")},
            "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            "load_s": round(t_load, 1), "weights_mib": round(weights), "dtype": "float32",
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
            "cos_vs_stored_index_emb": {"mean": round(float(np.mean(cos)), 5),
                                        "min": round(float(np.min(cos)), 5)}}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return perf


# ---------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------

def predict(emb, res, ps, agg):
    """Category index per frame: best prompt (max) or the mean over each category's prompts."""
    cols = []
    for c in CATS:
        s = emb @ res[f"txt_{ps}_{c}"].T
        cols.append(s.max(1) if agg == "max" else s.mean(1))
    return np.stack(cols, 1).argmax(1)


def scene_vote(ids, pred, scene):
    """tools/category.py smooth(): the majority frame category of each cull scene."""
    votes = defaultdict(list)
    for i, p in zip(ids, pred, strict=True):
        votes[scene[i]].append(int(p))
    maj = {s: Counter(v).most_common(1)[0][0] for s, v in votes.items()}
    return np.array([maj[scene[i]] for i in ids]), maj


def frac(mask):
    return round(float(np.mean(mask)), 4) if len(mask) else None


def eval_routing(res, meta, ev_ids, truth):
    ids = [int(i) for i in res["ids"]]
    pos = {i: k for k, i in enumerate(ids)}
    scene = {i: meta[i]["scene"] for i in ids}
    out = {}
    sets = {
        "2026-10-18_all": [i for i in ids if meta[i]["shoot"] == "2026-10-18"],
        "2025-07-12_documentary": [i for i in ids if meta[i]["shoot"] == "2025-07-12"
                                   and meta[i]["cat"] == "documentary"],
        "2025_documentary": [i for i in ids if meta[i]["shoot"] < "2026"
                             and meta[i]["cat"] == "documentary"],
        "2025_landscape": [i for i in ids if meta[i]["shoot"] < "2026"
                           and meta[i]["cat"] == "landscape"],
        "2025_portrait": [i for i in ids if meta[i]["shoot"] < "2026"
                          and meta[i]["cat"] == "portrait"],
    }
    shoot_scenes = sorted({scene[i] for i in sets["2026-10-18_all"]})
    for ps in PROMPTS:
        for agg in ("max", "mean"):
            pred = predict(res["emb"], res, ps, agg)
            vote, maj = scene_vote(ids, pred, scene)
            a_f = [CATS[pred[pos[i]]] for i in ev_ids]
            a_v = [CATS[vote[pos[i]]] for i in ev_ids]
            ok_f = sum(p == t for p, t in zip(a_f, truth, strict=True))
            ok_v = sum(p == t for p, t in zip(a_v, truth, strict=True))
            errs = Counter(f"{t}->{p}" for p, t in zip(a_f, truth, strict=True) if p != t)
            r = {"eval_a": {"frame_correct": ok_f, "frame_acc": round(ok_f / len(truth), 4),
                            "vote_correct": ok_v, "vote_acc": round(ok_v / len(truth), 4),
                            "frame_errors": dict(errs)}}
            b = {}
            for sname, sids in sets.items():
                p = np.array([pred[pos[i]] for i in sids])
                v = np.array([vote[pos[i]] for i in sids])
                b[sname] = {"n": len(sids),
                            "frame_portrait": frac(p == 0), "vote_portrait": frac(v == 0),
                            "frame_dist": {CATS[c]: int((p == c).sum()) for c in range(3)}}
            b["2026-10-18_all"]["scenes"] = len(shoot_scenes)
            b["2026-10-18_all"]["scenes_portrait"] = sum(maj[s] == 0 for s in shoot_scenes)
            b["2026-10-18_all"]["scene_portrait_frac"] = round(
                b["2026-10-18_all"]["scenes_portrait"] / len(shoot_scenes), 4)
            r["eval_b"] = b
            out[f"{ps}/{agg}"] = r
    return out


def time_bursts(meta):
    """Capture-time bursts (no embeddings): frames of a shoot chained while <= 1 s apart."""
    byshoot = defaultdict(list)
    for i, m in meta.items():
        byshoot[m["shoot"]].append(i)
    bursts, order = [], {}
    for shoot, ids in byshoot.items():
        ids.sort(key=lambda i: (meta[i]["t"], meta[i]["base"]))
        order[shoot] = ids
        cur = [ids[0]]
        for a, b in itertools.pairwise(ids):
            if meta[b]["t"] - meta[a]["t"] <= 1.0:
                cur.append(b)
            else:
                bursts.append((shoot, cur))
                cur = [b]
        bursts.append((shoot, cur))
    return bursts, order


def burst_pairs(meta, n_target=500):
    rng = random.Random(SEED)
    bursts, order = time_bursts(meta)
    multi = defaultdict(list)
    for shoot, b in bursts:
        if len(b) >= 2:
            multi[shoot].append(b)
    for v in multi.values():
        rng.shuffle(v)
    chosen, frames, shoots = [], 0, sorted(multi)
    while frames < n_target and any(multi.values()):
        for s in shoots:
            if multi[s] and frames < n_target:
                b = multi[s].pop()[:6]
                chosen.append((s, b))
                frames += len(b)
    pos = [(a, b) for _, bb in chosen for k, a in enumerate(bb) for b in bb[k + 1:]]
    nxt, same, cross = [], [], []
    by_shoot = {s: list(o) for s, o in order.items()}
    for s, bb in chosen:
        o = order[s]
        i0, i1 = o.index(bb[0]), o.index(bb[-1])
        while i1 + 1 < len(o) and meta[o[i1 + 1]]["t"] - meta[o[i1]]["t"] <= 1.0:
            i1 += 1                               # bb was capped at 6: skip the burst's tail
        if i1 + 1 < len(o):
            nxt.append((bb[-1], o[i1 + 1]))
        if i0 > 0:
            nxt.append((bb[0], o[i0 - 1]))
        for a in bb:
            far = [x for x in by_shoot[s] if abs(meta[x]["t"] - meta[a]["t"]) >= 60]
            same += [(a, x) for x in rng.sample(far, min(3, len(far)))]
            others = [x for x in meta if meta[x]["shoot"] != s]
            cross += [(a, x) for x in rng.sample(others, 3)]
    return {"bursts": len(chosen), "frames": frames, "shoots": len({s for s, _ in chosen}),
            "pos": pos, "neg_next_shot": nxt, "neg_same_shoot": same, "neg_cross_shoot": cross}


def auc_block(cos, P, N):
    s_p = np.array([cos(a, b) for a, b in P])
    s_n = np.array([cos(a, b) for a, b in N])
    y = np.r_[np.ones(len(s_p)), np.zeros(len(s_n))]
    s = np.r_[s_p, s_n]
    thr = np.quantile(s_n, 0.95)
    return {"auc": round(float(roc_auc_score(y, s)), 4), "n_neg": len(s_n),
            "cos_neg_mean": round(float(s_n.mean()), 4),
            "tpr_at_fpr05": round(float((s_p > thr).mean()), 4)}


def eval_bursts(embs, pairs, dec):
    out = {"sample": {k: pairs[k] if isinstance(pairs[k], int) else len(pairs[k])
                      for k in pairs}}
    dino = embs["dinov2-s (index)"]
    pos_dino = None
    for name, E in embs.items():
        def cos(a, b, E=E):
            return float(E[a] @ E[b])
        s_pos = np.array([cos(a, b) for a, b in pairs["pos"]])
        r = {"cos_pos_mean": round(float(s_pos.mean()), 4)}
        for neg in ("neg_next_shot", "neg_same_shoot", "neg_cross_shoot"):
            r[neg] = auc_block(cos, pairs["pos"], pairs[neg])
        r["all_neg"] = auc_block(cos, pairs["pos"], pairs["neg_next_shot"]
                                 + pairs["neg_same_shoot"] + pairs["neg_cross_shoot"])
        if pos_dino is None:
            pos_dino = np.array([float(dino[a] @ dino[b]) for a, b in pairs["pos"]])
        r["spearman_vs_dino_within_burst"] = round(float(spearmanr(s_pos, pos_dino)[0]), 4)
        # decisions: tie = "too similar to choose"; a/b = the user picked one
        s_dec = np.array([cos(a, b) for a, b, _ in dec])
        d_dec = np.array([float(dino[a] @ dino[b]) for a, b, _ in dec])
        tie = np.array([c == "tie" for _, _, c in dec])
        flag_dino = d_dec >= 0.97                  # cull.py near-duplicate threshold
        thr = np.quantile(s_dec, 1 - flag_dino.mean())
        flag = s_dec >= thr
        r["decisions"] = {
            "n_pairs": len(dec), "n_tie": int(tie.sum()),
            "auc_tie_vs_decided": round(float(roc_auc_score(tie, s_dec)), 4),
            "cos_tie_mean": round(float(s_dec[tie].mean()), 4),
            "cos_decided_mean": round(float(s_dec[~tie].mean()), 4),
            "spearman_vs_dino": round(float(spearmanr(s_dec, d_dec)[0]), 4),
            "flag_agreement_vs_dino097": round(float((flag == flag_dino).mean()), 4),
            "tie_recall_at_dino097_rate": round(float(flag[tie].mean()), 4)}
        out[name] = r
    return out


def proxy_ok(kind, m):
    if kind is None:
        return None
    if kind == "portrait_2p":
        return None if m["p_count"] is None else (m["cat"] == "portrait" and m["p_count"] >= 2)
    if kind == "group":
        return None if m["p_count"] is None else m["p_count"] >= 3
    if kind == "dark":
        return m["mean_prev"] < 60
    return m["cat"] == kind


def contact_sheet(con, rows, path):
    """rows: [(label, [pid x5])] -> one JPEG, 5 thumbs per query (ASCII labels only)."""
    th, lw = 180, 330
    canvas = np.full((th * len(rows), lw + 5 * th, 3), 255, np.uint8)
    for r, (label, pids) in enumerate(rows):
        cv2.putText(canvas, label[:38], (5, r * th + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
        for c, pid in enumerate(pids):
            im = rs.load_preview(con, int(pid))
            s = th / max(im.shape[:2])
            im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)),
                            interpolation=cv2.INTER_AREA)
            y, x = r * th, lw + c * th
            canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])


def eval_search(con, key, res, sample, meta):
    pos = {int(i): k for k, i in enumerate(res["ids"])}
    E = res["emb"][[pos[i] for i in sample]]
    out = {"queries": []}
    tops = {}
    for lang in ("zh", "en"):
        sims = E @ res[f"q_{lang}"].T
        tops[lang] = [[sample[j] for j in np.argsort(-sims[:, q])[:10]]
                      for q in range(len(QUERIES))]
    sheets = {}
    for lang in ("zh", "en"):
        rows = [(f"{q + 1}. {QUERIES[q][1]}", tops[lang][q][:5]) for q in range(len(QUERIES))]
        p = SCRATCH / f"search_{key}_{lang}.jpg"
        contact_sheet(con, rows, p)
        sheets[lang] = str(p)
    ov, prec = [], {"zh": [], "en": []}
    for q, (zh, en, kind) in enumerate(QUERIES):
        o = len(set(tops["zh"][q]) & set(tops["en"][q])) / 10
        ov.append(o)
        row = {"zh": zh, "en": en, "proxy": kind, "top10_overlap": o}
        for lang in ("zh", "en"):
            v = [proxy_ok(kind, meta[i]) for i in tops[lang][q][:5]]
            v = [x for x in v if x is not None]
            row[f"top5_proxy_{lang}"] = round(sum(v) / len(v), 2) if v else None
            if v:
                prec[lang].append(sum(v) / len(v))
            row[f"top5_ids_{lang}"] = [int(i) for i in tops[lang][q][:5]]
        out["queries"].append(row)
    out["mean_top10_overlap_zh_en"] = round(float(np.mean(ov)), 3)
    for lang in ("zh", "en"):
        out[f"mean_top5_proxy_{lang}"] = round(float(np.mean(prec[lang])), 3)
    out["contact_sheets"] = sheets
    return out


def eval_nvjpeg(res):
    pos = {int(i): k for k, i in enumerate(res["ids"])}
    G = res["emb"][[pos[int(i)] for i in res["cpu_ids"]]]
    C = res["cpu_emb"]
    cos = (G * C).sum(1)
    flips = int((predict(G, res, "portrait_aware", "max")
                 != predict(C, res, "portrait_aware", "max")).sum())
    return {"n": len(cos), "cos_mean": round(float(cos.mean()), 5),
            "cos_min": round(float(cos.min()), 5),
            "cos_p01": round(float(np.percentile(cos, 1)), 5),
            "category_flips_portrait_aware_max": flips}


# ---------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--redo", action="store_true", help="ignore the embedding caches")
    args = ap.parse_args(argv)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(INDEX, uri=True)
    meta, items, stored = {}, [], {}
    for (pid, shoot, base, ct, path, orient, emb, mean_prev, scene, cat, frame_cat, manual,
         p_count) in con.execute(
            """SELECT p.id, p.shoot, p.base, p.capture_time, p.prev_cache, p.orient, p.emb,
                      p.mean_prev, c.scene, g.cat, g.frame_cat, g.manual, f.p_count
               FROM photos p JOIN cull c ON c.id = p.id JOIN category g ON g.id = p.id
               LEFT JOIN features f ON f.id = p.id
               WHERE p.prev_cache IS NOT NULL ORDER BY p.id"""):
        meta[pid] = {"shoot": shoot, "base": base, "t": datetime.fromisoformat(ct).timestamp(),
                     "scene": scene, "cat": cat, "frame_cat": frame_cat, "manual": manual,
                     "p_count": p_count, "mean_prev": mean_prev}
        items.append((pid, path, orient))
        v = np.frombuffer(emb, dtype=np.float32)
        stored[pid] = v / np.linalg.norm(v)
    ev_ids = json.loads(EVAL_IDS.read_text(encoding="utf-8"))
    truth = [LAB_MAP[x] for x in LAB]
    assert len(ev_ids) == len(truth) == 60

    rng = random.Random(SEED)
    byshoot = defaultdict(list)
    for i in meta:
        byshoot[meta[i]["shoot"]].append(i)
    sample = sorted(i for s in sorted(byshoot) for i in rng.sample(byshoot[s], 75))
    dec = [(a, b, c) for a, b, c in con.execute(
        "SELECT a, b, choice FROM decisions WHERE choice != 'skip' ORDER BY id")]
    pairs = burst_pairs(meta)

    gpu = torch.cuda.get_device_properties(0)
    import transformers
    result = {
        "meta": {"date": datetime.now().isoformat(timespec="seconds"),
                 "index": INDEX, "frames": len(meta), "shoots": dict(Counter(
                     m["shoot"] for m in meta.values())),
                 "gpu": gpu.name, "memory_fraction": 0.35, "torch": torch.__version__,
                 "transformers": transformers.__version__, "dtype": str(DTYPE),
                 "models": MODELS, "dino": DINO, "seed": SEED, "prompts": PROMPTS,
                 "queries": QUERIES,
                 "caveats": [
                     ("Eval A labels are the agent's (tmp/category_eval.py), not user-checked, "
                      "and the legacy prompts were tuned on them: legacy rows are in-sample."),
                     ("portrait_aware prompts were written knowing the 2026-10-18 failure "
                      "(couples, weddings): Eval B is not a blind test of them."),
                     ("Eval B drift sets use the stored 2025 routing (legacy CLIP + scene vote, "
                      "agent-checked at scene level) as reference, not per-frame ground truth."),
                     ("Eval C bursts are capture-time chains (<= 1 s, 1 s timestamp resolution); "
                      "next-shot negatives include genuine re-takes of the same composition."),
                     ("Eval D proxy relevance is metadata (category, person count, brightness), "
                      "unknown where the metadata is missing; the contact sheets are the check."),
                 ]},
    }

    t0 = time.perf_counter()                     # page cache: every model then sees warm reads
    for _, path, _ in items:
        Path(path).read_bytes()
    result["meta"]["preview_prefetch_s"] = round(time.perf_counter() - t0, 1)
    res_all, perf_all = {}, {}
    for key in args.models:
        res_all[key], perf_all[key] = run_model(con, key, items, sample, args.redo)
    in_sample = set(sample)
    perf_all["dinov2-s"] = run_dino([it for it in items if it[0] in in_sample], stored)

    # legacy CLIP must reproduce the stored frame_cat (fp32 there, fp16 here)
    if "clip-b16" in res_all:
        r = res_all["clip-b16"]
        p = predict(r["emb"], r, "legacy", "max")
        agree = np.mean([CATS[c] == meta[int(i)]["frame_cat"] for i, c in zip(r["ids"], p,
                                                                           strict=True)])
        result["meta"]["clip_legacy_reproduces_stored_frame_cat"] = round(float(agree), 4)

    result["routing"] = {k: eval_routing(r, meta, ev_ids, truth) for k, r in res_all.items()}
    embs = {"dinov2-s (index)": stored}
    for k, r in res_all.items():
        embs[k] = {int(i): v for i, v in zip(r["ids"], r["emb"], strict=True)}
    result["bursts"] = eval_bursts(embs, pairs, dec)
    result["search"] = {k: eval_search(con, k, r, sample, meta) for k, r in res_all.items()}
    result["nvjpeg_vs_cpu"] = {k: eval_nvjpeg(r) for k, r in res_all.items()}
    result["throughput"] = perf_all
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    report(result)
    print(f"\nwrote {OUT_JSON}")


def report(R):
    print("\n=== A/B: routing (frame / after scene vote) ===")
    print(f"{'model':<20}{'prompts/agg':<22}{'A frame':>8}{'A vote':>8}{'10-18 fr':>9}"
          f"{'10-18 vt':>9}{'scenes':>8}{'07-12D->P':>10}{'L->P':>7}{'P kept':>8}")
    for m, rows in R["routing"].items():
        for k, r in rows.items():
            a, b = r["eval_a"], r["eval_b"]
            w = b["2026-10-18_all"]
            print(f"{m:<20}{k:<22}{a['frame_correct']:>6}/60{a['vote_correct']:>6}/60"
                  f"{w['frame_portrait']:>9.1%}{w['vote_portrait']:>9.1%}"
                  f"{w['scenes_portrait']:>4}/{w['scenes']:<3}"
                  f"{b['2025-07-12_documentary']['frame_portrait']:>10.1%}"
                  f"{b['2025_landscape']['frame_portrait']:>7.1%}"
                  f"{b['2025_portrait']['frame_portrait']:>8.1%}")
    print("\n=== C: burst grouping (AUC same-burst vs ...) and the decisions pairs ===")
    print(f"{'model':<20}{'next shot':>10}{'same shoot':>11}{'cross':>8}{'TPR@5%':>8}"
          f"{'tie AUC':>9}{'rho dino':>9}{'rho brst':>9}")
    for m, r in R["bursts"].items():
        if m == "sample":
            continue
        d = r["decisions"]
        print(f"{m:<20}{r['neg_next_shot']['auc']:>10.3f}{r['neg_same_shoot']['auc']:>11.3f}"
              f"{r['neg_cross_shoot']['auc']:>8.3f}{r['neg_next_shot']['tpr_at_fpr05']:>8.2f}"
              f"{d['auc_tie_vs_decided']:>9.3f}{d['spearman_vs_dino']:>9.3f}"
              f"{r['spearman_vs_dino_within_burst']:>9.3f}")
    print(f"sample: {R['bursts']['sample']}")
    print("\n=== D: search (600 frames) and nvJPEG vs cv2 ===")
    for m, s in R["search"].items():
        n = R["nvjpeg_vs_cpu"][m]
        print(f"{m:<20} zh/en top10 overlap {s['mean_top10_overlap_zh_en']:.0%}  top5 proxy "
              f"zh {s['mean_top5_proxy_zh']:.0%} en {s['mean_top5_proxy_en']:.0%}  | nvJPEG cos "
              f"mean {n['cos_mean']:.4f} p01 {n['cos_p01']:.4f} min {n['cos_min']:.4f} "
              f"flips {n['category_flips_portrait_aware_max']}")
    print("\n=== E: throughput (batch 32, fp16; DINOv2 fp32 production path) ===")
    for m, p in R["throughput"].items():
        print(f"{m:<20}{p['img_per_s_end_to_end']:>7.0f} img/s  ms/img {p['ms_per_img']}  "
              f"load {p['load_s']} s  weights {p['weights_mib']} MiB  peak {p['peak_alloc_mib']} "
              f"MiB  params {p['params_m']} M")


if __name__ == "__main__":
    main()
