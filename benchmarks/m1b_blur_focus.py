"""M1-B: misfocus & shutter motion-blur model benchmark (docs/architecture.md §8 M1).

Suite 1 scores real frames from the legacy index (read-only): confirmed soft frames against
exported keepers, sharp burst winners and sharp documentary/landscape frames, standalone and
relative to same-scene siblings. Suite 2 applies defocus / motion / fake-bokeh degradations at
full resolution to 24 sharp RAWs and scores the half-size and preview-size renders.

Nothing is written outside %TEMP%\\rawselect_m1b and benchmarks/results/m1b_blur_focus.json.

    backend\\.venv\\Scripts\\python.exe benchmarks\\m1b_blur_focus.py [--limit N] [--skip-deep]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sqlite3
import struct
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rawpy
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
INDEX_URI = "file:D:/rawscreen_al/index.sqlite?mode=ro&immutable=1"
WEAK_LABELS = Path(r"D:\rawscreen_al\weak_labels.json")
CORPUS_2025 = Path(r"D:\Pictures\DSLRs\2025")
YUNET = REPO / "tmp" / "yunet.onnx"
CACHE = Path(tempfile.gettempdir()) / "rawselect_m1b"
OUT = REPO / "benchmarks" / "results" / "m1b_blur_focus.json"
CACHE_VER = "v1"

VRAM_FRACTION = 0.42  # another GPU benchmark shares the 16 GB card
SEED = 20261206
CROP = 768
FULL_CAP = 1024
FACE_MIN_RATIO = 0.02  # face ROI is used at all
FACE_LARGE_RATIO = 0.05  # "large face" branch of the two-stage rule
PREVIEW_LONG = 1616  # Sony embedded preview size
DEEP_MODELS = [
    "topiq_nr",
    "topiq_nr-face",
    "arniqa",
    "arniqa-kadid",
    "arniqa-flive",
    "liqe",
    "liqe_mix",
    "musiq",
    "hyperiqa",
]
FACE_MODELS = {"topiq_nr-face"}
VARIANTS = ["clean", "defocus_mild", "defocus_hard", "motion_mild", "motion_hard", "bokeh_sim"]
DEGRADED = ["defocus_mild", "defocus_hard", "motion_mild", "motion_hard"]
MOTION_ANGLE = 25.0
# columns that are not sharpness scores
META_COLS = {
    "face_n", "face_width_ratio", "face_score", "dino_mask_frac", "noise_sigma", "roi_kind",
    "roi_aniso_dir", "top_aniso_dir", "w", "h", "ms_yunet", "ms_dino", "ms_classical",
    "ms_decode", "dino_method",
}  # fmt: skip
BLUR_POSITIVE = ("anisotropy", "edge_width", "safe_shutter", "blur_prob")

_tls = threading.local()
_dino: dict = {}
_dino_lock = threading.Lock()
_grid_cache: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- EXIF


def read_exif(path: str) -> dict:
    """ExposureTime / FNumber / ISO / focal lengths straight from the TIFF header (ARW, DNG)."""
    out: dict = {}
    try:
        with open(path, "rb") as f:
            head = f.read(8)
            bo = "<" if head[:2] == b"II" else ">"

            def ifd(off: int) -> dict:
                f.seek(off)
                (n,) = struct.unpack(bo + "H", f.read(2))
                raw = f.read(12 * n)
                ents = {}
                for i in range(n):
                    tag, typ, _cnt = struct.unpack(bo + "HHI", raw[i * 12 : i * 12 + 8])
                    ents[tag] = (typ, raw[i * 12 + 8 : i * 12 + 12])
                return ents

            def val(ent: tuple) -> float | None:
                typ, v = ent
                if typ == 3:
                    return struct.unpack(bo + "H", v[:2])[0]
                if typ == 4:
                    return struct.unpack(bo + "I", v)[0]
                if typ in (5, 10):
                    (o,) = struct.unpack(bo + "I", v)
                    f.seek(o)
                    a, b = struct.unpack(bo + ("II" if typ == 5 else "ii"), f.read(8))
                    return a / b if b else None
                return None

            i0 = ifd(struct.unpack(bo + "I", head[4:8])[0])
            if 0x8769 not in i0:
                return out
            ex = ifd(int(val(i0[0x8769])))
            names = {0x829A: "shutter_s", 0x829D: "fnumber", 0x8827: "iso", 0x920A: "focal_mm",
                     0xA405: "focal_35mm"}  # fmt: skip
            for tag, name in names.items():
                if tag in ex:
                    out[name] = val(ex[tag])
    except (OSError, struct.error, ValueError, TypeError):
        return out
    f35 = out.get("focal_35mm") or out.get("focal_mm")
    if out.get("shutter_s") and f35:
        out["safe_shutter_ratio"] = out["shutter_s"] * f35
    return out


# --------------------------------------------------------------------------- features


def lapvar(lap: np.ndarray) -> float:
    return float(np.log1p(lap.var())) if lap.size else float("nan")


def tenengrad(gm2: np.ndarray, floor: float) -> float:
    """Mean squared Sobel gradient above the noise floor (log1p)."""
    if not gm2.size:
        return float("nan")
    return float(np.log1p(np.where(gm2 > floor, gm2, 0.0).mean()))


def _grids(n: int) -> tuple:
    if n not in _grid_cache:
        fr = np.fft.fftshift(np.fft.fftfreq(n))
        fy, fx = np.meshgrid(fr, fr, indexing="ij")
        r = np.hypot(fx, fy)
        wedge = np.clip((np.arctan2(fy, fx) % math.pi) // (math.pi / 8), 0, 7).astype(np.int8)
        win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
        _grid_cache[n] = (r, wedge, win)
    return _grid_cache[n]


def spectral(g: np.ndarray) -> tuple[float, float, int]:
    """Hann-windowed FFT: 8-wedge anisotropy of mid/high band, HF/LF log ratio, min wedge."""
    n = min(512, g.shape[0], g.shape[1]) // 2 * 2
    if n < 64:
        return float("nan"), float("nan"), -1
    y0, x0 = (g.shape[0] - n) // 2, (g.shape[1] - n) // 2
    c = g[y0 : y0 + n, x0 : x0 + n]
    r, wedge, win = _grids(n)
    p = np.abs(np.fft.fftshift(np.fft.fft2((c - c.mean()) * win))) ** 2
    band = (r >= 0.12) & (r <= 0.45)
    e = np.array([p[band & (wedge == i)].mean() for i in range(8)])
    aniso = 1.0 - e.min() / max(e.max(), 1e-12)
    low = p[(r > 0.01) & (r < 0.12)].sum()
    hf = math.log((p[band].sum() + 1e-9) / (low + 1e-9))
    return float(aniso), float(hf), int(e.argmin())


def edge_widths(g: np.ndarray, gm: np.ndarray, floor: float) -> tuple[float, float]:
    """Ramp width (px) of the strongest edges: local range / per-pixel slope."""
    k = np.ones((15, 15), np.uint8)
    rng = cv2.dilate(g, k) - cv2.erode(g, k)
    peak = cv2.dilate(gm, np.ones((3, 3), np.uint8))
    thr = max(float(np.percentile(gm, 99)), math.sqrt(floor))
    sel = (gm >= peak) & (gm >= thr) & (gm > 0)
    if sel.sum() < 50:
        return float("nan"), float("nan")
    w = rng[sel] / (gm[sel] / 8.0)
    return float(np.percentile(w, 10)), float(np.percentile(w, 90))


def region_ops(g: np.ndarray, lap: np.ndarray, gx: np.ndarray, gy: np.ndarray, floor: float,
               prefix: str) -> dict:  # fmt: skip
    gm2 = gx * gx + gy * gy
    gm = np.sqrt(gm2)
    aniso, hf, direction = spectral(g)
    ew10, ew90 = edge_widths(g, gm, floor)
    sub = gm[::2, ::2].ravel()
    mlap = np.abs(2 * g[:, 1:-1] - g[:, :-2] - g[:, 2:])[1:-1] + np.abs(
        2 * g[1:-1] - g[:-2] - g[2:]
    )[:, 1:-1]
    brenner = ((g[:, 2:] - g[:, :-2]) ** 2).mean() + ((g[2:] - g[:-2]) ** 2).mean()
    return {
        f"{prefix}_laplacian_var": lapvar(lap),
        f"{prefix}_tenengrad": tenengrad(gm2, floor),
        f"{prefix}_brenner": float(np.log1p(brenner)),
        f"{prefix}_modified_laplacian": float(np.log1p(mlap.mean())),
        f"{prefix}_spectral_anisotropy": aniso,
        f"{prefix}_spectral_hf": hf,
        f"{prefix}_aniso_dir": direction,
        f"{prefix}_edge_width_p10": ew10,
        f"{prefix}_edge_width_p90": ew90,
        f"{prefix}_grad_kurtosis": float(stats.kurtosis(sub)),
        f"{prefix}_grad_max_over_mean": float(gm.max() / max(gm.mean(), 1e-6)),
    }


def detect_faces(rgb: np.ndarray) -> list[np.ndarray]:
    h, w = rgb.shape[:2]
    s = min(1.0, 1920 / max(h, w))
    dw, dh = round(w * s), round(h * s)
    small = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    det = getattr(_tls, "det", None)
    if det is None:
        det = _tls.det = cv2.FaceDetectorYN.create(str(YUNET), "", (dw, dh), 0.6, 0.3, 5000)
    det.setInputSize((dw, dh))
    _, faces = det.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if faces is None:
        return []
    out = []
    for f in faces:
        f = f.copy()
        f[:14] /= s
        out.append(f)
    return sorted(out, key=lambda f: -f[2] * f[3])


def load_dino() -> None:
    import timm

    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                          dynamic_img_size=True)  # fmt: skip
    m = m.eval().cuda()
    m.blocks[-1].attn.register_forward_pre_hook(lambda _m, a: _dino.__setitem__("x", a[0]))
    _dino["model"] = m
    _dino["method"] = "cls_attention"


def unload_dino() -> None:
    _dino.clear()
    gc.collect()
    torch.cuda.empty_cache()


def dino_saliency(rgb: np.ndarray) -> np.ndarray:
    """Last-block CLS-to-patch attention (falls back to patch-feature norm) as a patch grid."""
    h, w = rgb.shape[:2]
    s = 518 / max(h, w)
    tw, th = max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14)
    small = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(small).permute(2, 0, 1).float().div(255)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = ((x - mean) / std)[None]
    with _dino_lock, torch.inference_mode():
        m = _dino["model"]
        feats = m.forward_features(x.cuda())
        npre = m.num_prefix_tokens
        sal = None
        if _dino["method"] == "cls_attention":
            try:
                attn = m.blocks[-1].attn
                t = _dino["x"]
                b, n, c = t.shape
                qkv = attn.qkv(t).reshape(b, n, 3, attn.num_heads, c // attn.num_heads)
                q, k = qkv.permute(2, 0, 3, 1, 4)[:2]
                q, k = attn.q_norm(q), attn.k_norm(k)
                a = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1)
                sal = a[0, :, 0, npre:].mean(0)
            except (AttributeError, RuntimeError) as e:
                log(f"CLS attention unavailable ({e}); using patch-feature norm")
                _dino["method"] = "patch_norm"
        if sal is None:
            sal = feats[0, npre:].norm(dim=-1)
        grid = sal.reshape(th // 14, tw // 14).float().cpu().numpy()
    # register-less DINOv2 puts a few outlier tokens in the background: clip, then smooth
    grid = np.minimum(grid, np.percentile(grid, 98))
    return cv2.GaussianBlur(grid, (0, 0), 1.0)


def crop_box(cx: float, cy: float, w: int, h: int, size: int = CROP) -> tuple[int, int, int]:
    s = min(size, w, h)
    x0 = int(min(max(cx - s / 2, 0), w - s))
    y0 = int(min(max(cy - s / 2, 0), h - s))
    return x0, y0, s


def save_png(path: Path, rgb: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_PNG_COMPRESSION, 1])  # fmt: skip
    if ok:
        path.write_bytes(buf.tobytes())


def img_path(key: str, kind: str) -> Path:
    return CACHE / "img" / f"{key}_{kind}.png"


def analyze(rgb: np.ndarray, key: str) -> tuple[dict, dict]:
    """All classical features of one sRGB uint8 frame; writes the deep-model inputs to the cache."""
    h, w = rgb.shape[:2]
    f: dict = {"w": w, "h": h}
    t0 = time.perf_counter()
    faces = detect_faces(rgb)
    f["ms_yunet"] = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    sal = dino_saliency(rgb)
    f["ms_dino"] = (time.perf_counter() - t0) * 1e3
    f["dino_method"] = _dino["method"]
    t0 = time.perf_counter()

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=1)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gm2 = gx * gx + gy * gy
    # Immerkaer noise estimate, median form (kernel L2 norm is 6)
    nk = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    sigma = float(np.median(np.abs(cv2.filter2D(g[::2, ::2], cv2.CV_32F, nk))) / 0.6745 / 6.0)
    floor = max(3.0 * 24.0 * sigma * sigma, 16.0)  # E[gm2] of pure noise is 24 sigma^2
    f["noise_sigma"] = sigma

    # legacy baseline: 4x4 tiles
    tiles = np.array([[lapvar(lap[i * h // 4 : (i + 1) * h // 4, j * w // 4 : (j + 1) * w // 4])
                       for j in range(4)] for i in range(4)])  # fmt: skip
    f["global_tile_max"] = float(tiles.max())
    f["global_tile_med"] = float(np.median(tiles))
    f["tile_isolation"] = f["global_tile_max"] - f["global_tile_med"]
    ti, tj = np.unravel_index(tiles.argmax(), tiles.shape)

    # main face + eye patches at 1:1
    f["face_n"] = len(faces)
    face = faces[0] if faces else None
    use_face = False
    if face is not None:
        fx, fy, fw, fh = (float(v) for v in face[:4])
        f["face_width_ratio"] = fw / min(w, h)
        f["face_score"] = float(face[14])
        use_face = f["face_width_ratio"] >= FACE_MIN_RATIO and fw >= 24
    if use_face:
        side = max(12, int(0.28 * fw))
        eyes = []
        for ex, ey in ((face[4], face[5]), (face[6], face[7])):
            x0, y0 = int(ex - side / 2), int(ey - side / 2)
            sl = (slice(max(y0, 0), min(y0 + side, h)), slice(max(x0, 0), min(x0 + side, w)))
            if lap[sl].size >= 64:
                eyes.append((lapvar(lap[sl]), tenengrad(gm2[sl], floor)))
        if eyes:
            f["eye_lap_max"] = max(e[0] for e in eyes)
            f["eye_lap_min"] = min(e[0] for e in eyes)
            f["eye_ten_max"] = max(e[1] for e in eyes)
            f["eye_ten_min"] = min(e[1] for e in eyes)
        sl = (slice(max(int(fy + 0.2 * fh), 0), min(int(fy + 0.8 * fh), h)),
              slice(max(int(fx + 0.2 * fw), 0), min(int(fx + 0.8 * fw), w)))  # fmt: skip
        f["face_lap"] = lapvar(lap[sl])
        f["face_ten"] = tenengrad(gm2[sl], floor)

    # DINOv2 saliency ROI: block energies inside / outside the top-30% attention mask
    mask_grid = (sal >= np.percentile(sal, 70)).astype(np.float32)
    f["dino_mask_frac"] = float(mask_grid.mean())
    blk = max(16, min(h, w) // 40)
    bw, bh = w // blk, h // blk
    ten_b = np.log1p(cv2.resize(np.where(gm2 > floor, gm2, 0.0).astype(np.float32), (bw, bh),
                                interpolation=cv2.INTER_AREA))  # fmt: skip
    lap_b = np.log1p(cv2.resize(lap * lap, (bw, bh), interpolation=cv2.INTER_AREA))
    mb = cv2.resize(mask_grid, (bw, bh), interpolation=cv2.INTER_LINEAR)
    inside, outside = mb > 0.5, mb < 0.5
    if inside.sum() >= 4 and outside.sum() >= 4:
        f["dino_roi_ten_p90"] = float(np.percentile(ten_b[inside], 90))
        f["dino_roi_lap_p90"] = float(np.percentile(lap_b[inside], 90))
        f["dino_bg_ten_p90"] = float(np.percentile(ten_b[outside], 90))
        f["dino_subj_vs_bg"] = f["dino_roi_ten_p90"] - f["dino_bg_ten_p90"]

    # subject crop: main face, else the attention centroid
    if use_face:
        cx, cy = fx + fw / 2, fy + fh / 2
        f["roi_kind"] = "face"
    else:
        wts = sal * mask_grid
        ys, xs = np.mgrid[0 : sal.shape[0], 0 : sal.shape[1]]
        cx = float((xs * wts).sum() / wts.sum() + 0.5) / sal.shape[1] * w
        cy = float((ys * wts).sum() / wts.sum() + 0.5) / sal.shape[0] * h
        f["roi_kind"] = "saliency"
    x0, y0, s = crop_box(cx, cy, w, h)
    sl = (slice(y0, y0 + s), slice(x0, x0 + s))
    f.update(region_ops(g[sl], lap[sl], gx[sl], gy[sl], floor, "roi"))
    tx0, ty0, ts = crop_box((tj + 0.5) * w / 4, (ti + 0.5) * h / 4, w, h)
    tsl = (slice(ty0, ty0 + ts), slice(tx0, tx0 + ts))
    f.update(region_ops(g[tsl], lap[tsl], gx[tsl], gy[tsl], floor, "top"))
    f["ms_classical"] = (time.perf_counter() - t0) * 1e3

    # deep-model inputs
    sc = min(1.0, FULL_CAP / max(h, w))
    full = cv2.resize(rgb, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
    save_png(img_path(key, "full"), full)
    save_png(img_path(key, "crop"), rgb[sl])
    if use_face:
        fs = int(1.6 * max(fw, fh))
        fx0, fy0, fs = crop_box(cx, cy, w, h, fs)
        fc = rgb[fy0 : fy0 + fs, fx0 : fx0 + fs]
        interp = cv2.INTER_AREA if fs > 512 else cv2.INTER_CUBIC
        save_png(img_path(key, "face"), cv2.resize(fc, (512, 512), interpolation=interp))
    extras = {"face": face[:4] / np.array([w, h, w, h]) if use_face else None, "sal": sal}
    return f, extras


def feat_path(key: str) -> Path:
    return CACHE / "feat" / f"{key}.json"


def cached_feats(key: str) -> dict | None:
    p = feat_path(key)
    if p.exists() and img_path(key, "full").exists() and img_path(key, "crop").exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def store_feats(key: str, f: dict) -> None:
    feat_path(key).write_text(json.dumps(f), encoding="utf-8")


def process_raw(key: str, path: str) -> dict:
    f = cached_feats(key)
    if f is not None:
        return f
    t0 = time.perf_counter()
    with rawpy.imread(path) as raw:
        rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
    ms = (time.perf_counter() - t0) * 1e3
    f, _ = analyze(rgb, key)
    f["ms_decode"] = ms
    store_feats(key, f)
    return f


# --------------------------------------------------------------------------- suite 1 dataset


def build_suite1(con: sqlite3.Connection, exif: dict, limit: int | None) -> tuple[dict, dict]:
    """Returns (records keyed by cache key, dataset notes)."""
    rng = np.random.default_rng(SEED)
    rows = {
        r["id"]: dict(r)
        for r in con.execute(
            "select p.id, p.shoot, p.base, p.src_path, c.verdict, c.reasons, c.focus, c.scene,"
            " c.category cat, f.lapvar_half_tile_max tmax, f.lapvar_half_tile_med tmed,"
            " f.lapvar_face lface, f.face_count fcount, q.kind qkind, q.reasons qreasons"
            " from photos p join cull c using(id) join features f using(id)"
            " left join qc q using(id)"
        )
    }
    by_key = {(r["shoot"], r["base"]): r for r in rows.values()}
    by_scene: dict = {}
    for r in rows.values():
        by_scene.setdefault(r["scene"], []).append(r)
    recs: dict = {}

    def add(r: dict | None, group: str, shoot: str = "", base: str = "", path: str = "") -> None:
        key = f"s1_{r['id']}" if r else f"s1x_{shoot}_{base}"
        rec = recs.setdefault(key, {
            "key": key, "id": r["id"] if r else None, "shoot": r["shoot"] if r else shoot,
            "base": r["base"] if r else base, "path": r["src_path"] if r else path,
            "groups": [], "row": r,
        })  # fmt: skip
        if group not in rec["groups"]:
            rec["groups"].append(group)

    def take(pool: list, n: int) -> list:
        n = min(n if limit is None else min(n, limit), len(pool))
        return [pool[i] for i in rng.choice(len(pool), n, replace=False)] if n else []

    def is_pos(r: dict) -> bool:
        soft_cull = r["verdict"] == "reject" and "focus" in (r["reasons"] or "")
        return r["qkind"] == "focus" or soft_cull

    # positives
    pos = sorted((r for r in rows.values() if is_pos(r)), key=lambda r: r["id"])
    for r in pos if limit is None else pos[:: max(1, len(pos) // limit)][:limit]:
        add(r, "pos_qc_focus" if r["qkind"] == "focus" else "pos_cull_focus")

    # exported / edited keepers (gold = weight >= 0.8; batch members are weak)
    weak = json.loads(WEAK_LABELS.read_text(encoding="utf-8"))["labels"]
    missing = 0
    labels = [lb for lb in weak if lb["label"] == 1 and lb["shoot"].startswith("2025")]
    for lb in labels if limit is None else labels[: 2 * limit]:
        group = "export_gold" if lb["weight"] >= 0.8 else "export_batch"
        r = by_key.get((lb["shoot"], lb["base"]))
        if r:
            add(r, group)
            continue
        cands = [CORPUS_2025 / lb["shoot"] / f"{lb['base']}{e}" for e in (".arw", ".dng")]
        hit = next((c for c in cands if c.exists()), None)
        if hit:
            add(None, group, lb["shoot"], lb["base"], str(hit))
        else:
            missing += 1

    used = lambda r: f"s1_{r['id']}" in recs  # noqa: E731
    clean = lambda r: not is_pos(r) and r["qkind"] is None and not used(r)  # noqa: E731

    # sharp portrait burst winners: half heavy-bokeh, half random (half of those from 2026-10-18,
    # the shoot every qc positive comes from)
    port = [r for r in rows.values() if r["cat"] == "portrait" and clean(r)
            and r["verdict"] in ("keep", "choose") and (r["focus"] or 0) >= 0.999
            and (r["fcount"] or 0) >= 1 and r["lface"] is not None]  # fmt: skip
    med = np.median([r["lface"] for r in port])
    port = [r for r in port if r["lface"] >= med]
    port.sort(key=lambda r: -(r["tmax"] - r["tmed"]))
    n_bokeh = 20 if limit is None else min(20, limit)
    for r in port[:n_bokeh]:
        add(r, "portrait_bokeh")
    rest = port[n_bokeh:]
    for r in take([r for r in rest if r["shoot"] == "2026-10-18"], 10):
        add(r, "portrait_winner")
    for r in take([r for r in rest if r["shoot"] != "2026-10-18"], 10):
        add(r, "portrait_winner")

    # sharp documentary / landscape: 8 highest-ISO + 12 random each
    for cat in ("documentary", "landscape"):
        pool = [r for r in rows.values() if r["cat"] == cat and r["verdict"] == "keep" and clean(r)]
        med = np.median([r["tmax"] for r in pool])
        pool = [r for r in pool if r["tmax"] >= med]
        pool.sort(key=lambda r: -(exif.get(str(r["id"]), {}).get("iso") or 0))
        n_iso = 8 if limit is None else min(8, limit)
        for r in pool[:n_iso]:
            add(r, f"{cat}_high_iso")
        for r in take(pool[n_iso:], 12):
            add(r, f"{cat}_sharp")

    # slow-shutter frames (unlabelled; inspected, not scored as pos/neg)
    slow = [r for r in rows.values() if clean(r) and r["verdict"] != "reject"
            and exif.get(str(r["id"]), {}).get("safe_shutter_ratio")]  # fmt: skip
    slow.sort(key=lambda r: -exif[str(r["id"])]["safe_shutter_ratio"])
    for r in slow[: 25 if limit is None else min(25, limit)]:
        add(r, "slow_shutter")

    # labels + siblings (up to 2 best same-scene frames by legacy focus ratio, never a positive)
    conflicts = 0
    eval_keys = list(recs)
    for key in eval_keys:
        rec = recs[key]
        gs = rec["groups"]
        is_p = any(g.startswith("pos_") for g in gs)
        rec["gold"] = "export_gold" in gs
        if rec["gold"] and is_p:
            conflicts += 1
        if rec["gold"] or any(not g.startswith("pos_") and g != "slow_shutter" for g in gs):
            rec["label"] = 0
        elif is_p:
            rec["label"] = 1
        else:
            rec["label"] = None
        rec["siblings"] = []
        r = rec["row"]
        if not r or not r["scene"]:
            continue
        sibs = [s for s in by_scene[r["scene"]] if s["id"] != r["id"] and not is_pos(s)]
        sibs.sort(key=lambda s: (-(s["focus"] or 0), -(s["tmax"] or 0)))
        m = re.search(r"as sharp as in (\S+?)(;|$)", r["qreasons"] or "")
        named = by_key.get((r["shoot"], m.group(1))) if m else None
        chosen = ([named] if named and not is_pos(named) else []) + sibs
        for s in chosen[:3]:
            sk = f"s1_{s['id']}"
            if sk not in rec["siblings"] and len(rec["siblings"]) < 2:
                rec["siblings"].append(sk)
                if sk not in recs:
                    recs[sk] = {"key": sk, "id": s["id"], "shoot": s["shoot"], "base": s["base"],
                                "path": s["src_path"], "groups": ["sibling_only"], "row": s,
                                "label": None, "gold": False, "siblings": []}  # fmt: skip
    notes = {"export_labels_missing_on_disk": missing, "gold_also_flagged_soft": conflicts}
    return recs, notes


# --------------------------------------------------------------------------- suite 2 dataset


def disk_kernel(r: float, ss: int = 8) -> np.ndarray:
    size = 2 * int(math.ceil(r)) + 3
    big = np.zeros((size * ss, size * ss), np.float32)
    c = size * ss / 2
    yy, xx = np.mgrid[0 : size * ss, 0 : size * ss] + 0.5
    big[(xx - c) ** 2 + (yy - c) ** 2 <= (r * ss) ** 2] = 1
    k = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def motion_kernel(length: float, angle: float, ss: int = 16) -> np.ndarray:
    size = int(math.ceil(length)) // 2 * 2 + 3
    n = size * ss
    big = np.zeros((n, n), np.float32)
    c = (n - 1) / 2
    for t in np.linspace(-0.5, 0.5, int(length * ss * 4)):
        x = c + t * length * ss * math.cos(math.radians(angle))
        y = c + t * length * ss * math.sin(math.radians(angle))
        big[int(round(y)), int(round(x))] += 1
    k = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def to_srgb8(lin: np.ndarray) -> np.ndarray:
    """dcraw default tone curve (BT.709: power 1/2.222, toe slope 4.5), linear [0,1] -> uint8."""
    v = np.arange(65536, dtype=np.float64) / 65535
    lut = np.where(v < 0.018, 4.5 * v, 1.099 * v**0.45 - 0.099)
    lut = np.clip(lut * 255 + 0.5, 0, 255).astype(np.uint8)
    return lut[np.clip(lin * 65535 + 0.5, 0, 65535).astype(np.uint16)]


def subject_mask(extras: dict, w: int, h: int) -> np.ndarray:
    """Feathered full-res subject mask: head-and-torso ellipse, else the DINOv2 saliency mask."""
    m = np.zeros((h, w), np.float32)
    if extras["face"] is not None:
        fx, fy, fw, fh = extras["face"] * np.array([w, h, w, h])
        center = (int(fx + fw / 2), int(fy + fh / 2 + 1.0 * fh))
        cv2.ellipse(m, center, (int(1.5 * fw), int(2.2 * fh)), 0, 0, 360, 1.0, -1)
    else:
        sal = extras["sal"]
        grid = (sal >= np.percentile(sal, 70)).astype(np.float32)
        m = (cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 12.0)


def pick_suite2(con: sqlite3.Connection, limit: int | None) -> list[dict]:
    rng = np.random.default_rng(SEED + 1)
    rows = [dict(zip(("id", "shoot", "base", "path", "cat", "scene", "tmax", "lface"), r,
                     strict=True))
            for r in con.execute(
                "select p.id, p.shoot, p.base, p.src_path, c.category, c.scene,"
                " f.lapvar_half_tile_max, f.lapvar_face from photos p join cull c using(id)"
                " join features f using(id) left join qc q using(id)"
                " where c.verdict in ('keep','choose') and c.focus >= 0.999 and q.id is null"
                " and (c.category != 'portrait' or f.face_max_px >= 250)")]  # fmt: skip
    out: list[dict] = []
    for cat, n, col in (("portrait", 12, "lface"), ("documentary", 6, "tmax"),
                        ("landscape", 6, "tmax")):  # fmt: skip
        pool = [r for r in rows if r["cat"] == cat and r[col] is not None]
        q75 = np.percentile([r[col] for r in pool], 75)
        pool = [r for r in pool if r[col] >= q75]
        scenes: set = set()
        for i in rng.permutation(len(pool)):
            r = pool[i]
            if r["scene"] in scenes or not os.path.exists(r["path"]):
                continue
            scenes.add(r["scene"])
            out.append(r)
            if len(scenes) >= (n if limit is None else min(n, max(1, limit // 2))):
                break
    return out


def s2_key(pid: int, variant: str, src: str) -> str:
    return f"s2_{pid}_{variant}_{src}"


def run_suite2_frame(r: dict, pool: ThreadPoolExecutor) -> dict:
    keys = {(v, s): s2_key(r["id"], v, s) for v in VARIANTS for s in ("half", "preview")}
    cached = {k: cached_feats(key) for k, key in keys.items()}
    if all(v is not None for v in cached.values()):
        return {keys[k]: v for k, v in cached.items()}
    with rawpy.imread(r["path"]) as raw:
        lin = raw.postprocess(use_camera_wb=True, output_bps=16, gamma=(1, 1))
    lin = lin.astype(np.float32) / 65535
    h, w = lin.shape[:2]

    def renders(srgb: np.ndarray) -> dict:
        half = cv2.resize(srgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        s = PREVIEW_LONG / max(h, w)
        prev = cv2.resize(srgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", prev[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        prev = np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])
        return {"half": half, "preview": prev}

    out: dict = {}
    futs = []

    def submit(variant: str, srgb: np.ndarray) -> dict:
        res = {}
        for src, img in renders(srgb).items():
            key = keys[(variant, src)]
            res[src] = pool.submit(analyze, img, key)
            futs.append((key, res[src]))
        return res

    clean = submit("clean", to_srgb8(lin))
    extras = clean["half"].result()[1]
    kernels = {
        "defocus_mild": disk_kernel(1.5), "defocus_hard": disk_kernel(3.5),
        "motion_mild": motion_kernel(4, MOTION_ANGLE),
        "motion_hard": motion_kernel(9, MOTION_ANGLE),
    }  # fmt: skip
    for variant, k in kernels.items():
        submit(variant, to_srgb8(cv2.filter2D(lin, -1, k, borderType=cv2.BORDER_REFLECT)))
    bg = cv2.filter2D(lin, -1, disk_kernel(8.0), borderType=cv2.BORDER_REFLECT)
    m = subject_mask(extras, w, h)[:, :, None]
    submit("bokeh_sim", to_srgb8(lin * m + bg * (1 - m)))
    for key, fut in futs:
        f = fut.result()[0]
        store_feats(key, f)
        out[key] = f
    return out


# --------------------------------------------------------------------------- deep models


def liqe_blur_prob(net: torch.nn.Module, x: torch.Tensor) -> float | None:
    """P(distortion == blur) from LIQE's joint quality x scene x distortion head (mtl only)."""
    from pyiqa.archs import liqe_arch as la

    if not getattr(net, "mtl", False):
        return None
    x = (x - net.default_mean.to(x)) / net.default_std.to(x)
    x = x.unfold(2, 224, net.step).unfold(3, 224, net.step).permute(0, 2, 3, 1, 4, 5)
    x = x.reshape(-1, 3, 224, 224)
    n = min(x.size(0), net.num_patch)
    x = x[(torch.arange(n) * max(1, x.size(0) // n)).long()]
    feats = net.clip_model.encode_image(x, pos_embedding=True)
    feats = feats / feats.norm(dim=1, keepdim=True)
    logits = net.clip_model.logit_scale.exp() * feats @ net.text_features.to(x).t()
    p = torch.softmax(logits.mean(0, keepdim=True), dim=1)
    p = p.view(len(la.qualitys), len(la.scenes), len(la.dists_map))
    return float(p.sum((0, 1))[la.dists_map.index("blur")])


def load_tensor(path: Path) -> torch.Tensor:
    bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)[None].cuda()


def run_deep(keys: list[str]) -> tuple[dict, dict]:
    """Scores every cached image with one model at a time. Returns (scores, runtime profile)."""
    import pyiqa

    (CACHE / "deep").mkdir(exist_ok=True)
    scores: dict = {}
    profile: dict = {}
    for name in DEEP_MODELS:
        kinds = ["full", "crop"] + (["face"] if name in FACE_MODELS else [])
        cpath = CACHE / "deep" / f"{CACHE_VER}_{name}.json"
        cache = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else {}
        todo = [(k, kind) for kind in kinds for k in keys
                if f"{k}@{kind}" not in cache and img_path(k, kind).exists()]  # fmt: skip
        prof: dict = {"n_scored_this_run": len(todo)}
        if todo:
            try:
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                metric = pyiqa.create_metric(name, device="cuda", as_loss=False)
                metric.eval()
                prof["load_s"] = round(time.perf_counter() - t0, 1)
                prof["lower_better"] = bool(metric.lower_better)
                times: dict = {kind: [] for kind in kinds}
                nofix: dict = dict.fromkeys(kinds, 0)
                for i, (k, kind) in enumerate(todo):
                    x = load_tensor(img_path(k, kind))
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    try:
                        with torch.inference_mode():
                            s = float(metric(x).flatten()[0])
                    except AssertionError:  # the face model finds no face in this input
                        cache[f"{k}@{kind}"] = {"score": None}
                        nofix[kind] += 1
                        continue
                    torch.cuda.synchronize()
                    times[kind].append((time.perf_counter() - t0) * 1e3)
                    entry = {"score": s}
                    if name.startswith("liqe"):
                        with torch.inference_mode():
                            bp = liqe_blur_prob(metric.net, x)
                        if bp is not None:
                            entry["blur_prob"] = bp
                    cache[f"{k}@{kind}"] = entry
                    if i % 500 == 0:
                        log(f"  {name}: {i}/{len(todo)}")
                for kind, ts in times.items():
                    if len(ts) > 10:
                        prof[f"ms_per_image_{kind}"] = round(float(np.median(ts[5:])), 1)
                prof["n_unscorable"] = {k: v for k, v in nofix.items() if v}
                prof["peak_vram_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
                prof["peak_vram_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
                prof["fits_8gb"] = prof["peak_vram_reserved_mib"] < 7000
                del metric
            except Exception as e:  # noqa: BLE001 - a failed download must not abort the run
                prof["error"] = f"{type(e).__name__}: {e}"[:300]
                log(f"  {name} FAILED: {prof['error']}")
            gc.collect()
            torch.cuda.empty_cache()
            cpath.write_text(json.dumps(cache), encoding="utf-8")
            ppath = CACHE / "deep" / f"{CACHE_VER}_{name}_profile.json"
            if prof.get("ms_per_image_full") is not None:
                ppath.write_text(json.dumps(prof), encoding="utf-8")
        ppath = CACHE / "deep" / f"{CACHE_VER}_{name}_profile.json"
        if "ms_per_image_full" not in prof and "error" not in prof and ppath.exists():
            prof = json.loads(ppath.read_text(encoding="utf-8")) | {"from_cache": True}
        profile[name] = prof
        for ck, entry in cache.items():
            k, kind = ck.rsplit("@", 1)
            scores.setdefault(k, {})[f"{name}@{kind}"] = entry["score"]
            if "blur_prob" in entry:
                scores[k][f"{name}_blur_prob@{kind}"] = entry["blur_prob"]
        log(f"{name}: {prof}")
    return scores, profile


# --------------------------------------------------------------------------- metrics


def blur_score(name: str, v: float | None) -> float:
    """Orient every column so that higher = more blurred."""
    if v is None or isinstance(v, str) or not math.isfinite(v):
        return float("nan")
    return float(v) if any(t in name for t in BLUR_POSITIVE) else -float(v)


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if len(pos) < 2 or len(neg) < 2:
        return None
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return round(float(roc_auc_score(y, np.r_[pos, neg])), 4)


def recall_at(pos: np.ndarray, thr: float) -> float:
    return round(float((pos > thr).mean()), 4)


def detection_metrics(s: np.ndarray, label: np.ndarray, gold: np.ndarray, subsets: dict) -> dict:
    """s = blur score (nan = not measurable). Thresholds are strict: flagged iff s > thr."""
    ok = np.isfinite(s)
    pos, neg, g = s[ok & (label == 1)], s[ok & (label == 0)], s[ok & gold]
    out: dict = {"n_pos": len(pos), "n_neg": len(neg), "n_gold": len(g)}
    if len(pos) < 5 or len(neg) < 5:
        return out
    out["roc_auc"] = auc(pos, neg)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    out["pr_auc"] = round(float(average_precision_score(y, np.r_[pos, neg])), 4)
    thr2 = np.sort(neg)[::-1][int(0.02 * len(neg))]  # allows floor(2%) keeper false positives
    out["recall_at_2pct_keeper_fpr"] = recall_at(pos, thr2)
    thr0 = g.max() if len(g) else float("nan")
    if len(g):
        out["recall_at_0_export_fpr"] = recall_at(pos, thr0)
        out["all_keeper_fpr_at_0_export_fpr"] = recall_at(neg, thr0)
    for sname, mask in subsets.items():
        sub = s[ok & (label == 0) & mask]
        if len(sub):
            out[f"{sname}_n"] = len(sub)
            out[f"{sname}_false_alarm_at_2pct_fpr"] = recall_at(sub, thr2)
            if len(g):
                out[f"{sname}_false_alarm_at_0_export_fpr"] = recall_at(sub, thr0)
    return out


def evaluate_suite1(recs: dict, feats: dict, cols: list[str]) -> dict:
    keys = [k for k, r in recs.items() if r["label"] is not None]
    label = np.array([recs[k]["label"] for k in keys])
    gold = np.array([recs[k]["gold"] for k in keys])
    ex = [recs[k].get("exif", {}) for k in keys]
    subsets = {
        "shallow_dof": np.array([(e.get("fnumber") or 99) <= 2.8
                                 or "portrait_bokeh" in recs[k]["groups"]
                                 for k, e in zip(keys, ex, strict=True)]),
        "high_iso": np.array([(e.get("iso") or 0) >= 3200 for e in ex]),
    }  # fmt: skip
    src = {g: np.array([g in recs[k]["groups"] for k in keys])
           for g in ("pos_qc_focus", "pos_cull_focus")}  # fmt: skip
    table: dict = {}
    for col in cols:
        s = np.array([blur_score(col, feats[k].get(col)) for k in keys])
        res = detection_metrics(s, label, gold, subsets)
        for g, mask in src.items():
            ok = np.isfinite(s)
            res[f"roc_auc_{g}"] = auc(s[ok & mask & (label == 1)], s[ok & (label == 0)])
        # within-scene: own blur score minus the best (least blurred) sibling's
        rel = []
        for k, v in zip(keys, s, strict=True):
            sib = [blur_score(col, feats[sk].get(col)) for sk in recs[k]["siblings"]]
            sib = [x for x in sib if math.isfinite(x)]
            rel.append(v - min(sib) if sib and math.isfinite(v) else float("nan"))
        relm = detection_metrics(np.array(rel), label, gold, {})
        res["within_scene"] = {k: v for k, v in relm.items() if not k.startswith("all_keeper")}
        table[col] = res
    return table


def zscore(s: np.ndarray, ref: np.ndarray) -> np.ndarray:
    ref = ref[np.isfinite(ref)]
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826
    return (s - med) / max(mad, 1e-6)


def ensembles(recs: dict, feats: dict, table: dict) -> dict:
    """Two-stage rule (no fitted weights) and a scene-grouped cross-validated logistic model."""
    keys = list(recs)
    label = np.array([-1 if recs[k]["label"] is None else recs[k]["label"] for k in keys])

    def col(name: str) -> np.ndarray:
        return np.array([blur_score(name, feats[k].get(name)) for k in keys])

    ratio = np.array([feats[k].get("face_width_ratio") or 0 for k in keys])
    eye = col("eye_ten_max")
    large = (ratio >= FACE_LARGE_RATIO) & np.isfinite(eye)
    # the "best distortion model" for the no-face branch is picked in-sample (provisional)
    cands = [c for c in table if c.endswith("@crop") and c.split("@")[0] in DEEP_MODELS
             and c.split("@")[0] not in FACE_MODELS and table[c].get("roc_auc")]  # fmt: skip
    best_deep = max(cands, key=lambda c: table[c]["roc_auc"]) if cands else None
    face_cols = ["eye_ten_max"] + (["topiq_nr-face@face"] if "topiq_nr-face@face" in table else [])
    nof_cols = ["dino_roi_ten_p90", "roi_spectral_anisotropy", "log_safe_shutter_ratio"]
    nof_cols += [best_deep] if best_deep else []
    rule = np.full(len(keys), np.nan)
    for mask, cs in ((large, face_cols), (~large, nof_cols)):
        ref = mask & (label == 0)
        zs = [zscore(col(c), col(c)[ref]) for c in cs]
        rule[mask] = np.nanmean(np.array(zs), axis=0)[mask]
    for k, v in zip(keys, rule, strict=True):
        feats[k]["ensemble_two_stage_rule_blur_prob"] = None if not math.isfinite(v) else float(v)

    # cross-validated logistic regression, folds grouped by scene (siblings never straddle folds)
    lr_cols = ["eye_ten_max", "face_ten", "dino_roi_ten_p90", "dino_subj_vs_bg", "roi_tenengrad",
               "roi_spectral_anisotropy", "roi_edge_width_p10",
               "log_safe_shutter_ratio"]  # fmt: skip
    lr_cols += [c for c in ("topiq_nr-face@face", "topiq_nr@crop", "arniqa@crop") if c in table]
    ev = np.where(label >= 0)[0]
    x = np.array([col(c)[ev] for c in lr_cols]).T
    miss = ~np.isfinite(x)
    x = np.where(miss, np.nanmedian(x, axis=0), x)
    x = np.c_[x, miss[:, [0, 2, 7]].astype(float)]  # no-face / no-mask / no-EXIF indicators
    y = label[ev]
    groups = np.array([(recs[keys[i]]["row"] or {}).get("scene") or keys[i] for i in ev])
    oof = np.full(len(ev), np.nan)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in cv.split(x, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        oof[te] = model.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    for i, v in zip(ev, oof, strict=True):
        feats[keys[i]]["ensemble_logreg_cv_blur_prob"] = float(v)
    return {
        "two_stage_rule": {
            "large_face_branch": face_cols, "no_large_face_branch": nof_cols,
            "face_large_ratio": FACE_LARGE_RATIO, "n_large_face": int(large[label >= 0].sum()),
            "combine": "mean robust z of blur scores vs the branch's neg_keepers; no fitted "
                       "weights, but the deep model of the no-face branch is chosen in-sample",
        },
        "logreg_cv": {
            "features": lr_cols,
            "cv": "5-fold StratifiedGroupKFold by scene, out-of-fold scores; no within-scene "
                  "metric (siblings are not scored)",
        },
    }  # fmt: skip


def evaluate_suite2(frames: list[dict], feats: dict, cols: list[str]) -> dict:
    out: dict = {}
    for src in ("half", "preview"):
        table: dict = {}
        for col in cols:
            v = {var: np.array([blur_score(col, feats[s2_key(r["id"], var, src)].get(col))
                                for r in frames]) for var in VARIANTS}  # fmt: skip
            clean, bokeh = v["clean"], v["bokeh_sim"]
            okc = np.isfinite(clean)
            if okc.sum() < 5:
                continue
            thr_clean = np.nanmax(clean)
            thr_cb = np.nanmax(np.r_[clean, bokeh])
            d_bokeh = bokeh - clean
            thr_pair = np.nanmax(d_bokeh) if np.isfinite(d_bokeh).any() else float("nan")
            res: dict = {
                "bokeh_false_alarm_at_clean_max": recall_at(bokeh[np.isfinite(bokeh)], thr_clean),
                "bokeh_auc_vs_clean": auc(bokeh[np.isfinite(bokeh)], clean[okc]),
                "bokeh_median_shift": round(float(np.nanmedian(d_bokeh)), 4),
            }
            for var in DEGRADED:
                s = v[var]
                ok = np.isfinite(s)
                d = (s - clean)[ok & okc]
                res[var] = {
                    "auc_vs_clean": auc(s[ok], clean[okc]),
                    "recall_at_0_clean_fp": recall_at(s[ok], thr_clean),
                    "recall_at_0_clean_and_bokeh_fp": recall_at(s[ok], thr_cb),
                    "paired_drop_rate": round(float((d > 0).mean()), 4) if len(d) else None,
                    "paired_recall_at_0_bokeh_fa": recall_at(d, thr_pair) if len(d) else None,
                    "paired_median_shift": round(float(np.median(d)), 4) if len(d) else None,
                }
            table[col] = res
        out[src] = table
    return out


def anisotropy_suite2(frames: list[dict], feats: dict) -> dict:
    out: dict = {}
    for src in ("half", "preview"):
        for col in ("roi_spectral_anisotropy", "top_spectral_anisotropy"):
            g = {var: np.array([feats[s2_key(r["id"], var, src)].get(col, np.nan) for r in frames],
                               dtype=float) for var in VARIANTS}  # fmt: skip
            fin = lambda a: a[np.isfinite(a)]  # noqa: E731
            dirs = [feats[s2_key(r["id"], "motion_hard", src)].get(col[:3] + "_aniso_dir")
                    for r in frames]  # fmt: skip
            want = int(MOTION_ANGLE // 22.5)
            out[f"{col}@{src}"] = {
                "auc_motion_vs_defocus_all": auc(fin(np.r_[g["motion_mild"], g["motion_hard"]]),
                                                 fin(np.r_[g["defocus_mild"], g["defocus_hard"]])),
                "auc_motion_hard_vs_defocus_hard": auc(fin(g["motion_hard"]),
                                                       fin(g["defocus_hard"])),
                "auc_motion_mild_vs_defocus_mild": auc(fin(g["motion_mild"]),
                                                       fin(g["defocus_mild"])),
                "auc_motion_hard_vs_clean": auc(fin(g["motion_hard"]), fin(g["clean"])),
                "auc_motion_mild_vs_clean": auc(fin(g["motion_mild"]), fin(g["clean"])),
                "auc_motion_hard_vs_bokeh_sim": auc(fin(g["motion_hard"]), fin(g["bokeh_sim"])),
                "paired_rise_rate_motion_hard": round(float(np.nanmean(
                    g["motion_hard"] > g["clean"])), 4),
                "paired_rise_rate_defocus_hard": round(float(np.nanmean(
                    g["defocus_hard"] > g["clean"])), 4),
                "motion_hard_direction_hit_rate": round(
                    float(np.mean([d == want for d in dirs])), 4),
                "median": {var: round(float(np.nanmedian(a)), 4) for var, a in g.items()},
            }  # fmt: skip
    return out


def shutter_analysis(recs: dict, feats: dict) -> dict:
    cols = ["roi_spectral_anisotropy", "top_spectral_anisotropy", "roi_tenengrad",
            "roi_edge_width_p10", "global_tile_max"]  # fmt: skip
    out: dict = {}
    sets = {
        "slow_shutter_25": [k for k, r in recs.items() if "slow_shutter" in r["groups"]],
        "all_suite1_eval_frames": [k for k, r in recs.items() if r["groups"] != ["sibling_only"]],
    }
    for sname, keys in sets.items():
        ssr = np.array([recs[k].get("exif", {}).get("safe_shutter_ratio") or np.nan for k in keys])
        ok = np.isfinite(ssr)
        res: dict = {"n": int(ok.sum())}
        if ok.sum() >= 8:
            res["safe_shutter_ratio_quantiles_min_med_max"] = [
                round(float(q), 3) for q in np.percentile(ssr[ok], [0, 50, 100])]  # fmt: skip
            for col in cols:
                v = np.array([feats[k].get(col, np.nan) for k in keys], dtype=float)
                m = ok & np.isfinite(v)
                rho, p = stats.spearmanr(ssr[m], v[m])
                res[f"spearman_vs_{col}"] = {"rho": round(float(rho), 3), "p": round(float(p), 4)}
        out[sname] = res
    return out


def top_rows(table: dict, metric: str, n: int = 12, sub: str | None = None) -> list:
    rows = []
    for col, res in table.items():
        r = res.get(sub, {}) if sub else res
        if r.get(metric) is not None:
            rows.append((col, r[metric], r.get("roc_auc"), r.get("n_pos"), r.get("n_neg")))
    return sorted(rows, key=lambda t: (-t[1], -(t[2] or 0)))[:n]


# --------------------------------------------------------------------------- main


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, help="smoke test: cap every sample group at N frames")
    ap.add_argument("--skip-deep", action="store_true", help="classical features only")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION, 0)
    cv2.setNumThreads(4)
    for sub in ("img", "feat", "deep"):
        (CACHE / sub).mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    con = sqlite3.connect(INDEX_URI, uri=True)
    con.row_factory = sqlite3.Row

    # EXIF of every indexed frame (needed to pick high-ISO and slow-shutter samples)
    epath = CACHE / "exif.json"
    if epath.exists():
        exif = json.loads(epath.read_text(encoding="utf-8"))
    else:
        rows = con.execute("select id, src_path from photos").fetchall()
        with ThreadPoolExecutor(16) as tp:
            vals = list(tp.map(lambda r: read_exif(r["src_path"]), rows))
        exif = {str(r["id"]): v for r, v in zip(rows, vals, strict=True)}
        epath.write_text(json.dumps(exif), encoding="utf-8")
    log(f"EXIF: {sum(1 for v in exif.values() if v.get('shutter_s'))}/{len(exif)} with shutter")

    recs, notes = build_suite1(con, exif, args.limit)
    for r in recs.values():
        r["exif"] = exif.get(str(r["id"])) if r["id"] is not None else read_exif(r["path"])
        r["exif"] = r["exif"] or {}
    recs = {k: r for k, r in recs.items() if os.path.exists(r["path"])}
    counts: dict = {}
    for r in recs.values():
        for g in r["groups"]:
            counts[g] = counts.get(g, 0) + 1
    log(f"suite 1: {len(recs)} frames {counts}")
    frames2 = pick_suite2(con, args.limit)
    log(f"suite 2: {len(frames2)} sharp frames x {len(VARIANTS)} variants x 2 sources")

    # stage A: decode + classical features (DINOv2-S is the only model on the GPU here)
    load_dino()
    feats: dict = {}
    failed: list = []
    with ThreadPoolExecutor(args.workers) as tp:
        futs = {k: tp.submit(process_raw, k, r["path"]) for k, r in recs.items()}
        for i, (k, fut) in enumerate(futs.items()):
            try:
                feats[k] = fut.result()
            except Exception as e:  # noqa: BLE001 - one unreadable RAW must not abort the run
                failed.append({"key": k, "error": f"{type(e).__name__}: {e}"[:200]})
            if i % 100 == 0:
                log(f"  suite 1 features {i}/{len(futs)}")
        for i, r in enumerate(frames2):
            feats.update(run_suite2_frame(r, tp))
            log(f"  suite 2 frame {i + 1}/{len(frames2)} ({r['cat']} {r['shoot']} {r['base']})")
    dino_method = _dino.get("method")
    unload_dino()
    recs = {k: r for k, r in recs.items() if k in feats}
    for r in recs.values():
        r["siblings"] = [s for s in r["siblings"] if s in feats]
    log(f"stage A done in {time.time() - t_start:.0f}s; {len(failed)} decode failures")

    # stage B: deep models, one at a time
    profile: dict = {}
    if not args.skip_deep:
        scores, profile = run_deep(list(feats))
        for k, sc in scores.items():
            if k in feats:
                feats[k].update(sc)

    # EXIF-derived and legacy reference columns
    for k, r in recs.items():
        ssr = r["exif"].get("safe_shutter_ratio")
        feats[k]["log_safe_shutter_ratio"] = math.log(ssr) if ssr else None
        row = r["row"] or {}
        feats[k]["legacy_index_tile_max"] = row.get("tmax")
        feats[k]["legacy_index_lapvar_face"] = row.get("lface")
        feats[k]["legacy_index_cull_focus_ratio"] = row.get("focus")

    def columns(keys: list[str]) -> list[str]:
        cols: set = set()
        for k in keys:
            cols |= {c for c, v in feats[k].items() if c not in META_COLS
                     and isinstance(v, int | float)}  # fmt: skip
        return sorted(cols)

    cols1 = columns(list(recs))
    table1 = evaluate_suite1(recs, feats, cols1)
    ens = ensembles(recs, feats, table1)
    ens_cols = ["ensemble_two_stage_rule_blur_prob", "ensemble_logreg_cv_blur_prob"]
    ens_table = evaluate_suite1(recs, feats, ens_cols)
    ens_table["ensemble_logreg_cv_blur_prob"].pop("within_scene", None)
    srcs = ("half", "preview")
    s2_keys = [s2_key(r["id"], v, s) for r in frames2 for v in VARIANTS for s in srcs]
    table2 = evaluate_suite2(frames2, feats, columns(s2_keys))

    def mean_ms(name: str, keys: list[str]) -> float | None:
        v = [feats[k][name] for k in keys if feats[k].get(name) is not None]
        return round(float(np.median(v)), 1) if v else None

    half_keys = [k for k in feats if k.startswith("s1")]
    result = {
        "benchmark": "M1-B misfocus & shutter motion-blur model benchmark",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "smoke_test_limit": args.limit,
        "wall_time_s": round(time.time() - t_start),
        "conventions": {
            "blur_score": "every column is oriented so higher = more blurred (sharpness columns "
                          "negated; anisotropy / edge width / safe-shutter / blur_prob as is)",
            "flagged": "score strictly above the threshold",
            "recall_at_0_export_fpr": "threshold = most blur-like export_gold keeper",
            "recall_at_2pct_keeper_fpr": "threshold allows floor(2% of all neg_keepers) FPs",
            "within_scene": "own blur score minus the least-blurred of up to 2 same-scene "
                            "siblings (log-domain difference = ratio for classical operators)",
            "deep_inputs": "@full = whole frame capped to 1024 px; @crop = 768x768 1:1 subject "
                           "crop (main face, else DINOv2 attention centroid); @face = 1.6x face "
                           "box resampled to 512 (face model only)",
        },
        "caveats": [
            "PROVISIONAL: positives are the legacy tool's own flags (qc 'focus' = face sharpness "
            "relative to a sibling; cull reject 'focus' = tile-max ratio), so legacy_* columns and "
            "Laplacian-type relative scores are partly circular; only the 44 qc frames were "
            "eyeballed at 1:1 and all 44 come from one shoot (2026-10-18).",
            "Negatives other than exports are index-selected sharp frames (legacy sharpness above "
            "the category median), not human-verified keepers; this flatters sharpness operators.",
            "Thresholds and the ensemble are evaluated in-sample (logreg is cross-validated by "
            "scene, but on the same label set). Small n: recall at 0% FPR hinges on one keeper.",
            "No confirmed real motion-blur positives exist in the labels: motion blur is only "
            "measured on the synthetic suite 2 and via the slow-shutter EXIF correlation.",
            "Suite 2 'half' is the degraded full-res render box-binned 2x (not a LibRaw half_size "
            "decode) and 'preview' is a 1616 px INTER_AREA + JPEG q90 simulation of the embedded "
            "preview; blur is applied in linear light before the tone curve.",
            "DINOv2 saliency runs on the frame itself downscaled to 518 px, not the embedded "
            "preview file.",
            "Timings were taken while another GPU benchmark shared the card.",
        ],
        "suite1": {
            "group_counts": counts,
            "n_pos": sum(1 for r in recs.values() if r["label"] == 1),
            "n_neg_keepers": sum(1 for r in recs.values() if r["label"] == 0),
            "n_export_gold": sum(1 for r in recs.values() if r["gold"]),
            "n_with_sibling": sum(1 for r in recs.values() if r["label"] is not None
                                  and r["siblings"]),
            "n_neg_shallow_dof_f2.8_or_bokeh": None,
            "notes": notes,
            "decode_failures": failed,
            "features": table1,
            "ensembles": {"definitions": ens, "metrics": ens_table},
            "safe_shutter": shutter_analysis(recs, feats),
            "frames": [
                {"key": r["key"], "shoot": r["shoot"], "base": r["base"], "groups": r["groups"],
                 "label": r["label"], "gold": r["gold"], "siblings": r["siblings"],
                 "exif": {k: (round(v, 5) if isinstance(v, float) else v)
                          for k, v in r["exif"].items()},
                 "roi_kind": feats[r["key"]].get("roi_kind"),
                 "face_width_ratio": round(feats[r["key"]].get("face_width_ratio") or 0, 4)}
                for r in recs.values() if r["groups"] != ["sibling_only"]
            ],
        },
        "suite2": {
            "n_frames": len(frames2),
            "frames": [{"id": r["id"], "shoot": r["shoot"], "base": r["base"], "cat": r["cat"]}
                       for r in frames2],
            "degradations_full_res_px": {
                "defocus_mild": "disk r=1.5", "defocus_hard": "disk r=3.5",
                "motion_mild": "line len=4 @25deg", "motion_hard": "line len=9 @25deg",
                "bokeh_sim": "disk r=8 outside a feathered subject mask",
            },
            "features": table2,
            "spectral_anisotropy": anisotropy_suite2(frames2, feats),
        },
        "runtime": {
            "classical_ms_per_frame_half_size": {
                "rawpy_half_decode": mean_ms("ms_decode", half_keys),
                "yunet_1920": mean_ms("ms_yunet", half_keys),
                "dinov2_s_518_saliency": mean_ms("ms_dino", half_keys),
                "all_classical_operators": mean_ms("ms_classical", half_keys),
                "note": f"wall-clock inside a {args.workers}-thread pool, so upper bounds",
            },
            "dino_saliency_method": dino_method,
            "vram_cap_fraction": VRAM_FRACTION,
            "deep_models": profile,
        },
    }  # fmt: skip
    keys_eval = [k for k, r in recs.items() if r["label"] == 0]
    result["suite1"]["n_neg_shallow_dof_f2.8_or_bokeh"] = sum(
        1 for k in keys_eval
        if (recs[k]["exif"].get("fnumber") or 99) <= 2.8 or "portrait_bokeh" in recs[k]["groups"]
    )  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {args.out}")

    # console summary
    s1 = result["suite1"]
    print(f"\nSUITE 1: pos={s1['n_pos']} neg={s1['n_neg_keepers']} gold={s1['n_export_gold']}")
    for title, metric, sub in (
        ("standalone ROC-AUC", "roc_auc", None),
        ("standalone recall @ 0% export FPR", "recall_at_0_export_fpr", None),
        ("within-scene ROC-AUC", "roc_auc", "within_scene"),
        ("within-scene recall @ 0% export FPR", "recall_at_0_export_fpr", "within_scene"),
    ):
        print(f"-- top {title}")
        for col, v, a, npos, nneg in top_rows(table1 | ens_table, metric, sub=sub):
            print(f"   {col:44s} {v:.3f}  (auc {a}, n {npos}/{nneg})")
    print("\nSUITE 2 (half): AUC vs clean  d_mild d_hard m_mild m_hard | bokeh FA")
    order = sorted(table2.get("half", {}).items(),
                   key=lambda kv: -(kv[1]["defocus_mild"]["auc_vs_clean"] or 0))  # fmt: skip
    for col, res in order[:15]:
        a = [res[v]["auc_vs_clean"] for v in DEGRADED]
        print(f"   {col:44s} {a} | {res['bokeh_false_alarm_at_clean_max']}")
    for name, res in result["suite2"]["spectral_anisotropy"].items():
        print(f"   {name}: motion-vs-defocus AUC {res['auc_motion_vs_defocus_all']}")
    for name, prof in profile.items():
        print(f"   {name}: {prof}")


if __name__ == "__main__":
    main()
