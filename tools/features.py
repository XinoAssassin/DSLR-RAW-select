#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Per-image COMPONENT features for the active-learning ranker.

Adds a `features` table (one row per photos.id) to the index.sqlite that
`rawscreener.py` builds, for EVERY indexed photo with a preview -- not just finalists.
The ranker needs components that can disagree ("sharp but poorly composed"), so each
signal is stored separately; nothing here is combined into a score.

Two stages, run concurrently (CPU decode in a process pool, GPU work in this process):

  iqa   GPU, on the cached embedded preview capped at 1024 px long side
        -> topiq_nr, musiq, clipiqa          (nima / laion_aes already live in photos)
  half  CPU, rawpy half_size decode of src_path (same params as rawscreener S6)
        -> focus:    log1p Laplacian variance on the whole half image, on the sharpest and
                     median tile of a 4x4 grid (subject-focus proxy), and on the largest
                     face crop. The preview is blind to misfocus below ~1.5 full-res px;
                     half is not, so these are THE focus signals.
        -> faces:    YuNet on the half image (downscaled for detection): count, largest
                     face width in FULL-frame px, largest face area fraction, best score.
                     Eye patches (lapvar_eye_max/min) at the largest face's two YuNet eye
                     points. MAIN face = largest box (detect_faces), shared with content.
        -> exposure: mean luminance, clip_hi (>=250), clip_lo (<=5) on the half image.
        -> composition proxy: centroid of Laplacian energy on a 512 px blur-robust
                     thumbnail; distance to nearest rule-of-thirds point and to center.
                     A crude proxy, not a composition model.

  content  CPU, rawpy half_size decode again (separate stage, run with --stage content;
        `all` does not include it). MAIN subject = largest YuNet face by box area, the
        same face as the half stage's eye patches (detect_faces).
        companions / bystanders alone use people_analysis's focus-chosen subject.
        -> gaze/pose/eyes (main face >= 250 full-px wide only): mediapipe FaceLandmarker on a
                     crop of 2.2x the face width resampled to 384 px wide (EXP 5d: whole
                     images and tight variable crops both fail). gaze_offcenter = |mean iris
                     offset from the eye centre| / eye width; head_yaw/head_pitch = |angles|
                     from the facial transformation matrix; blink blendshape; ear_min;
                     lm_fit (fit success) and lm_disagree (YuNet vs mediapipe 5-point
                     distance / face width; mediapipe exposes no presence score).
        -> extraneous people: other faces >= 25% of the main face width: count, largest
                     relative width, relative face-crop sharpness of the sharpest one,
                     count whose centre is in the central 60% of the frame.
        -> obstruction proxy: YuNet score of the main face; occluder_frac = fraction of the
                     face box whose local |Laplacian| (face resampled to 256 px) exceeds 6x
                     the sharper eye patch's level -- a sharp prop in front of a soft face.
        All content columns stay NULL when there is no face.

Every half / content (re)run writes the stage's FULL column set, NULL for what it did not
compute this time, so values from an earlier run cannot survive a recompute.

Idempotent per stage: a stage is skipped for a row once its marker column is non-null
(`topiq_nr` for iqa, `half_ok` for half, `content_v` for content, `pdet_v` / `person_v` for
person). Failures are recorded so they are not retried on every run: half_ok=0, content_v=0,
pdet_v=0, person_v=0; iqa has no marker of its own (topiq_nr is a feature), so its failed ids
are kept in meta['features_iqa_failed'] (JSON list). Each run prints how many earlier failures
it skipped; --retry-failed retries them.

Usage:
    python tools/features.py --cache <dir> [--shoot X] [--limit N] [--workers 6]
                             [--stage all|iqa|half|content|person] [--retry-failed]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor

try:  # GBK console on this box
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
YUNET_CANDIDATES = [
    os.path.join(os.path.dirname(HERE), "tmp", "yunet.onnx"),
    os.path.join(os.environ.get("TEMP", ""), "yunet.onnx"),
    r"C:\Users\phnjs\AppData\Local\Temp\yunet.onnx",
]

IQA_CAP = 1024          # AGENTS.md: transformer IQA OOMs uncapped (39 GB on 8K)
FACE_DET_LONG = 1920    # YuNet input long side (half is ~3984): 60 full-px faces ~ 14 px here
FACE_SCORE = 0.6        # same threshold as the EXP 5 face scans
GRID = 4
COMMIT_EVERY = 50

# libraw sizes.flip -> preview rotation (the preview JPEG carries no orientation).
# Mirrors rawscreener.ORIENT_ROT; rawpy.postprocess already orients the half image.
ORIENT_ROT = {0: None, 3: 2, 5: -1, 6: 1}

# column -> SQL type. All features are REAL (counts included) so the ranker can treat
# the table as one numeric matrix.
COLUMNS = [
    # iqa stage (preview, 1024 cap)
    ("topiq_nr", "REAL"), ("musiq", "REAL"), ("clipiqa", "REAL"),
    ("t_iqa_f", "REAL"),
    # half stage
    ("half_ok", "REAL"), ("half_w", "REAL"), ("half_h", "REAL"),
    ("lapvar_half_log", "REAL"),        # log1p var(Laplacian), whole half image
    ("lapvar_half_tile_max", "REAL"),   # log1p, sharpest of 4x4 tiles
    ("lapvar_half_tile_med", "REAL"),   # log1p, median tile (tile_max - tile_med = isolation)
    ("tile_max_cx", "REAL"), ("tile_max_cy", "REAL"),   # sharpest tile centre, 0..1
    ("lapvar_face", "REAL"),            # log1p, largest face crop; NULL if no face
    # log1p var(Laplacian) on a small patch around each YuNet eye landmark (radius 0.12 x face
    # width), sharper / softer eye. The whole-face crop is fooled by sharp props and hair near the
    # face (2025-05-17 _NJS2637-2642: face crop ranked a soft frame 3rd of 6; eye patches separate
    # the 4 soft frames, 8.7-10.3, from the 2 sharp ones, 30.6-34.2). NULL if no face.
    ("lapvar_eye_max", "REAL"), ("lapvar_eye_min", "REAL"),
    ("eyes_v", "REAL"),                 # set when the eye-patch features were computed
    ("face_count", "REAL"),
    ("face_max_px", "REAL"),            # largest face width, FULL-frame px; 0 if none
    ("face_area_frac", "REAL"),         # largest face area / frame area; 0 if none
    ("face_score_max", "REAL"),         # YuNet confidence of best face; NULL if none
    ("face_cx", "REAL"), ("face_cy", "REAL"),          # largest face centre, 0..1
    ("mean_half", "REAL"), ("clip_hi_half", "REAL"), ("clip_lo_half", "REAL"),
    ("subj_cx", "REAL"), ("subj_cy", "REAL"),          # Laplacian-energy centroid, 0..1
    ("subj_thirds_dist", "REAL"),       # dist to nearest thirds point (frame-diag units)
    ("subj_center_dist", "REAL"),       # dist to frame centre (frame-diag units)
    ("t_half_f", "REAL"),
    # content stage (rawpy half decode; MAIN subject = largest YuNet face). See _content_worker.
    # gaze / pose / eyes: mediapipe FaceLandmarker, only for main faces >= LM_MIN_FACE_PX wide
    ("gaze_offcenter", "REAL"),   # |mean iris offset from eye centre| / eye width; low = at camera
    ("head_yaw", "REAL"),         # |yaw| degrees from the facial transformation matrix
    ("head_pitch", "REAL"),       # |pitch| degrees
    ("blink", "REAL"),            # mean eyeBlinkLeft/Right blendshape, 0..1
    ("ear_min", "REAL"),          # min 6-point eye aspect ratio of the two eyes
    ("lm_fit", "REAL"),           # 1 = landmarker fitted the main face, 0 = it failed (big face)
    ("lm_disagree", "REAL"),      # YuNet vs mediapipe 5-point distance / face width (fit quality)
    # extraneous people (any main face)
    ("other_faces", "REAL"),          # other faces >= 25% of main face width
    ("other_face_max_rel", "REAL"),   # largest other face width / main face width; 0 if none
    ("other_face_sharp_rel", "REAL"), # log1p lapvar(sharpest other face) / same for main; 0 if none
    ("other_faces_central", "REAL"),  # of those, centre inside the central 60% of the frame
    # companions vs unrelated-but-eye-catching people (user's definition, 2026-10-14: some
    # multi-person shots are intended; other people completely unrelated to the subject but
    # eye-catching are the problem). Per other face >= BYST_MIN_REL of the main face:
    #   relatedness = similar size x similar focus (same plane) x near the main face
    #   eye-catch   = relative size x relative sharpness x facing camera x not cut by the edge
    ("companions", "REAL"),           # faces chained to the main face (similar size + focus, nearby)
    ("bystanders", "REAL"),           # other faces >= BYST_MIN_REL not chained to the main face
    ("bystander_salience", "REAL"),   # max over faces of (1 - relatedness) x eye-catch; 0 if none
    ("bystander_lookcam", "REAL"),    # unrelated faces facing the camera with eye-catch >= 0.3
    ("main_yaw5", "REAL"),            # |yaw| proxy of the main face from YuNet 5 points (0 = frontal)
    ("people_v", "REAL"),             # marker = PEOPLE_V (see there)
    # obstruction of the main face
    ("main_face_score", "REAL"),      # YuNet confidence of the main (largest) face
    ("occluder_frac", "REAL"),        # frac of face-box px with local |Lap| > OCC_K x eye-patch level
    ("content_v", "REAL"),            # marker: 1 = done, 0 = decode failed
    ("t_content_f", "REAL"),
    # person stage (--stage person): torchvision Keypoint R-CNN persons on the preview (pass A,
    # GPU; boxes + 17 COCO keypoints in the `persons` table) + head-region sharpness on the
    # rawpy half decode (pass B, CPU pool). MAIN = the person in focus. See person_analysis.
    ("p_count", "REAL"),          # persons with score >= P_SCORE and height >= P_MIN_H
    ("p_main_h", "REAL"),         # main person box height / frame height
    ("p_main_sharp", "REAL"),     # log1p var(Laplacian) of main's head box at HEAD_W px
    ("p_main_facing", "REAL"),    # 1 = nose + both eyes visible, 0.5 = profile, 0 = away
    ("p_companions", "REAL"),     # persons chained to main (similar height, focus, nearby)
    ("p_bystanders", "REAL"),     # other persons >= BYST_H_REL of main's height
    ("p_byst_salience", "REAL"),  # max bystander eye-catch; 0 if none
    ("p_byst_lookcam", "REAL"),   # bystanders facing the camera with eye-catch >= LOOK_MIN
    ("p_byst_central", "REAL"),   # bystanders whose box centre is in the central 60%
    ("pdet_v", "REAL"),           # marker: pass A done (value = detector version)
    ("person_v", "REAL"),         # marker: pass B done (value = PERSON_V; 0 = decode failed)
    ("t_pdet_f", "REAL"), ("t_person_f", "REAL"),
]

LM_MIN_FACE_PX = 250     # full-frame px; measured (EXP 5d) below this landmark fits are unreliable
LM_WORK = 384            # fixed working width of the face crop fed to mediapipe
LM_MARGIN = 1.1          # crop half-width = LM_MARGIN x max(face w, h)  (EXP 5d framing)
LM_ASPECT = 1.3          # crop height / width
OTHER_MIN_REL = 0.25     # other faces smaller than this fraction of the main face are ignored
BYST_MIN_REL = 0.15      # faces smaller than this fraction of the main face are ignored
OCC_K = 6.0              # "much sharper than the eyes" factor for the occluder proxy
OCC_W = 256              # face width the occluder map is computed at (scale + noise normalisation)
EAR_PTS = {"r": (33, 160, 158, 133, 153, 144), "l": (362, 385, 387, 263, 373, 380)}
# content-stage version (people_v marker); frames below it are recomputed. 2 = focus-based main
# subject for every content column; 3 = landmarks / occluder / other faces back on the largest
# face (the half stage's eye-patch face; v2 gated half's eye patches with another face's blink and
# yaw) and every content column rewritten on each run (v2 kept stale landmark values when the main
# face changed: 2 of 40 sampled frames, 2026-10-15)
PEOPLE_V = 3.0
CONTENT_COLS = [c for c, _ in COLUMNS[COLUMNS.index(("gaze_offcenter", "REAL")):
                                       COLUMNS.index(("content_v", "REAL"))]]
HALF_COLS = [c for c, _ in COLUMNS[COLUMNS.index(("half_ok", "REAL")):
                                    COLUMNS.index(("t_half_f", "REAL"))]]
# Each stage writes its FULL column set on every (re)run -- NULL for what it did not compute this
# time -- so a value from an earlier run (e.g. a face that is no longer found) cannot survive.


def find_yunet():
    for p in YUNET_CANDIDATES:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("yunet.onnx not found in: " + ", ".join(YUNET_CANDIDATES))


def ensure_table(con):
    con.execute("""CREATE TABLE IF NOT EXISTS features (
                     id INTEGER PRIMARY KEY REFERENCES photos(id))""")
    have = {r[1] for r in con.execute("PRAGMA table_info(features)")}
    for name, typ in COLUMNS:
        if name not in have:
            con.execute(f"ALTER TABLE features ADD COLUMN {name} {typ}")
    con.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")   # as rawscreener
    con.commit()


IQA_FAILED = "features_iqa_failed"     # meta key: JSON list of photo ids the iqa stage failed on


def iqa_failed(con):
    r = con.execute("SELECT v FROM meta WHERE k=?", (IQA_FAILED,)).fetchone()
    return set(json.loads(r[0])) if r and r[0] else set()


def save_iqa_failed(con, ids):
    con.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (IQA_FAILED, json.dumps(sorted(ids))))


def report_skipped(con, stage, where, params, cond, extra=()):
    """Print how many earlier failures of `stage` (rows matching cond) this run skips."""
    n = con.execute(f"""SELECT COUNT(*) FROM photos p LEFT JOIN features f ON f.id=p.id
                        WHERE {where} AND {cond}""", (*params, *extra)).fetchone()[0]
    if n:
        print(f"features: {stage}: skipping {n} frames that failed before (--retry-failed retries them)")


def upsert(con, pid, vals: dict):
    cols = list(vals)
    q = (f"INSERT INTO features(id,{','.join(cols)}) VALUES(?{',?' * len(cols)}) "
         f"ON CONFLICT(id) DO UPDATE SET " + ",".join(f"{c}=excluded.{c}" for c in cols))
    con.execute(q, (pid, *[vals[c] for c in cols]))


# ===========================================================================
# half stage -- runs in worker processes
# ===========================================================================

_DET = None


def _init_worker(yunet_path):
    global _DET
    import cv2
    cv2.setNumThreads(1)      # 6 processes; don't let each spawn 32 threads
    _DET = (yunet_path, None)


def _thirds_dist(cx, cy, w, h):
    diag = math.hypot(w, h)
    pts = [(a * w, b * h) for a in (1 / 3, 2 / 3) for b in (1 / 3, 2 / 3)]
    x, y = cx * w, cy * h
    d3 = min(math.hypot(x - px, y - py) for px, py in pts) / diag
    dc = math.hypot(x - w / 2, y - h / 2) / diag
    return d3, dc


def detect_faces(rgb):
    """YuNet on the half image downscaled to FACE_DET_LONG -> (faces, ds, dw, dh).
    faces: YuNet rows in detection coords (scale ds of rgb), sorted LARGEST BOX AREA FIRST
    (stable, so equal areas keep detector order); [] if none. The half and content stages both
    call this, so faces[0] -- the MAIN face of both stages -- is the same face: the eye patches
    (half) and the landmark gate blink / yaw / lm_fit (content) describe one face."""
    import cv2
    global _DET
    h, w = rgb.shape[:2]
    ypath, det = _DET
    ds = min(1.0, FACE_DET_LONG / max(h, w))
    dw, dh = max(1, int(round(w * ds))), max(1, int(round(h * ds)))
    small = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA) if ds < 1 else rgb
    small = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    if det is None:
        det = cv2.FaceDetectorYN.create(ypath, "", (dw, dh), FACE_SCORE, 0.3, 5000)
        _DET = (ypath, det)
    det.setInputSize((dw, dh))
    _, faces = det.detect(small)
    if faces is None or not len(faces):
        return [], ds, dw, dh
    return sorted(faces, key=lambda r: -float(r[2] * r[3])), ds, dw, dh


def _decode_half(src):
    """The rawpy half_size decode both RAW stages work on (~240 ms for an A7R3 ARW). Identical
    params to rawscreener S6, so lapvar_half_log ~ log1p(photos.lapvar_half)."""
    import rawpy
    with rawpy.imread(src) as raw:
        return raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)


def _half_worker(args, rgb=None):
    """half stage for one frame; `rgb` = an already decoded half image (shared decode), else
    the RAW is decoded here. Only reads rgb."""
    pid, src = args
    t0 = time.time()
    try:
        import cv2
        import numpy as np
        if rgb is None:
            rgb = _decode_half(src)
        h, w = rgb.shape[:2]
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        out = dict.fromkeys(HALF_COLS)
        out.update({"half_ok": 1.0, "half_w": float(w), "half_h": float(h)})

        lap = cv2.Laplacian(g, cv2.CV_32F)
        out["lapvar_half_log"] = math.log1p(float(lap.var()))
        tiles = []
        for i in range(GRID):
            for j in range(GRID):
                y0, y1 = h * i // GRID, h * (i + 1) // GRID
                x0, x1 = w * j // GRID, w * (j + 1) // GRID
                tiles.append((float(lap[y0:y1, x0:x1].var()), (j + 0.5) / GRID, (i + 0.5) / GRID))
        tv = sorted(t[0] for t in tiles)
        best = max(tiles, key=lambda t: t[0])
        out["lapvar_half_tile_max"] = math.log1p(best[0])
        out["lapvar_half_tile_med"] = math.log1p(0.5 * (tv[len(tv) // 2 - 1] + tv[len(tv) // 2]))
        out["tile_max_cx"], out["tile_max_cy"] = best[1], best[2]
        del lap

        out["mean_half"] = float(g.mean())
        out["clip_hi_half"] = float((g >= 250).mean())
        out["clip_lo_half"] = float((g <= 5).mean())

        # composition proxy: Laplacian-energy centroid on a small, smoothed thumbnail
        s = 512 / max(h, w)
        th = cv2.resize(g, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        th = cv2.GaussianBlur(th, (3, 3), 0)
        e = np.abs(cv2.Laplacian(th, cv2.CV_32F))
        e = cv2.GaussianBlur(e, (0, 0), 4) ** 2
        tot = float(e.sum())
        if tot > 0:
            ys, xs = np.mgrid[0:e.shape[0], 0:e.shape[1]]
            cx = float((e * xs).sum() / tot + 0.5) / e.shape[1]
            cy = float((e * ys).sum() / tot + 0.5) / e.shape[0]
            out["subj_cx"], out["subj_cy"] = cx, cy
            out["subj_thirds_dist"], out["subj_center_dist"] = _thirds_dist(cx, cy, w, h)

        # faces: YuNet on a downscaled copy of the half image; main face = largest box
        # (detect_faces), the same face the content stage fits landmarks to
        faces, ds, _, _ = detect_faces(rgb)
        del rgb
        n = len(faces)
        out["face_count"] = float(n)
        if n:
            f = faces[0]
            fx, fy, fw, fh = (float(v) / ds for v in f[:4])     # half-image px
            out["face_max_px"] = fw * 2.0                         # full frame = half x 2
            out["face_area_frac"] = (fw * fh) / float(w * h)
            out["face_score_max"] = float(max(r[-1] for r in faces))
            out["face_cx"] = (fx + fw / 2) / w
            out["face_cy"] = (fy + fh / 2) / h
            x0, y0 = max(0, int(fx)), max(0, int(fy))
            x1, y1 = min(w, int(fx + fw)), min(h, int(fy + fh))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                crop = g[y0:y1, x0:x1]
                out["lapvar_face"] = math.log1p(float(cv2.Laplacian(crop, cv2.CV_32F).var()))
            r = max(12, int(fw * 0.12))
            eyes = []
            for ex, ey in ((f[4], f[5]), (f[6], f[7])):
                cx, cy = int(float(ex) / ds), int(float(ey) / ds)
                patch = g[max(0, cy - r): cy + r, max(0, cx - r): cx + r]
                if patch.shape[0] >= 8 and patch.shape[1] >= 8:
                    eyes.append(math.log1p(float(cv2.Laplacian(patch, cv2.CV_32F).var())))
            if eyes:
                out["lapvar_eye_max"], out["lapvar_eye_min"] = max(eyes), min(eyes)
        else:
            out["face_max_px"] = 0.0
            out["face_area_frac"] = 0.0
        out["eyes_v"] = 1.0
        out["t_half_f"] = time.time() - t0
        return pid, out, None
    except Exception as e:
        return (pid, {**dict.fromkeys(HALF_COLS), "half_ok": 0.0, "t_half_f": time.time() - t0},
                f"{type(e).__name__}: {e}")


# ===========================================================================
# content stage -- runs in worker processes
# ===========================================================================

_LM = None


def _init_content_worker(yunet_path, task_path):
    global _DET, _LM
    import cv2
    cv2.setNumThreads(1)
    _DET = (yunet_path, None)
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    _LM = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=task_path),
        running_mode=vision.RunningMode.IMAGE, num_faces=1,
        min_face_detection_confidence=0.2, min_face_presence_confidence=0.2,
        min_tracking_confidence=0.2, output_face_blendshapes=True,
        output_facial_transformation_matrixes=True))


def find_landmarker():
    p = os.path.join(os.path.dirname(HERE), "tmp", "face_landmarker.task")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return p


def _ear(P, side):
    import numpy as np
    p1, p2, p3, p4, p5, p6 = (P[i] for i in EAR_PTS[side])
    hz = np.linalg.norm(p1 - p4)
    if hz < 1e-9:
        return float("nan")
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * hz))


def _landmarks(rgb, f, ds):
    """mediapipe on a fixed-size crop of YuNet face f (detector coords, scale ds vs rgb).
    Returns a dict of gaze/pose/eye features, or {"lm_fit": 0.0} if no face was fitted."""
    import cv2
    import numpy as np
    import mediapipe as mp
    h, w = rgb.shape[:2]
    fx, fy, fw, fh = (float(v) / ds for v in f[:4])
    cx, cy = fx + fw / 2, fy + fh / 2
    hw = max(fw, fh) * LM_MARGIN
    hh = hw * LM_ASPECT
    x0, x1 = int(max(0, cx - hw)), int(min(w, cx + hw))
    y0, y1 = int(max(0, cy - hh)), int(min(h, cy + hh))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return {"lm_fit": 0.0}
    s = LM_WORK / (x1 - x0)                  # isotropic resample: keep the face undistorted
    cw, ch = LM_WORK, max(16, int(round((y1 - y0) * s)))
    crop = cv2.resize(rgb[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    res = _LM.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
    if not res.face_landmarks:
        return {"lm_fit": 0.0}
    P = np.array([[p.x * cw, p.y * ch] for p in res.face_landmarks[0]])   # crop px, isotropic
    out = {"lm_fit": 1.0}
    out["ear_min"] = float(np.nanmin([_ear(P, "r"), _ear(P, "l")]))
    if res.face_blendshapes:
        bs = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
        out["blink"] = 0.5 * (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0))
    if len(P) >= 478:                         # iris landmarks present
        offs = []
        for c1, c2, up, lo, iris in ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473)):
            ew = np.linalg.norm(P[c1] - P[c2])
            if ew < 1e-6:
                continue
            dx = (P[iris][0] - 0.5 * (P[c1][0] + P[c2][0])) / ew
            dy = (P[iris][1] - 0.5 * (P[up][1] + P[lo][1])) / ew
            offs.append((dx, dy))
        if offs:
            m = np.mean(offs, axis=0)         # conjugate gaze: both eyes move together
            out["gaze_offcenter"] = float(np.hypot(m[0], m[1]))
    if res.facial_transformation_matrixes:
        R = np.asarray(res.facial_transformation_matrixes[0])[:3, :3]
        R = R / np.cbrt(max(abs(np.linalg.det(R)), 1e-12))
        out["head_yaw"] = abs(math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0])))))
        out["head_pitch"] = abs(math.degrees(math.atan2(R[2, 1], R[2, 2])))
    # agreement of YuNet's 5 points with the mediapipe equivalents (occlusion / bad-fit proxy)
    yn = np.array([[float(f[4 + 2 * k]) / ds, float(f[5 + 2 * k]) / ds] for k in range(5)])
    yn = (yn - [x0, y0]) * s
    mpp = np.array([0.5 * (P[33] + P[133]), 0.5 * (P[362] + P[263]), P[1], P[61], P[291]])
    # match eyes and mouth corners by x order (left/right naming differs between models)
    yn_e, mp_e = yn[:2][np.argsort(yn[:2, 0])], mpp[:2][np.argsort(mpp[:2, 0])]
    yn_m, mp_m = yn[3:][np.argsort(yn[3:, 0])], mpp[3:][np.argsort(mpp[3:, 0])]
    d = np.r_[np.linalg.norm(yn_e - mp_e, axis=1), np.linalg.norm(yn[2] - mpp[2]),
              np.linalg.norm(yn_m - mp_m, axis=1)]
    out["lm_disagree"] = float(d.mean() / max(fw * s, 1e-6))
    return out


def people_analysis(faces, g, ds, w, h):
    """Main subject, companions and unrelated-but-eye-catching people from YuNet faces.

    faces: YuNet rows in detection coords (scale ds of the half image); g: half-res grey.
    Returns (main_index, per_face, agg). Shared by the content stage and tmp/people_review.py.

    Main subject = the face the photographer focused on: sharpest face first, then size and
    centrality. "Largest face" picked an edge bystander over a sharp, central cosplayer and
    random edge members of group photos (2025 review sheet, 2026-10-14).
    Companions = faces chained to the main face through neighbours of similar size (0.6-1.67x),
    similar focus (|dlog lapvar| < 0.6) and proximity (< 2.5 face widths): a 40-person group row
    stays one group. Everything else >= BYST_MIN_REL of the main face is a bystander, scored by
    eye-catch = relative size x relative sharpness x facing camera x centrality x not cut off.

    KNOWN LIMITS (2025 review sheets, 2026-10-14) -- treat these columns as a weak heuristic:
    sharpness of very small face crops is noisy, so a tiny face can win "main"; when the
    subject's face is not visible (turned away, profile, mask) a spectator becomes "main";
    group photos fail to chain because small-face focus is too noisy; crowds behind a
    subject can chain into "companions". A person detector + focus map would be needed to
    find the subject reliably.
    """
    import numpy as np
    import cv2
    diag = math.hypot(w, h) / 2
    M = []
    for r in faces:
        x, y, bw, bh = (float(v) / ds for v in r[:4])
        x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(w, int(x + bw)), min(h, int(y + bh))
        lap = (math.log1p(float(cv2.Laplacian(g[y0:y1, x0:x1], cv2.CV_32F).var()))
               if x1 - x0 >= 8 and y1 - y0 >= 8 else float("nan"))
        cx, cy = x + bw / 2, y + bh / 2
        ex = (float(r[4]) + float(r[6])) / 2
        gap = abs(float(r[6]) - float(r[4]))
        yaw = abs(float(r[8]) - ex) / gap if gap > 1 else float("nan")
        M.append({"w": bw, "lap": lap, "cx": cx, "cy": cy,
                  "cdist": min(1.0, math.hypot(cx - w / 2, cy - h / 2) / diag),
                  "yaw": yaw, "facing": bool(np.isfinite(yaw) and yaw < 0.15),
                  "cut": x0 <= 1 or y0 <= 1 or x1 >= w - 1 or y1 >= h - 1})
    maxw = max(m["w"] for m in M)
    lmax = max((m["lap"] for m in M if np.isfinite(m["lap"])), default=0.0)
    score = [((m["lap"] - lmax) if np.isfinite(m["lap"]) else -3.0)
             + 0.5 * math.log(m["w"] / maxw) - 1.0 * m["cdist"] for m in M]
    main = int(np.argmax(score))
    mm = M[main]
    keep = [i for i in range(len(M)) if i == main or M[i]["w"] >= BYST_MIN_REL * mm["w"]]

    def linked(i, j):
        a, b = M[i], M[j]
        r = a["w"] / b["w"]
        dl = abs(a["lap"] - b["lap"]) if np.isfinite(a["lap"]) and np.isfinite(b["lap"]) else 0.0
        return (0.6 <= r <= 1.67 and dl < 0.6
                and math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]) < 2.5 * max(a["w"], b["w"]))

    group, frontier = {main}, [main]
    while frontier:
        i = frontier.pop()
        for j in keep:
            if j not in group and linked(i, j):
                group.add(j)
                frontier.append(j)
    per, sal, look = [], 0.0, 0
    for i in keep:
        if i == main:
            per.append(("main", 1.0))
            continue
        if i in group:
            per.append(("comp", 0.0))
            continue
        m = M[i]
        dfoc = (m["lap"] - mm["lap"]) if np.isfinite(m["lap"]) and np.isfinite(mm["lap"]) else 0.0
        catch = (min(2.0, m["w"] / mm["w"]) * math.exp(max(-2.0, min(1.5, dfoc)))
                 * (1.5 if m["facing"] else 1.0) * (0.7 if m["cut"] else 1.0) * (1.2 - 0.4 * m["cdist"]))
        per.append(("byst", catch))
        sal = max(sal, catch)
        look += int(m["facing"] and catch >= 0.3)
    agg = {"companions": float(len(group) - 1), "bystanders": float(len(keep) - len(group)),
           "bystander_salience": sal, "bystander_lookcam": float(look),
           "main_yaw5": mm["yaw"]}
    return main, dict(zip(keep, per)), agg


def _content_worker(args, rgb=None):
    """Content features of the MAIN face on the rawpy half decode. MAIN = the largest YuNet face
    by box area (detect_faces) -- the same face the half stage takes the eye patches from, so the
    eye-focus gate (lm_fit, blink, head_yaw) and lapvar_eye_* describe one face. Only the shelved
    companion/bystander aggregates use people_analysis's own focus-chosen subject.
    All columns stay NULL when there is no face (the ranker treats missing as burst average)."""
    pid, src = args
    t0 = time.time()
    try:
        import cv2
        import numpy as np
        if rgb is None:
            rgb = _decode_half(src)
        h, w = rgb.shape[:2]
        out = dict.fromkeys(CONTENT_COLS)          # full column set: no stale values survive
        out["content_v"] = 1.0
        faces, ds, dw, dh = detect_faces(rgb)      # largest first
        if not faces:
            out["people_v"] = PEOPLE_V     # done: no face, so the people columns stay NULL
            out["t_content_f"] = time.time() - t0
            return pid, out, None
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # The landmark / occluder / other-face measures stay on the largest face. people_analysis
        # picks the face in focus as its subject; choosing the face to measure by its sharpness
        # would make the eye-focus measure circular (a soft subject loses "main" to a sharp
        # bystander), and its pick is unreliable (see its KNOWN LIMITS).
        _, _, pagg = people_analysis(faces, g, ds, w, h)
        f = faces[0]
        mw = float(f[2]) / ds                                   # main face width, half px
        out["main_face_score"] = float(f[-1])

        def box(r):
            x, y, bw, bh = (float(v) / ds for v in r[:4])
            return (max(0, int(x)), max(0, int(y)), min(w, int(x + bw)), min(h, int(y + bh)))

        def face_lap(r):
            x0, y0, x1, y1 = box(r)
            if x1 - x0 < 8 or y1 - y0 < 8:
                return float("nan")
            return math.log1p(float(cv2.Laplacian(g[y0:y1, x0:x1], cv2.CV_32F).var()))

        # --- extraneous people -------------------------------------------------------
        others = [r for r in faces[1:] if float(r[2]) / ds >= OTHER_MIN_REL * mw]
        out["other_faces"] = float(len(others))
        out["other_face_max_rel"] = max((float(r[2]) / ds / mw for r in others), default=0.0)
        cen = 0
        for r in others:
            ocx = (float(r[0]) + float(r[2]) / 2) / dw
            ocy = (float(r[1]) + float(r[3]) / 2) / dh
            cen += int(0.2 <= ocx <= 0.8 and 0.2 <= ocy <= 0.8)
        out["other_faces_central"] = float(cen)
        main_lap = face_lap(f)
        if others and np.isfinite(main_lap) and main_lap > 0:
            ol = [v for v in (face_lap(r) for r in others) if np.isfinite(v)]
            out["other_face_sharp_rel"] = max(ol) / main_lap if ol else 0.0
        else:
            out["other_face_sharp_rel"] = 0.0

        # --- companions vs unrelated, eye-catching people ------------------------------
        out.update(pagg)
        out["people_v"] = PEOPLE_V     # focus-based main subject + chained companions

        # --- foreground occluder proxy -----------------------------------------------
        # Local sharpness map = Gaussian-smoothed |Laplacian|. Reference = its mean over the
        # sharper YuNet eye patch. A face that is itself in focus has its eyes among the
        # sharpest things in the box, so few px exceed OCC_K x the eye level; a sharp prop
        # (stick, hand, hair strand, mic) in front of a soft face does.
        # The box (+15% pad) is first resampled so the face is OCC_W px wide: at native half
        # res the Laplacian of a dark, soft face is pure sensor noise (eye level ~ median of
        # the box on _NJS2637), so nothing could stand out. Measured on the 2025-05-17
        # _NJS2636-2642 burst: stick frame 2637 0.018, sharp frames 2641/2642 0.004/0.006,
        # soft clean frames 2639/2640 0.000/0.002. Weak separation -- it is a proxy.
        x0, y0, x1, y1 = box(f)
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            pad = int(0.15 * mw)
            X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
            X1, Y1 = min(w, x1 + pad), min(h, y1 + pad)
            S = OCC_W / mw
            sub = cv2.resize(g[Y0:Y1, X0:X1], (max(8, int((X1 - X0) * S)), max(8, int((Y1 - Y0) * S))),
                             interpolation=cv2.INTER_AREA if S < 1 else cv2.INTER_LINEAR)
            E = cv2.GaussianBlur(np.abs(cv2.Laplacian(sub, cv2.CV_32F)), (0, 0), 3.0)
            r = int(OCC_W * 0.12)
            eye_lv = []
            for k in (0, 1):
                ex = int((float(f[4 + 2 * k]) / ds - X0) * S)
                ey = int((float(f[5 + 2 * k]) / ds - Y0) * S)
                p = E[max(0, ey - r): ey + r, max(0, ex - r): ex + r]
                if p.size >= 64:
                    eye_lv.append(float(p.mean()))
            inner = E[int((y0 - Y0) * S): int((y1 - Y0) * S), int((x0 - X0) * S): int((x1 - X0) * S)]
            if eye_lv and max(eye_lv) > 1e-6 and inner.size:
                out["occluder_frac"] = float((inner > OCC_K * max(eye_lv)).mean())

        # --- gaze / pose / eyes (big faces only) -------------------------------------
        if mw * 2.0 >= LM_MIN_FACE_PX:
            out.update(_landmarks(rgb, f, ds))
        out["t_content_f"] = time.time() - t0
        return pid, out, None
    except Exception as e:
        return (pid, {**dict.fromkeys(CONTENT_COLS), "content_v": 0.0, "t_content_f": time.time() - t0},
                f"{type(e).__name__}: {e}")


def _half_content_worker(args):
    """half and/or content for one frame from ONE half decode. Decoding is ~55% of the half
    worker and ~68% of the content worker (measured 2026-10-31: 241 ms decode, 439 ms half,
    356 ms content), so running both off one decode saves ~30% of their CPU time.
    Returns (pid, (half_vals, err) | None, (content_vals, err) | None)."""
    pid, src, do_half, do_content = args
    t0 = time.time()
    try:
        rgb = _decode_half(src)
    except Exception as e:
        err, dt = f"{type(e).__name__}: {e}", time.time() - t0
        return (pid,
                ({**dict.fromkeys(HALF_COLS), "half_ok": 0.0, "t_half_f": dt}, err) if do_half else None,
                ({**dict.fromkeys(CONTENT_COLS), "content_v": 0.0, "t_content_f": dt}, err) if do_content else None)
    t_dec = time.time() - t0
    h = c = None
    if do_half:
        _, vals, err = _half_worker((pid, src), rgb)
        vals["t_half_f"] = (vals.get("t_half_f") or 0.0) + t_dec      # the decode is charged to half
        h = (vals, err)
    if do_content:
        _, vals, err = _content_worker((pid, src), rgb)
        if not do_half:
            vals["t_content_f"] = (vals.get("t_content_f") or 0.0) + t_dec
        c = (vals, err)
    return pid, h, c


# ===========================================================================
# iqa stage -- GPU, main process
# ===========================================================================

class IQA:
    NAMES = ("topiq_nr", "musiq", "clipiqa")

    def __init__(self):
        import torch
        import pyiqa
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if self.dev == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.80, 0)
            torch.cuda.empty_cache()
        self.models = {n: pyiqa.create_metric(n, device=self.dev) for n in self.NAMES}

    def load(self, cpath, orient):
        import cv2
        img = cv2.imread(cpath, cv2.IMREAD_COLOR)
        if img is None:
            return None
        k = ORIENT_ROT.get(int(orient or 0))
        if k in (1, -1):
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if k == 1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif k == 2:
            img = cv2.rotate(img, cv2.ROTATE_180)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        s = min(1.0, IQA_CAP / max(h, w))
        if s < 1.0:
            rgb = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return rgb

    def __call__(self, rgb):
        torch = self.torch
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.dev) / 255.0
        with torch.no_grad():
            r = {n: float(m(t).item()) for n, m in self.models.items()}
        del t
        return r


# ===========================================================================
# person stage -- pass A (GPU person detection on the preview) + pass B (CPU head sharpness)
# ===========================================================================
#
# Why a person detector: people_analysis (YuNet faces) cannot see a subject whose face is not
# visible (turned away, profile, mask, small) -- common in this user's event/cosplay work.
# Detector: torchvision keypointrcnn_resnet50_fpn, COCO_V1 weights (226 MB, person box AP 54.6,
# keypoint AP 65.0). Chosen over maskrcnn_resnet50_fpn because the 17 keypoints give exactly what
# the classification needs -- a head box from nose/eyes/ears and a facing-camera test (nose + both
# eyes = facing; ears/shoulders without eyes = turned away) -- while a mask adds nothing here.
#
# The `persons` table holds every detection (score >= P_STORE_SCORE, height >= P_STORE_H), box and
# keypoints normalised to the oriented frame (0..1), so review tools can redraw them on either the
# preview or the half decode. Pass B adds head_lap per person; the classification itself
# (person_analysis) is a pure function of that table + features.tile_max_cx/cy, so changing the
# heuristic (bump PERSON_V) re-classifies every frame in seconds without decoding again.

PDET_V = 1.0             # detector / storage version (pdet_v marker)
PERSON_V = 1.0           # classification version (person_v marker); bump to re-classify
P_STORE_SCORE = 0.5      # stored detections (loose -- review tools can show near misses)
P_STORE_H = 0.03
P_SCORE = 0.7            # persons used by the classification
P_MIN_H = 0.05           # box height / frame height
P_DET_MIN = 1080         # detector input short side: the preview's native 1080 (not 800)
P_DET_MAX = 1700
P_BATCH = 4
KP_T = 2.0               # keypoint "visible" threshold on torchvision keypoint logit scores
HEAD_W = 96              # head box is resampled to this width before the Laplacian
HEAD_MIN_PX = 12         # heads narrower than this (half px) are too small to measure
MAIN_MIN_REL = 0.4       # main candidates: height >= this x the largest person's height
BYST_H_REL = 0.25        # bystanders: height >= this x main's height
LOOK_MIN = 0.3
PERSONS_SCHEMA = """CREATE TABLE IF NOT EXISTS persons (
    id INTEGER NOT NULL REFERENCES photos(id),   -- photo
    k INTEGER NOT NULL,                          -- person index (descending score)
    x0 REAL, y0 REAL, x1 REAL, y1 REAL,          -- box, normalised to the oriented frame
    score REAL,
    kp BLOB,                                     -- float32[17,3]: x, y (normalised), score
    head_lap REAL,                               -- pass B: log1p var Lap of the head box at HEAD_W
    head_src REAL,                               -- pass B: head box width in half px (pre-resample)
    role TEXT,                                   -- pass B: main / comp / byst / small / weak
    catch REAL,                                  -- pass B: bystander eye-catch
    PRIMARY KEY (id, k))"""
P_AGG_COLS = ["p_count", "p_main_h", "p_main_sharp", "p_main_facing", "p_companions",
              "p_bystanders", "p_byst_salience", "p_byst_lookcam", "p_byst_central"]


def ensure_persons(con):
    con.execute(PERSONS_SCHEMA)
    con.commit()


def load_preview_oriented(cpath, orient):
    """BGR preview rotated exactly as rawscreener.load_preview does."""
    import cv2
    img = cv2.imread(cpath, cv2.IMREAD_COLOR)
    if img is None:
        return None
    k = ORIENT_ROT.get(int(orient or 0))
    if k in (1, -1):
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE if k == 1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif k == 2:
        img = cv2.rotate(img, cv2.ROTATE_180)
    return img


class PersonDetector:
    def __init__(self):
        import torch
        from torchvision.models.detection import (keypointrcnn_resnet50_fpn,
                                                  KeypointRCNN_ResNet50_FPN_Weights)
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if self.dev == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.80, 0)
        self.m = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1,
                                           box_score_thresh=P_STORE_SCORE,
                                           min_size=P_DET_MIN, max_size=P_DET_MAX)
        self.m.eval().to(self.dev)

    def __call__(self, imgs):
        """imgs: list of BGR uint8 -> per image [(box_norm4, score, kp float32[17,3] norm)]"""
        torch = self.torch
        ts = [torch.from_numpy(i[:, :, ::-1].copy()).permute(2, 0, 1).to(self.dev).float() / 255.0
              for i in imgs]
        with torch.no_grad():
            outs = self.m(ts)
        res = []
        for img, o in zip(imgs, outs):
            h, w = img.shape[:2]
            b = o["boxes"].cpu().numpy(); s = o["scores"].cpu().numpy()
            kp = o["keypoints"].cpu().numpy(); ks = o["keypoints_scores"].cpu().numpy()
            lab = o["labels"].cpu().numpy()
            dets = []
            for i in range(len(s)):
                if lab[i] != 1:
                    continue
                x0, y0, x1, y1 = (float(v) for v in b[i])
                if (y1 - y0) / h < P_STORE_H:
                    continue
                K = kp[i].copy()
                K[:, 0] /= w; K[:, 1] /= h; K[:, 2] = ks[i]
                dets.append(((x0 / w, y0 / h, x1 / w, y1 / h), float(s[i]), K.astype("float32")))
            res.append(dets)
        return res


def _person_failed(con, pid, marker, dt):
    """Record a pass A (marker pdet_v) / pass B (person_v) failure: marker 0, so the frame is
    not retried on every run, and no person columns or rows of an earlier run survive."""
    vals = {c: None for c in P_AGG_COLS}
    vals["person_v"] = 0.0 if marker == "person_v" else None
    if marker == "pdet_v":
        vals.update(pdet_v=0.0, t_pdet_f=dt)
        con.execute("DELETE FROM persons WHERE id=?", (pid,))
    else:
        vals["t_person_f"] = dt
        con.execute("UPDATE persons SET role=NULL, catch=NULL WHERE id=?", (pid,))
    upsert(con, pid, vals)


def run_person_detect(con, where, params, lim, retry=False):
    """pass A: Keypoint R-CNN on every cached preview without pdet_v; GPU, main process.
    pdet_v=0 marks a failure (unreadable preview / detector error), skipped unless retry."""
    from concurrent.futures import ThreadPoolExecutor
    if retry:
        cond = "(f.pdet_v IS NULL OR f.pdet_v < ?)"
    else:
        cond = "(f.pdet_v IS NULL OR (f.pdet_v > 0 AND f.pdet_v < ?))"
        report_skipped(con, "person pass A", where, params, "f.pdet_v = 0")
    work = list(con.execute(
        f"""SELECT p.id, p.prev_cache, p.orient FROM photos p LEFT JOIN features f ON f.id=p.id
            WHERE {where} AND {cond} ORDER BY p.id{lim}""",
        (*params, PDET_V)))
    print(f"features: person pass A (detect) {len(work)} to do")
    if not work:
        return
    t_load = time.time()
    det = PersonDetector()
    print(f"person: Keypoint R-CNN loaded on {det.dev} in {time.time()-t_load:.1f}s")
    t0 = time.time()
    ok = err = since = 0
    pool = ThreadPoolExecutor(4)          # JPEG decode + rotate overlaps the GPU
    try:
        batches = [work[i:i + P_BATCH] for i in range(0, len(work), P_BATCH)]
        nxt = pool.map(lambda bt: [load_preview_oriented(c, o) for _, c, o in bt], batches)
        for bt, imgs in zip(batches, nxt):
            tb = time.time()
            good = [(r, im) for r, im in zip(bt, imgs) if im is not None]
            for r, im in zip(bt, imgs):
                if im is None:
                    err += 1
                    since += 1
                    print(f"  person FAIL {r[0]}: unreadable preview")
                    _person_failed(con, r[0], "pdet_v", None)
            if not good:
                continue
            try:
                dets = det([im for _, im in good])
            except Exception as e:
                for r, _ in good:
                    err += 1
                    since += 1
                    print(f"  person FAIL {r[0]}: {type(e).__name__}: {e}")
                    _person_failed(con, r[0], "pdet_v", None)
                continue
            dt = (time.time() - tb) / len(good)
            for (r, _), D in zip(good, dets):
                pid = r[0]
                con.execute("DELETE FROM persons WHERE id=?", (pid,))
                con.executemany(
                    "INSERT INTO persons(id,k,x0,y0,x1,y1,score,kp) VALUES(?,?,?,?,?,?,?,?)",
                    [(pid, k, *box, sc, K.tobytes()) for k, (box, sc, K) in enumerate(D)])
                upsert(con, pid, {"pdet_v": PDET_V, "t_pdet_f": dt, "person_v": None})
                ok += 1
                since += 1
            if since >= COMMIT_EVERY:
                con.commit()
                since = 0
            if ok % 500 < P_BATCH:
                print(f"  detect {ok}/{len(work)}  {time.time()-t0:.0f}s", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        con.commit()
    el = time.time() - t0
    print(f"person A: {ok} ok, {err} failed, wall {el:.0f}s -> {1000*el/max(ok,1):.0f} ms/img "
          f"(batch {P_BATCH}, preview at native {P_DET_MIN} px short side)")


def head_box(box, K, W, H):
    """Head box in px of a W x H image, from nose/eyes/ears keypoints, else the top 18% of the
    person box. Returns ((x0, y0, x1, y1), from_keypoints)."""
    import numpy as np
    x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    bw, bh = x1 - x0, y1 - y0
    vis = K[:5, 2] >= KP_T
    if vis.sum() >= 2:
        P = K[:5][vis][:, :2] * [W, H]
        cx, cy = P[:, 0].mean(), P[:, 1].mean()
        side = 1.8 * max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
        if K[5, 2] >= KP_T and K[6, 2] >= KP_T:       # head width ~ 0.55 x shoulder width
            side = max(side, 0.55 * abs(K[5, 0] - K[6, 0]) * W)
        side = min(max(side, 0.07 * bh), bw, 0.5 * bh)
        return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2), True
    hh = 0.18 * bh
    side = min(bw, hh * 1.1)
    cx = 0.5 * (x0 + x1)
    return (cx - side / 2, y0, cx + side / 2, y0 + hh), False


def head_sharpness(g, box, K):
    """log1p var(Laplacian) of the head box resampled to HEAD_W px wide; (value, src width).

    Fixed working size: at native half res a 400 px head and a 40 px head are measured at very
    different spatial frequencies relative to the head, and var(Lap) of a 40x40 crop is mostly
    sensor noise. Resampling every head to HEAD_W px (INTER_AREA when shrinking averages noise
    away) puts heads on one 'detail per head' scale, so a sharp companion and a sharp main
    compare like for like -- the same reasoning as the content stage's occluder proxy (OCC_W).
    Heads under HEAD_MIN_PX are not measured (NaN)."""
    import cv2
    H, W = g.shape[:2]
    (hx0, hy0, hx1, hy1), _ = head_box(box, K, W, H)
    X0, Y0 = max(0, int(hx0)), max(0, int(hy0))
    X1, Y1 = min(W, int(hx1)), min(H, int(hy1))
    bw = X1 - X0
    if bw < HEAD_MIN_PX or Y1 - Y0 < HEAD_MIN_PX:
        return float("nan"), float(bw)
    s = HEAD_W / bw
    sub = cv2.resize(g[Y0:Y1, X0:X1], (HEAD_W, max(8, int(round((Y1 - Y0) * s)))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return math.log1p(float(cv2.Laplacian(sub, cv2.CV_32F).var())), float(bw)


def _person_worker(args):
    """pass B worker: half decode -> head sharpness of every stored person."""
    pid, src, dets = args            # dets: [(k, box, kp_bytes)]
    t0 = time.time()
    try:
        import cv2
        import numpy as np
        import rawpy
        with rawpy.imread(src) as raw:
            rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        del rgb
        out = []
        for k, box, kpb in dets:
            K = np.frombuffer(kpb, np.float32).reshape(17, 3)
            out.append((k, *head_sharpness(g, box, K)))
        return pid, out, time.time() - t0, None
    except Exception as e:
        return pid, None, time.time() - t0, f"{type(e).__name__}: {e}"


def person_analysis(P, tile=None):
    """Main subject, companions and unrelated-but-eye-catching bystanders from persons.

    P: list of dicts with box (normalised x0,y0,x1,y1), score, kp [17,3], head_lap (nan = n/a).
    tile: (tile_max_cx, tile_max_cy) of the frame's sharpest 4x4 tile, or None.
    Returns (roles {index into P: (role, catch)}, agg dict of p_* columns, or None if no person).
    """
    import numpy as np
    M = []
    for i, p in enumerate(P):
        x0, y0, x1, y1 = p["box"]
        if p["score"] < P_SCORE or (y1 - y0) < P_MIN_H:
            continue
        K = p["kp"]
        nose, le, re = (K[j, 2] >= KP_T for j in (0, 1, 2))
        facing = 1.0 if (nose and le and re) else 0.5 if (nose or le or re) else 0.0
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        M.append({"i": i, "h": y1 - y0, "w": x1 - x0, "box": p["box"], "lap": p["head_lap"],
                  "cx": cx, "cy": cy, "facing": facing,
                  "cdist": min(1.0, math.hypot(cx - 0.5, cy - 0.5) / math.hypot(0.5, 0.5)),
                  "cut": x0 <= 0.005 or x1 >= 0.995 or y0 <= 0.005,
                  "tile": bool(tile and x0 <= tile[0] <= x1 and y0 <= tile[1] <= y1)})
    if not M:
        return {}, None
    maxh = max(m["h"] for m in M)
    cand = [m for m in M if m["h"] >= MAIN_MIN_REL * maxh]
    lmax = max((m["lap"] for m in cand if np.isfinite(m["lap"])), default=0.0)

    def mscore(m):
        foc = (m["lap"] - lmax) if np.isfinite(m["lap"]) else -2.0
        return foc + 0.5 * m["tile"] + 0.7 * math.log(m["h"] / maxh) - 0.8 * m["cdist"]
    mm = max(cand, key=mscore)

    def lap_d(a, b):
        return (a["lap"] - b["lap"]) if np.isfinite(a["lap"]) and np.isfinite(b["lap"]) else 0.0

    def gap(a, b):
        ax0, ay0, ax1, ay1 = a["box"]; bx0, by0, bx1, by1 = b["box"]
        return max(0.0, max(ax0, bx0) - min(ax1, bx1), max(ay0, by0) - min(ay1, by1))

    def linked(a, b):
        r = a["h"] / b["h"]
        return 0.6 <= r <= 1.67 and abs(lap_d(a, b)) < 0.6 and gap(a, b) <= mm["w"]

    group, frontier = {id(mm)}, [mm]
    while frontier:
        a = frontier.pop()
        for b in M:
            if id(b) not in group and linked(a, b):
                group.add(id(b))
                frontier.append(b)
    roles, sal, look, cen, nb = {}, 0.0, 0, 0, 0
    for m in M:
        if m is mm:
            roles[m["i"]] = ("main", 1.0)
        elif id(m) in group:
            roles[m["i"]] = ("comp", 0.0)
        elif m["h"] < BYST_H_REL * mm["h"]:
            roles[m["i"]] = ("small", 0.0)
        else:
            catch = (min(2.0, m["h"] / mm["h"]) * math.exp(max(-2.0, min(1.5, lap_d(m, mm))))
                     * (0.6 + 0.9 * m["facing"]) * (1.2 - 0.4 * m["cdist"])
                     * (0.7 if m["cut"] else 1.0))
            roles[m["i"]] = ("byst", catch)
            nb += 1
            sal = max(sal, catch)
            look += int(m["facing"] >= 1.0 and catch >= LOOK_MIN)
            cen += int(0.2 <= m["cx"] <= 0.8 and 0.2 <= m["cy"] <= 0.8)
    agg = {"p_count": float(len(M)), "p_main_h": mm["h"],
           "p_main_sharp": mm["lap"] if np.isfinite(mm["lap"]) else None,
           "p_main_facing": mm["facing"], "p_companions": float(len(group) - 1),
           "p_bystanders": float(nb), "p_byst_salience": sal, "p_byst_lookcam": float(look),
           "p_byst_central": float(cen)}
    return roles, agg


def load_persons(con, pid):
    import numpy as np
    return [{"k": k, "box": (x0, y0, x1, y1), "score": sc,
             "kp": np.frombuffer(kp, np.float32).reshape(17, 3),
             "head_lap": float("nan") if hl is None else hl, "head_src": hs}
            for k, x0, y0, x1, y1, sc, kp, hl, hs in con.execute(
                "SELECT k,x0,y0,x1,y1,score,kp,head_lap,head_src FROM persons WHERE id=? ORDER BY k",
                (pid,))]


def frame_tile(con, pid):
    t = con.execute("SELECT tile_max_cx, tile_max_cy FROM features WHERE id=?", (pid,)).fetchone()
    return (t[0], t[1]) if t and t[0] is not None else None


def classify_frame(con, pid):
    """person_analysis on the stored persons of pid; writes roles + p_* columns + person_v."""
    P = load_persons(con, pid)
    roles, agg = person_analysis(P, frame_tile(con, pid))
    for idx, p in enumerate(P):
        role, catch = roles.get(idx, ("weak", None))
        con.execute("UPDATE persons SET role=?, catch=? WHERE id=? AND k=?", (role, catch, pid, p["k"]))
    vals = dict(agg) if agg else {c: None for c in P_AGG_COLS}
    vals["person_v"] = PERSON_V
    upsert(con, pid, vals)


def run_person(con, where, params, lim, workers, retry=False):
    """--stage person: pass A (GPU detect) then pass B (CPU head sharpness + classification).
    Frames whose persons all have head sharpness already are only re-classified (no decode).
    person_v=0 marks a failed half decode, skipped unless retry."""
    from concurrent.futures import as_completed
    ensure_persons(con)
    run_person_detect(con, where, params, lim, retry)
    if retry:
        cond = "(f.person_v IS NULL OR f.person_v < ?)"
    else:
        cond = "(f.person_v IS NULL OR (f.person_v > 0 AND f.person_v < ?))"
        report_skipped(con, "person pass B", where, params, "f.pdet_v > 0 AND f.person_v = 0")
    todo = list(con.execute(
        f"""SELECT p.id, p.src_path FROM photos p JOIN features f ON f.id=p.id
            WHERE {where} AND f.pdet_v > 0 AND {cond}
            ORDER BY p.id{lim}""", (*params, PERSON_V)))
    need = {pid for (pid,) in con.execute("SELECT DISTINCT id FROM persons WHERE head_src IS NULL")}
    decode = [(pid, src) for pid, src in todo if pid in need]
    print(f"features: person pass B {len(todo)} to classify, {len(decode)} need a half decode "
          f"({workers} workers)")
    t0 = time.time()
    ok = err = since = 0
    tsum = 0.0
    if decode:
        work = [(pid, src, [(k, (x0, y0, x1, y1), kp) for k, x0, y0, x1, y1, kp in con.execute(
                    "SELECT k,x0,y0,x1,y1,kp FROM persons WHERE id=?", (pid,))])
                for pid, src in decode]
        ex = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(None,))
        try:
            futs = [ex.submit(_person_worker, w) for w in work]
            for fu in as_completed(futs):
                pid, res, dt, e = fu.result()
                if e:
                    err += 1
                    print(f"  person FAIL {pid}: {e}")
                    _person_failed(con, pid, "person_v", dt)
                else:
                    con.executemany("UPDATE persons SET head_lap=?, head_src=? WHERE id=? AND k=?",
                                    [(l if math.isfinite(l) else None, s, pid, k) for k, l, s in res])
                    upsert(con, pid, {"t_person_f": dt})
                    classify_frame(con, pid)
                    ok += 1
                    tsum += dt
                    if ok % 200 == 0:
                        print(f"  person B {ok}/{len(decode)}  {time.time()-t0:.0f}s", flush=True)
                since += 1
                if since >= COMMIT_EVERY:
                    con.commit()
                    since = 0
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
            con.commit()
        el = time.time() - t0
        print(f"person B: {ok} decoded, {err} failed, wall {el:.0f}s -> {1000*el/max(ok,1):.0f} ms/img"
              f" wall  (mean {1000*tsum/max(ok,1):.0f} ms/img per worker, incl. half decode)")
    t1 = time.time()
    n = 0
    for pid, _ in todo:
        if pid not in need:
            classify_frame(con, pid)
            n += 1
    con.commit()
    print(f"person B: {n} classified without decode in {time.time()-t1:.1f}s")
    con.close()
    return 0


# ===========================================================================
# driver
# ===========================================================================

def content_todo(con, where, params, lim, retry=False):
    """(id, src_path) of frames the content stage still has to do (content_v=0 = failed before,
    only with retry; an older people_v is redone)."""
    if not retry:
        report_skipped(con, "content", where, params, "f.content_v = 0")
    return list(con.execute(
        f"""SELECT p.id, p.src_path FROM photos p LEFT JOIN features f ON f.id=p.id
            WHERE {where} AND (f.content_v IS NULL OR (f.content_v = 1 AND (f.people_v IS NULL OR f.people_v < ?))
                              {"OR f.content_v = 0" if retry else ""})
            ORDER BY p.id{lim}""", (*params, PEOPLE_V)))


def run_content(con, where, params, lim, workers, retry=False):
    """content stage: own process pool (mediapipe per worker), resumable on content_v
    (content_v=0 = failed decode, skipped unless retry)."""
    from concurrent.futures import as_completed
    work = content_todo(con, where, params, lim, retry)
    print(f"features: content {len(work)} to do ({workers} workers)")
    if not work:
        return 0
    t0 = time.time()
    ok = err = since = 0
    tsum = 0.0
    ex = ProcessPoolExecutor(workers, initializer=_init_content_worker,
                             initargs=(find_yunet(), find_landmarker()))
    try:
        futs = [ex.submit(_content_worker, w) for w in work]
        for fu in as_completed(futs):
            pid, vals, e = fu.result()
            upsert(con, pid, vals)
            since += 1
            if e:
                err += 1
                print(f"  content FAIL {pid}: {e}")
            else:
                ok += 1
                tsum += vals.get("t_content_f", 0.0)
                if ok % 200 == 0:
                    print(f"  content {ok}/{len(work)}  {time.time()-t0:.0f}s", flush=True)
            if since >= COMMIT_EVERY:
                con.commit()
                since = 0
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        con.commit()
    el = time.time() - t0
    print("-" * 70)
    print(f"content: {ok} ok, {err} failed, wall {el:.0f}s -> {ok/max(el,1e-9):.2f} img/s"
          f"  (mean {1000*tsum/max(ok,1):.0f} ms/img per worker, incl. half decode)")
    con.close()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="component features for the AL ranker")
    ap.add_argument("--cache", required=True, help="dir holding rawscreener's index.sqlite")
    ap.add_argument("--shoot", default=None)
    ap.add_argument("--limit", type=int, default=None, help="max rows per stage")
    ap.add_argument("--workers", type=int, default=6, help="half-decode processes")
    ap.add_argument("--stage", choices=["all", "iqa", "half", "content", "person"], default="all",
                    help="all = iqa + half + content (half and content share one RAW decode); "
                         "person runs only when asked for explicitly")
    ap.add_argument("--retry-failed", action="store_true",
                    help="also retry frames a stage failed on before (unreadable preview / RAW)")
    a = ap.parse_args(argv)

    db = os.path.join(a.cache, "index.sqlite")
    if not os.path.exists(db):
        print(f"no index at {db}; run rawscreener.py first")
        return 2
    con = sqlite3.connect(db, timeout=120)
    con.execute("PRAGMA journal_mode=WAL")
    ensure_table(con)

    where, params = "p.prev_cache IS NOT NULL", []
    if a.shoot:
        where += " AND p.shoot=?"
        params.append(a.shoot)
    lim = f" LIMIT {int(a.limit)}" if a.limit else ""
    retry = a.retry_failed
    if a.stage == "content":
        return run_content(con, where, params, lim, a.workers, retry)
    if a.stage == "person":
        return run_person(con, where, params, lim, a.workers, retry)
    iqa_work = half_work = []
    failed = iqa_failed(con)          # iqa failures (no marker column; see IQA_FAILED)
    if a.stage in ("all", "iqa"):
        skip = "[]" if retry else json.dumps(sorted(failed))
        if not retry:
            report_skipped(con, "iqa", where, params,
                           "f.topiq_nr IS NULL AND p.id IN (SELECT value FROM json_each(?))", (skip,))
        iqa_work = list(con.execute(
            f"""SELECT p.id, p.prev_cache, p.orient FROM photos p
                 LEFT JOIN features f ON f.id=p.id
                WHERE {where} AND f.topiq_nr IS NULL
                  AND p.id NOT IN (SELECT value FROM json_each(?)) ORDER BY p.id{lim}""",
            (*params, skip)))
    if a.stage in ("all", "half"):
        if not retry:
            report_skipped(con, "half", where, params, "f.half_ok = 0")
        half_work = list(con.execute(
            f"""SELECT p.id, p.src_path FROM photos p
                 LEFT JOIN features f ON f.id=p.id
                WHERE {where} AND (f.half_ok IS NULL OR (f.half_ok = 1 AND f.eyes_v IS NULL)
                                   {"OR f.half_ok = 0" if retry else ""})
                ORDER BY p.id{lim}""", params))
    content_work = []
    task = None
    if a.stage == "all":
        try:
            task = find_landmarker()
            content_work = content_todo(con, where, params, lim, retry)
        except FileNotFoundError as e:
            print(f"features: content SKIPPED -- no face_landmarker.task ({e}); see ENVIRONMENT.md")
    jobs = {pid: [src, True, False] for pid, src in half_work}
    for pid, src in content_work:
        jobs.setdefault(pid, [src, False, False])[2] = True
    n_both = sum(1 for j in jobs.values() if j[1] and j[2])
    print(f"features: iqa {len(iqa_work)} to do, half {len(half_work)}, content {len(content_work)} to do "
          f"({n_both} share one RAW decode; {a.workers} decode workers)")
    if not iqa_work and not jobs:
        return 0

    t_start = time.time()
    stats = {"half": [0, 0, None, 0.0], "content": [0, 0, None, 0.0], "iqa": [0, 0, None, 0.0]}   # ok, err, t_end, sum t
    pending = 0
    since_commit = 0

    def take_half(fut):
        nonlocal pending, since_commit
        pid, hres, cres = fut.result()
        pending -= 1
        since_commit += 1
        for name, res, total, tcol in (("half", hres, len(half_work), "t_half_f"),
                                       ("content", cres, len(content_work), "t_content_f")):
            if res is None:
                continue
            vals, err = res
            upsert(con, pid, vals)
            st = stats[name]
            if err:
                st[1] += 1
                print(f"  {name} FAIL {pid}: {err}")
            else:
                st[0] += 1
                st[3] += vals.get(tcol) or 0.0
                if st[0] % 200 == 0:
                    print(f"  {name} {st[0]}/{total}  {time.time()-t_start:.0f}s")
        if not pending:
            stats["half"][2] = stats["content"][2] = time.time()

    ex = None
    futs = []
    if jobs:
        if content_work:     # mediapipe per worker, as run_content
            ex = ProcessPoolExecutor(a.workers, initializer=_init_content_worker, initargs=(find_yunet(), task))
        else:
            ex = ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(find_yunet(),))
        futs = [ex.submit(_half_content_worker, (pid, src, dh, dc)) for pid, (src, dh, dc) in sorted(jobs.items())]
        pending = len(futs)

    def drain(block=False):
        nonlocal futs, since_commit
        keep = []
        for f in futs:
            if block or f.done():
                take_half(f)
            else:
                keep.append(f)
        futs = keep
        if since_commit >= COMMIT_EVERY:
            con.commit()
            since_commit = 0

    try:
        if iqa_work:
            t_load = time.time()
            iqa = IQA()
            print(f"iqa: models loaded on {iqa.dev} in {time.time()-t_load:.1f}s")
            t_iqa0 = time.time()
            st = stats["iqa"]
            for k, (pid, cpath, orient) in enumerate(iqa_work):
                ti = time.time()
                try:
                    rgb = iqa.load(cpath, orient)
                    if rgb is None:
                        raise ValueError("unreadable preview")
                    vals = iqa(rgb)
                    vals["t_iqa_f"] = time.time() - ti
                    upsert(con, pid, vals)
                    st[0] += 1
                    st[3] += vals["t_iqa_f"]
                    since_commit += 1
                    if pid in failed:          # a --retry-failed success
                        failed.discard(pid)
                        save_iqa_failed(con, failed)
                except Exception as e:
                    st[1] += 1
                    print(f"  iqa FAIL {pid}: {type(e).__name__}: {e}")
                    upsert(con, pid, {**dict.fromkeys(IQA.NAMES), "t_iqa_f": time.time() - ti})
                    failed.add(pid)
                    save_iqa_failed(con, failed)
                    since_commit += 1
                if k % 25 == 0:
                    drain()
                if st[0] and st[0] % 500 == 0:
                    print(f"  iqa {st[0]}/{len(iqa_work)}  {time.time()-t_iqa0:.0f}s")
            st[2] = time.time()
            stats["iqa_t0"] = t_iqa0
            con.commit()
            del iqa
        # remaining half results, in completion order
        from concurrent.futures import as_completed
        for f in as_completed(futs):
            take_half(f)
            if since_commit >= COMMIT_EVERY:
                con.commit()
                since_commit = 0
        futs = []
        con.commit()
    finally:
        if ex is not None:
            ex.shutdown(wait=True, cancel_futures=True)
        con.commit()

    wall = time.time() - t_start
    print("-" * 70)
    for name in ("iqa", "half", "content"):
        ok, err, t_end, tsum = stats[name]
        if not ok and not err:
            continue
        t0 = stats.get("iqa_t0", t_start) if name == "iqa" else t_start
        el = (t_end or time.time()) - t0
        print(f"{name:5s}: {ok} ok, {err} failed, stage wall {el:.0f}s -> {ok/max(el,1e-9):.2f} img/s"
              f"  (mean {1000*tsum/max(ok,1):.0f} ms/img per {'GPU proc' if name=='iqa' else 'worker'})")
    if iqa_work and jobs:
        print("       (stages overlap: the pool decodes RAWs while the GPU scores previews)")
    if n_both:
        print(f"       ({n_both} frames: half and content from one RAW decode; the decode is charged to half)")
    print(f"total wall {wall:.0f}s")
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
