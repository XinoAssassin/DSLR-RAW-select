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
                     Eyes are skipped: the eye-openness model (mediapipe) is not installed
                     in this interpreter.
        -> exposure: mean luminance, clip_hi (>=250), clip_lo (<=5) on the half image.
        -> composition proxy: centroid of Laplacian energy on a 512 px blur-robust
                     thumbnail; distance to nearest rule-of-thirds point and to center.
                     A crude proxy, not a composition model.

  content  CPU, rawpy half_size decode again (separate stage, run with --stage content;
        `all` does not include it). MAIN subject = largest YuNet face.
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

Idempotent per stage: a stage is skipped for a row once its marker column is non-null
(`topiq_nr` for iqa, `half_ok` for half, `content_v` for content; half_ok=0 / content_v=0
record a failed decode so it is not retried forever -- reset the marker to NULL to retry).

Usage:
    python tools/features.py --cache <dir> [--shoot X] [--limit N] [--workers 6]
                             [--stage all|iqa|half|content]
"""
from __future__ import annotations

import argparse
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
    ("people_v", "REAL"),             # marker; 2 = focus-based main subject + chained companions
    # obstruction of the main face
    ("main_face_score", "REAL"),      # YuNet confidence of the main (largest) face
    ("occluder_frac", "REAL"),        # frac of face-box px with local |Lap| > OCC_K x eye-patch level
    ("content_v", "REAL"),            # marker: 1 = done, 0 = decode failed
    ("t_content_f", "REAL"),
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
CONTENT_COLS = [c for c, _ in COLUMNS[COLUMNS.index(("gaze_offcenter", "REAL")):]
                if c not in ("content_v", "t_content_f")]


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
    con.commit()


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


def _half_worker(args):
    pid, src = args
    t0 = time.time()
    try:
        import cv2
        import numpy as np
        import rawpy
        global _DET
        with rawpy.imread(src) as raw:
            # identical params to rawscreener S6, so lapvar_half_log ~ log1p(photos.lapvar_half)
            rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
        h, w = rgb.shape[:2]
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        out = {"half_ok": 1.0, "half_w": float(w), "half_h": float(h)}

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

        # faces: YuNet on a downscaled copy of the half image
        ypath, det = _DET
        ds = min(1.0, FACE_DET_LONG / max(h, w))
        dw, dh = max(1, int(round(w * ds))), max(1, int(round(h * ds)))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        small = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA) if ds < 1 else bgr
        if det is None:
            det = cv2.FaceDetectorYN.create(ypath, "", (dw, dh), FACE_SCORE, 0.3, 5000)
            _DET = (ypath, det)
        det.setInputSize((dw, dh))
        _, faces = det.detect(small)
        del small, bgr, rgb
        n = 0 if faces is None else len(faces)
        out["face_count"] = float(n)
        if n:
            f = max(faces, key=lambda r: r[2] * r[3])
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
        return pid, {"half_ok": 0.0, "t_half_f": time.time() - t0}, f"{type(e).__name__}: {e}"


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


def _content_worker(args):
    """Content features of the MAIN subject (largest YuNet face) on the rawpy half decode.
    All columns stay NULL when there is no face (the ranker treats missing as burst average)."""
    pid, src = args
    t0 = time.time()
    try:
        import cv2
        import numpy as np
        import rawpy
        global _DET
        with rawpy.imread(src) as raw:
            rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
        h, w = rgb.shape[:2]
        out = {"content_v": 1.0}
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
        del small
        if faces is None or not len(faces):
            out["people_v"] = 2.0          # done: no face, so the people columns stay NULL
            out["t_content_f"] = time.time() - t0
            return pid, out, None
        faces = sorted(faces, key=lambda r: -float(r[2] * r[3]))
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # main subject = the face in focus (see people_analysis), not merely the largest
        mi, _, pagg = people_analysis(faces, g, ds, w, h)
        faces = [faces[mi]] + [r for k, r in enumerate(faces) if k != mi]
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
        out["people_v"] = 2.0          # v2: focus-based main subject + chained companions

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
        return pid, {"content_v": 0.0, "t_content_f": time.time() - t0}, f"{type(e).__name__}: {e}"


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
# driver
# ===========================================================================

def run_content(con, where, params, lim, workers):
    """content stage: own process pool (mediapipe per worker), resumable on content_v."""
    from concurrent.futures import as_completed
    work = list(con.execute(
        f"""SELECT p.id, p.src_path FROM photos p LEFT JOIN features f ON f.id=p.id
            WHERE {where} AND (f.content_v IS NULL OR (f.content_v = 1 AND (f.people_v IS NULL OR f.people_v < 2)))
            ORDER BY p.id{lim}""", params))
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
    ap.add_argument("--stage", choices=["all", "iqa", "half", "content"], default="all",
                    help="all = iqa + half; content runs only when asked for explicitly")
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
    if a.stage == "content":
        return run_content(con, where, params, lim, a.workers)
    iqa_work = half_work = []
    if a.stage in ("all", "iqa"):
        iqa_work = list(con.execute(
            f"""SELECT p.id, p.prev_cache, p.orient FROM photos p
                 LEFT JOIN features f ON f.id=p.id
                WHERE {where} AND f.topiq_nr IS NULL ORDER BY p.id{lim}""", params))
    if a.stage in ("all", "half"):
        half_work = list(con.execute(
            f"""SELECT p.id, p.src_path FROM photos p
                 LEFT JOIN features f ON f.id=p.id
                WHERE {where} AND (f.half_ok IS NULL OR (f.half_ok = 1 AND f.eyes_v IS NULL))
                ORDER BY p.id{lim}""", params))
    print(f"features: iqa {len(iqa_work)} to do, half {len(half_work)} to do "
          f"({a.workers} decode workers)")
    if not iqa_work and not half_work:
        return 0

    t_start = time.time()
    stats = {"half": [0, 0, None, 0.0], "iqa": [0, 0, None, 0.0]}   # ok, err, t_end, sum t
    pending = 0
    since_commit = 0

    def take_half(fut):
        nonlocal pending, since_commit
        pid, vals, err = fut.result()
        upsert(con, pid, vals)
        pending -= 1
        since_commit += 1
        st = stats["half"]
        if err:
            st[1] += 1
            print(f"  half FAIL {pid}: {err}")
        else:
            st[0] += 1
            st[3] += vals.get("t_half_f", 0.0)
            if st[0] % 200 == 0:
                print(f"  half {st[0]}/{len(half_work)}  {time.time()-t_start:.0f}s")
        if not pending:
            st[2] = time.time()

    ex = None
    futs = []
    if half_work:
        ex = ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(find_yunet(),))
        futs = [ex.submit(_half_worker, w) for w in half_work]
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
                except Exception as e:
                    st[1] += 1
                    print(f"  iqa FAIL {pid}: {type(e).__name__}: {e}")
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
    for name in ("iqa", "half"):
        ok, err, t_end, tsum = stats[name]
        if not ok and not err:
            continue
        t0 = stats.get("iqa_t0", t_start) if name == "iqa" else t_start
        el = (t_end or time.time()) - t0
        print(f"{name:5s}: {ok} ok, {err} failed, stage wall {el:.0f}s -> {ok/max(el,1e-9):.2f} img/s"
              f"  (mean {1000*tsum/max(ok,1):.0f} ms/img per {'GPU proc' if name=='iqa' else 'worker'})")
    if iqa_work and half_work:
        print("       (stages overlap: half decodes in the pool while the GPU scores previews)")
    print(f"total wall {wall:.0f}s")
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
