"""Classical diagnostics cut from the LibRaw half decode (docs/architecture.md §5.2b, §6.2) and
the exposure numbers read from the embedded preview (HANDOVER §8.10-8.11).

Everything here is CPU-only (OpenCV + numpy, MediaPipe on demand) and runs in the worker
processes; torch is never imported. Units and rules come from the M1-B benchmark
(benchmarks/m1b_blur_focus.py) and tools/features.py / tools/qc.py:

* sharpness values are log1p(Laplacian variance), so exp(a - b) is a variance ratio;
* the 768x768 1:1 crop is cut from the upright half decode itself and centred on the main
  face's eyes, else the DINOv2 saliency centroid, else the sharpest 4x4 tile -- coordinates are
  never mapped across differently cropped previews;
* exposure is read from the embedded preview only: the half decode is auto-brightened by
  LibRaw and cannot see exposure (HANDOVER §8.10).

Model files (yunet.onnx, face_landmarker.task) are optional: without them a frame simply has
no faces, which is what the synthetic unit tests exercise."""
from __future__ import annotations

import math
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from rawselect.common.config import get_settings
from rawselect.imaging.raw_decoder import crop_focus_patch_1to1

YUNET_NAMES = ("yunet.onnx", "face_detection_yunet_2023mar.onnx")
LANDMARKER_NAMES = ("face_landmarker.task",)
REPO_TMP = Path(__file__).resolve().parents[4] / "tmp"
BUNDLED_MODELS_DIR = Path("/app/models")

FACE_DET_LONG = 1920       # YuNet input long side (the half decode is ~3984 px on the A7R3)
FACE_DET_SCORE = 0.75      # YuNet confidence floor (blocks <0.75 wall/fence/ear hallucinations)
CROP_FACE_SCORE = 0.80     # matches cull_engine.FACE_SCORE: verified face for 1:1 focus crop
FACE_STORE_MIN_WIDTH = 0.025   # drop sub-2.5% distant/noise detections unless det >= 0.90
CROP_FACE_MIN_WIDTH = 0.035    # minimum face width ratio to claim the 1:1 focus crop
LM_MIN_WIDTH_RATIO = 0.047  # face width / image short side; 250 px on the 42 MP frame (EXP 5d)
LM_WORK = 384              # fixed working width of the crop fed to FaceLandmarker
LM_MARGIN = 1.1            # crop half-width = 1.1 x max(face w, h), i.e. a fixed 2.2x crop
LM_ASPECT = 1.3            # crop height / width
THUMB = 32                 # thumb_gray side (same-face matching across a burst)
GRID = 4
CLIP_HI, CLIP_LO = 250, 5
EAR_PTS = {"r": (33, 160, 158, 133, 153, 144), "l": (362, 385, 387, 263, 373, 380)}


@dataclass(slots=True)
class DetectedFaceDiagnostic:
    """One face on the half decode; columns of the `faces` table. Sharpness = log1p(lap var)."""
    face_idx: int
    bbox_norm: tuple[float, float, float, float]     # x, y, w, h as fractions of the image
    det_score: float
    width_ratio: float                               # face width / min(W, H)
    eye_center_xy_norm: tuple[float, float]
    eye_sharpness_max: float | None = None
    eye_sharpness_min: float | None = None
    face_sharpness: float | None = None
    blink_score: float | None = None
    ear_min: float | None = None
    gaze_offcenter: float | None = None
    head_yaw: float | None = None
    head_pitch: float | None = None
    thumb_gray: bytes = b""                          # THUMB x THUMB uint8 grey of the face box
    inner_clip_hi: float | None = None               # set from the embedded preview only
    preview_face_mean: float | None = None           # set from the embedded preview only


@dataclass(slots=True)
class HalfDiagnosticResult:
    crop_jpeg: bytes
    crop_box: dict
    crop_center_source: str                          # face | saliency | sharpest_tile
    faces: list[DetectedFaceDiagnostic] = field(default_factory=list)
    lapvar_half_global: float = float("nan")
    lapvar_tile_max: float = float("nan")
    lapvar_tile_med: float = float("nan")
    tile_max_cx: float = float("nan")
    tile_max_cy: float = float("nan")
    subject_mask_sharpness: float = float("nan")     # roi_laplacian_var on the 1:1 crop
    dino_roi_lap_p90: float | None = None            # only with a saliency grid
    subject_bg_sharpness_ratio: float | None = None
    directional_anisotropy: float | None = None
    spectral_high_freq_ratio: float | None = None
    safe_shutter_ratio: float | None = None


@dataclass(slots=True)
class PreviewExposureResult:
    mean_prev: float
    clip_hi_prev: float
    clip_lo_prev: float


# --------------------------------------------------------------------------- model files

def find_model_file(
    names: tuple[str, ...],
    explicit: Path | None = None,
    *,
    models_dir: Path | None = None,
) -> Path | None:
    """explicit path, else models_dir (or settings.models_dir), /app/models, repo tmp/, %TEMP%."""
    if explicit is not None:
        return Path(explicit) if Path(explicit).is_file() else None
    dirs = [
        models_dir if models_dir is not None else get_settings().models_dir,
        BUNDLED_MODELS_DIR,
        REPO_TMP,
        Path(tempfile.gettempdir()),
    ]
    for d in dirs:
        for n in names:
            p = Path(d) / n
            if p.is_file():
                return p
    return None


_tls = threading.local()


def _yunet(path: Path, size: tuple[int, int]):
    cache = getattr(_tls, "yunet", None)
    if cache is None or cache[0] != path:
        det = cv2.FaceDetectorYN.create(str(path), "", size, FACE_DET_SCORE, 0.3, 5000)
        cache = _tls.yunet = (path, det)
    cache[1].setInputSize(size)
    return cache[1]


def _landmarker(path: Path):
    cache = getattr(_tls, "landmarker", None)
    if cache is None or cache[0] != path:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.2, min_face_presence_confidence=0.2,
            min_tracking_confidence=0.2, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True))
        cache = _tls.landmarker = (path, lm)
    return cache[1]


# --------------------------------------------------------------------------- measures

def _lapvar(lap: np.ndarray) -> float:
    return float(np.log1p(lap.var())) if lap.size else float("nan")


_grid_cache: dict[int, tuple] = {}


def _spectral_grids(n: int) -> tuple:
    if n not in _grid_cache:
        fr = np.fft.fftshift(np.fft.fftfreq(n))
        fy, fx = np.meshgrid(fr, fr, indexing="ij")
        r = np.hypot(fx, fy)
        wedge = np.clip((np.arctan2(fy, fx) % math.pi) // (math.pi / 8), 0, 7).astype(np.int8)
        win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
        _grid_cache[n] = (r, wedge, win)
    return _grid_cache[n]


def spectral_anisotropy(g: np.ndarray) -> tuple[float | None, float | None]:
    """(anisotropy, hf ratio) of a grey patch: Hann-windowed FFT, 8 orientation wedges of the
    mid/high band; anisotropy = 1 - min wedge / max wedge (M1-B: AUC 0.84 motion vs defocus),
    hf ratio = log(band energy / low-band energy). None on patches smaller than 64 px."""
    n = min(512, g.shape[0], g.shape[1]) // 2 * 2
    if n < 64:
        return None, None
    y0, x0 = (g.shape[0] - n) // 2, (g.shape[1] - n) // 2
    c = g[y0:y0 + n, x0:x0 + n].astype(np.float32)
    r, wedge, win = _spectral_grids(n)
    p = np.abs(np.fft.fftshift(np.fft.fft2((c - c.mean()) * win))) ** 2
    band = (r >= 0.12) & (r <= 0.45)
    e = np.array([p[band & (wedge == i)].mean() for i in range(8)])
    aniso = 1.0 - e.min() / max(e.max(), 1e-12)
    low = p[(r > 0.01) & (r < 0.12)].sum()
    hf = math.log((p[band].sum() + 1e-9) / (low + 1e-9))
    return float(aniso), float(hf)


def safe_shutter_ratio(shutter_s: float | None, focal_35mm: float | None,
                       focal_mm: float | None = None) -> float | None:
    """shutter x max(35 mm-equivalent focal, 35): 1.0 = exactly the 1/f rule, > 1 slower."""
    if not shutter_s or shutter_s <= 0:
        return None
    f = focal_35mm or (focal_mm * 1.5 if focal_mm else None)
    return float(shutter_s * max(f or 35.0, 35.0))


def _ear(p: np.ndarray, side: str) -> float:
    p1, p2, p3, p4, p5, p6 = (p[i] for i in EAR_PTS[side])
    hz = np.linalg.norm(p1 - p4)
    if hz < 1e-9:
        return float("nan")
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * hz))


def _landmark_face(rgb: np.ndarray, face: DetectedFaceDiagnostic, landmarker) -> None:
    """FaceLandmarker on a fixed 2.2x crop of the face, resampled to LM_WORK px wide."""
    import mediapipe as mp
    h, w = rgb.shape[:2]
    bx, by, bw, bh = face.bbox_norm
    fw, fh = bw * w, bh * h
    cx, cy = (bx + bw / 2) * w, (by + bh / 2) * h
    hw = max(fw, fh) * LM_MARGIN
    hh = hw * LM_ASPECT
    x0, x1 = int(max(0, cx - hw)), int(min(w, cx + hw))
    y0, y1 = int(max(0, cy - hh)), int(min(h, cy + hh))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return
    s = LM_WORK / (x1 - x0)
    cw, ch = LM_WORK, max(16, int(round((y1 - y0) * s)))
    crop = cv2.resize(rgb[y0:y1, x0:x1], (cw, ch),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=np.ascontiguousarray(crop)))
    if not res.face_landmarks:
        return
    p = np.array([[q.x * cw, q.y * ch] for q in res.face_landmarks[0]])
    face.ear_min = float(np.nanmin([_ear(p, "r"), _ear(p, "l")]))
    if res.face_blendshapes:
        bs = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
        face.blink_score = 0.5 * (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0))
    if len(p) >= 478:
        offs = []
        for c1, c2, up, lo, iris in ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473)):
            ew = np.linalg.norm(p[c1] - p[c2])
            if ew >= 1e-6:
                offs.append(((p[iris][0] - 0.5 * (p[c1][0] + p[c2][0])) / ew,
                             (p[iris][1] - 0.5 * (p[up][1] + p[lo][1])) / ew))
        if offs:
            m = np.mean(offs, axis=0)
            face.gaze_offcenter = float(np.hypot(m[0], m[1]))
    if res.facial_transformation_matrixes:
        r = np.asarray(res.facial_transformation_matrixes[0])[:3, :3]
        r = r / np.cbrt(max(abs(np.linalg.det(r)), 1e-12))
        face.head_yaw = abs(math.degrees(math.asin(max(-1.0, min(1.0, -r[2, 0])))))
        face.head_pitch = abs(math.degrees(math.atan2(r[2, 1], r[2, 2])))


def _face_matches_af(face: DetectedFaceDiagnostic,
                     af_point_norm: tuple[float, float] | None) -> float | None:
    """Normalised distance from af_point_norm to face centre if the AF point lies on / near this
    face (within max(0.12, 1.5 * max(fw, fh))), else None."""
    if af_point_norm is None:
        return None
    bx, by, bw, bh = face.bbox_norm
    cx, cy = bx + bw / 2.0, by + bh / 2.0
    dist = math.hypot(af_point_norm[0] - cx, af_point_norm[1] - cy)
    tol = max(0.12, 1.5 * max(bw, bh))
    return dist if dist <= tol else None


def _face_rank_key(face: DetectedFaceDiagnostic,
                   af_point_norm: tuple[float, float] | None) -> tuple[int, float]:
    """Higher is better: AF-matched verified face first, then verified faces weighted by area and
    mild centre preference, then remaining detections."""
    verified = face.det_score >= CROP_FACE_SCORE and face.width_ratio >= CROP_FACE_MIN_WIDTH
    if verified:
        af_dist = _face_matches_af(face, af_point_norm)
        if af_dist is not None:
            return (3, -af_dist)
    bx, by, bw, bh = face.bbox_norm
    cx, cy = bx + bw / 2.0, by + bh / 2.0
    center_w = math.exp(-0.5 * (((cx - 0.5) / 0.5) ** 2 + ((cy - 0.5) / 0.5) ** 2))
    area_score = (bw * bh) * (0.65 + 0.35 * center_w)
    return (2 if verified else 1, area_score)


def detect_faces(rgb: np.ndarray, g: np.ndarray, yunet_path: Path | None,
                 landmarker_path: Path | None = None, *,
                 af_point_norm: tuple[float, float] | None = None,
                 ) -> list[DetectedFaceDiagnostic]:
    """YuNet faces on the half decode, ranked with AF-point match first then verified area +
    centre weight (index 0 = main face), with eye-patch / face sharpness and a grey thumbnail.
    Landmarks only for a main face >= 4.7% of the short side; [] when YuNet is unavailable."""
    if yunet_path is None:
        return []
    h, w = rgb.shape[:2]
    ds = min(1.0, FACE_DET_LONG / max(h, w))
    dw, dh = max(1, round(w * ds)), max(1, round(h * ds))
    small = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA) if ds < 1 else rgb
    _, rows = _yunet(yunet_path, (dw, dh)).detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if rows is None or not len(rows):
        return []
    short = float(min(w, h))
    faces: list[DetectedFaceDiagnostic] = []
    for r in rows:
        fx, fy, fw, fh = (float(v) / ds for v in r[:4])
        det_score = float(r[14])
        width_ratio = fw / short
        if width_ratio < FACE_STORE_MIN_WIDTH and det_score < 0.90:
            continue
        ex = (float(r[4]) + float(r[6])) / 2 / ds
        ey = (float(r[5]) + float(r[7])) / 2 / ds
        face = DetectedFaceDiagnostic(
            face_idx=0, bbox_norm=(fx / w, fy / h, fw / w, fh / h), det_score=det_score,
            width_ratio=width_ratio, eye_center_xy_norm=(ex / w, ey / h))
        x0, y0 = max(0, int(fx)), max(0, int(fy))
        x1, y1 = min(w, int(fx + fw)), min(h, int(fy + fh))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            box = g[y0:y1, x0:x1]
            face.face_sharpness = _lapvar(cv2.Laplacian(box, cv2.CV_32F))
            face.thumb_gray = cv2.resize(box, (THUMB, THUMB),
                                         interpolation=cv2.INTER_AREA).tobytes()
        rad = max(12, int(fw * 0.12))
        eyes = []
        for px, py in ((r[4], r[5]), (r[6], r[7])):
            cx, cy = int(float(px) / ds), int(float(py) / ds)
            patch = g[max(0, cy - rad):cy + rad, max(0, cx - rad):cx + rad]
            if patch.shape[0] >= 8 and patch.shape[1] >= 8:
                eyes.append(_lapvar(cv2.Laplacian(patch, cv2.CV_32F)))
        if eyes:
            face.eye_sharpness_max, face.eye_sharpness_min = max(eyes), min(eyes)
        faces.append(face)
    if not faces:
        return []
    faces.sort(key=lambda f: _face_rank_key(f, af_point_norm), reverse=True)
    for k, f in enumerate(faces):
        f.face_idx = k
    if landmarker_path is not None and faces[0].width_ratio >= LM_MIN_WIDTH_RATIO:
        _landmark_face(rgb, faces[0], _landmarker(landmarker_path))
    return faces


def _tiles(lap: np.ndarray) -> tuple[float, float, float, float]:
    h, w = lap.shape
    vals = []
    for i in range(GRID):
        for j in range(GRID):
            t = lap[h * i // GRID:h * (i + 1) // GRID, w * j // GRID:w * (j + 1) // GRID]
            vals.append((_lapvar(t), (j + 0.5) / GRID, (i + 0.5) / GRID))
    best = max(vals, key=lambda t: t[0])
    return best[0], float(np.median([v[0] for v in vals])), best[1], best[2]


def _saliency_split(lap: np.ndarray, grid: list[float]) -> tuple[float, float] | None:
    """p90 of block log Laplacian energy inside / outside the top-30% saliency mask."""
    sal = np.asarray(grid, np.float32)
    n = int(round(math.sqrt(sal.size)))
    if n * n != sal.size or n < 2:
        return None
    mask = (sal.reshape(n, n) >= np.percentile(sal, 70)).astype(np.float32)
    h, w = lap.shape
    blk = max(16, min(h, w) // 40)
    bw, bh = max(1, w // blk), max(1, h // blk)
    lap_b = np.log1p(cv2.resize(lap * lap, (bw, bh), interpolation=cv2.INTER_AREA))
    mb = cv2.resize(mask, (bw, bh), interpolation=cv2.INTER_LINEAR)
    inside, outside = mb > 0.5, mb < 0.5
    if inside.sum() < 4 or outside.sum() < 4:
        return None
    return float(np.percentile(lap_b[inside], 90)), float(np.percentile(lap_b[outside], 90))


def _sharpness_grid(lap: np.ndarray, n: int = 16) -> np.ndarray:
    """n x n normalised local sharpness map from the half decode's Laplacian energy."""
    blk = np.log1p(cv2.resize(lap * lap, (n, n), interpolation=cv2.INTER_AREA))
    lo, hi = float(np.percentile(blk, 15)), float(np.percentile(blk, 99))
    if hi - lo <= 1e-6:
        return np.zeros((n, n), np.float32)
    norm = np.clip((blk - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    return cv2.GaussianBlur(norm, (0, 0), 0.8)


def _sample_grid(grid_2d: np.ndarray, pt: tuple[float, float]) -> float:
    n = grid_2d.shape[0]
    ix = min(n - 1, max(0, int(pt[0] * n)))
    iy = min(n - 1, max(0, int(pt[1] * n)))
    return float(grid_2d[iy, ix])


def _focus_weighted_saliency_peak(sharp_grid: np.ndarray,
                                  sal_grid: list[float]) -> tuple[float, float] | None:
    """Peak mode of (saliency x local sharpness x mild centre prior) on the n x n grid.

    Never lands in empty space between two subjects or inside a bridge arch, and prefers the
    in-focus salient subject (e.g. sharp foreground pigeon over blurred background landmark)
    while keeping a prominent blurry subject above irrelevant sharp background texture."""
    arr = np.asarray(sal_grid, np.float32)
    n = int(round(math.sqrt(arr.size)))
    if n * n != arr.size or n < 2:
        return None
    s_raw = arr.reshape(n, n)
    if float(s_raw.max() - s_raw.min()) <= 1e-6:
        return None
    s_smooth = cv2.GaussianBlur(s_raw, (0, 0), 0.8)
    s_max = float(s_smooth.max())
    if s_max > 1e-6:
        s_smooth = s_smooth / s_max
    f_grid = (sharp_grid if sharp_grid.shape == (n, n)
              else cv2.resize(sharp_grid, (n, n), interpolation=cv2.INTER_AREA))
    ys, xs = np.mgrid[0:n, 0:n]
    cx_g, cy_g = (xs + 0.5) / n, (ys + 0.5) / n
    center_prior = np.exp(-0.5 * (((cx_g - 0.5) / 0.5) ** 2 + ((cy_g - 0.5) / 0.5) ** 2))
    combined = (0.15 + 0.85 * s_smooth) * (0.40 + 0.60 * f_grid) * (0.80 + 0.20 * center_prior)
    py, px = np.unravel_index(int(np.argmax(combined)), combined.shape)
    y0, y1 = max(0, py - 1), min(n, py + 2)
    x0, x1 = max(0, px - 1), min(n, px + 2)
    patch = np.maximum(combined[y0:y1, x0:x1] - float(combined.min()), 0.0)
    if float(patch.sum()) <= 1e-12:
        return ((px + 0.5) / n, (py + 0.5) / n)
    ly, lx = np.mgrid[y0:y1, x0:x1]
    cx = float(((lx + 0.5) * patch).sum() / patch.sum()) / n
    cy = float(((ly + 0.5) * patch).sum() / patch.sum()) / n
    return (min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0))


def _af_looks_recomposed(af_pt: tuple[float, float], sharp_grid: np.ndarray,
                         sal_grid: list[float] | None) -> bool:
    """True when a dead-centre AF point sits on an unfocused, non-salient patch (AF-S centre lock
    followed by focus-and-recompose onto empty sky or background)."""
    if math.hypot(af_pt[0] - 0.5, af_pt[1] - 0.5) > 0.04:
        return False
    if float(sharp_grid.max()) <= 0.1 or _sample_grid(sharp_grid, af_pt) >= 0.20:
        return False
    if not sal_grid:
        return True
    arr = np.asarray(sal_grid, np.float32)
    n = int(round(math.sqrt(arr.size)))
    if n * n != arr.size or n < 2 or float(arr.max()) <= 1e-6:
        return True
    return _sample_grid(arr.reshape(n, n), af_pt) < 0.25


def analyze_half_diagnostic(half_rgb: np.ndarray, *,
                            dino_saliency_centroid: tuple[float, float] | None = None,
                            dino_saliency_grid_16x16: list[float] | None = None,
                            af_point_norm: tuple[float, float] | None = None,
                            shutter_s: float | None = None,
                            focal_35mm: float | None = None,
                            focal_mm: float | None = None,
                            yunet_path: Path | None = None,
                            landmarker_path: Path | None = None,
                            crop_size: int = 768) -> HalfDiagnosticResult:
    """Faces, the 1:1 diagnostic crop and the classical sharpness / blur metrics of one upright
    half decode (HxWx3 uint8 RGB). Focus crop priority:

    1. face_af        verified face (>= 0.80, >= 3.5% width) matching the camera AF point
    2. af_point       camera AF lock point (skipped if dead-centre & empty focus-and-recompose)
    3. face           verified face when AF point is absent or tripped by focus-and-recompose
    4. saliency_focus peak of (DINOv2 saliency x local half-decode sharpness)
    5. saliency       DINOv2 saliency peak when only the point (no 16x16 grid) is given
    6. sharpest_tile  local variance fallback when neither face, AF point nor saliency exists"""
    if half_rgb.ndim != 3 or half_rgb.shape[2] != 3 or half_rgb.dtype != np.uint8:
        raise ValueError(f"expected HxWx3 uint8 RGB, got {half_rgb.shape} {half_rgb.dtype}")
    g = cv2.cvtColor(half_rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    sharp_grid = _sharpness_grid(lap)
    yunet = find_model_file(YUNET_NAMES, yunet_path)
    landmarker = find_model_file(LANDMARKER_NAMES, landmarker_path)
    if af_point_norm is not None:
        faces = detect_faces(half_rgb, g, yunet, landmarker, af_point_norm=af_point_norm)
    else:
        faces = detect_faces(half_rgb, g, yunet, landmarker)
    verified = [f for f in faces if f.det_score >= CROP_FACE_SCORE
                and f.width_ratio >= CROP_FACE_MIN_WIDTH]

    center: tuple[float, float] | None = None
    source = "sharpest_tile"
    if verified and af_point_norm is not None \
            and _face_matches_af(verified[0], af_point_norm) is not None:
        center, source = verified[0].eye_center_xy_norm, "face_af"
    elif af_point_norm is not None \
            and not _af_looks_recomposed(af_point_norm, sharp_grid, dino_saliency_grid_16x16):
        center, source = af_point_norm, "af_point"
    elif verified:
        center, source = verified[0].eye_center_xy_norm, "face"
    else:
        sf = (_focus_weighted_saliency_peak(sharp_grid, dino_saliency_grid_16x16)
              if dino_saliency_grid_16x16 else None)
        if sf is not None:
            center, source = sf, "saliency_focus"
        elif dino_saliency_centroid is not None:
            center, source = dino_saliency_centroid, "saliency"
    crop_jpeg, box = crop_focus_patch_1to1(half_rgb, center, crop_size)

    tmax, tmed, tcx, tcy = _tiles(lap)
    x0, y0 = box["cx"] - box["w"] // 2, box["cy"] - box["h"] // 2
    cg = g[y0:y0 + box["h"], x0:x0 + box["w"]]
    roi = _lapvar(cv2.Laplacian(cg, cv2.CV_32F))
    aniso, hf = spectral_anisotropy(cg)
    res = HalfDiagnosticResult(
        crop_jpeg=crop_jpeg, crop_box=box, crop_center_source=source, faces=faces,
        lapvar_half_global=_lapvar(lap), lapvar_tile_max=tmax, lapvar_tile_med=tmed,
        tile_max_cx=tcx, tile_max_cy=tcy, subject_mask_sharpness=roi,
        directional_anisotropy=aniso, spectral_high_freq_ratio=hf,
        safe_shutter_ratio=safe_shutter_ratio(shutter_s, focal_35mm, focal_mm))
    split = _saliency_split(lap, dino_saliency_grid_16x16) if dino_saliency_grid_16x16 else None
    if split is not None:
        res.dino_roi_lap_p90 = split[0]
        res.subject_bg_sharpness_ratio = float(math.exp(split[0] - split[1]))
    else:
        # no mask: the crop against the frame's median tile (variance ratio)
        res.subject_bg_sharpness_ratio = float(math.exp(roi - tmed))
    return res


# --------------------------------------------------------------------------- preview exposure

def analyze_preview_exposure(upright_srgb_preview: np.ndarray,
                             faces: list[DetectedFaceDiagnostic] | None = None
                             ) -> PreviewExposureResult:
    """Exposure of the upright sRGB embedded preview (HxWx3 uint8 RGB): mean grey and the
    clipped fractions; each face gets preview_face_mean and inner_clip_hi (white-clipped share
    of the inner 60% of its box, so a window behind the head does not count). Faces come from
    the half decode; their normalised boxes apply because both images show the full frame."""
    im = upright_srgb_preview
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) if im.ndim == 3 else im
    out = PreviewExposureResult(mean_prev=float(g.mean()),
                                clip_hi_prev=float((g >= CLIP_HI).mean()),
                                clip_lo_prev=float((g <= CLIP_LO).mean()))
    h, w = g.shape
    for f in faces or []:
        bx, by, bw, bh = f.bbox_norm
        x0, x1 = max(0, int(bx * w)), min(w, int((bx + bw) * w))
        y0, y1 = max(0, int(by * h)), min(h, int((by + bh) * h))
        crop = g[y0:y1, x0:x1]
        if crop.size < 16:
            continue
        ch, cw = crop.shape
        inner = crop[int(ch * 0.2):int(ch * 0.8), int(cw * 0.2):int(cw * 0.8)]
        f.preview_face_mean = float(crop.mean())
        f.inner_clip_hi = float((inner >= CLIP_HI).mean()) if inner.size else 0.0
    return out
