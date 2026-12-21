"""Unit tests for rawselect.stages: half-decode diagnostics (synthetic images, plus the real
YuNet / FaceLandmarker models when tmp/ has them) and the pure cull engine."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from rawselect.common.types import CullTier
from rawselect.stages import (
    CullFrameInput,
    DetectedFaceDiagnostic,
    analyze_half_diagnostic,
    analyze_preview_exposure,
    build_scenes,
    cull_shoot,
    safe_shutter_ratio,
    scene_category,
)
from rawselect.stages import face_and_classical as fac

REPO = Path(__file__).resolve().parents[2]
STAGES = REPO / "backend" / "src" / "rawselect" / "stages"
YUNET = REPO / "tmp" / "yunet.onnx"
LANDMARKER = REPO / "tmp" / "face_landmarker.task"
FACE_CROP = REPO / "tmp" / "exp5b_crops" / "0423__NJS0047_arw_f0_w376.png"
NO_MODEL = Path("does-not-exist.onnx")


# --------------------------------------------------------------------------- synthetic images

def textured(h: int = 1200, w: int = 1600, seed: int = 0) -> np.ndarray:
    """Natural-ish 1/f grey texture as uint8 RGB."""
    rng = np.random.default_rng(seed)
    spec = np.fft.fft2(rng.standard_normal((h, w)))
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    spec /= np.maximum(np.hypot(fx, fy), 1.0 / max(h, w))
    img = np.real(np.fft.ifft2(spec))
    img = (img - img.mean()) / img.std() * 45 + 128
    g = np.clip(img, 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def motion_blur(rgb: np.ndarray, length: int = 9, angle: float = 25.0) -> np.ndarray:
    k = np.zeros((length * 2 + 1, length * 2 + 1), np.float32)
    c = length
    dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    for t in np.linspace(-length / 2, length / 2, length * 8):
        k[int(round(c + t * dy)), int(round(c + t * dx))] = 1.0
    return cv2.filter2D(rgb, -1, k / k.sum())


def pillbox(rgb: np.ndarray, r: float = 3.5) -> np.ndarray:
    n = int(math.ceil(r)) * 2 + 1
    yy, xx = np.mgrid[:n, :n] - n // 2
    k = (np.hypot(xx, yy) <= r).astype(np.float32)
    return cv2.filter2D(rgb, -1, k / k.sum())


def test_stages_never_import_torch():
    for py in STAGES.glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any(m.split(".")[0] == "torch" for m in names), py.name


def test_anisotropy_separates_motion_blur_from_defocus():
    sharp, motion, defocus = [], [], []
    for seed in range(4):
        img = textured(seed=seed)
        kw = {"yunet_path": NO_MODEL, "landmarker_path": NO_MODEL}
        sharp.append(analyze_half_diagnostic(img, **kw))
        motion.append(analyze_half_diagnostic(motion_blur(img), **kw))
        defocus.append(analyze_half_diagnostic(pillbox(img), **kw))
    for s, m, d in zip(sharp, motion, defocus, strict=True):
        assert m.directional_anisotropy > d.directional_anisotropy + 0.3
        assert m.directional_anisotropy > s.directional_anisotropy + 0.3
        assert s.subject_mask_sharpness > m.subject_mask_sharpness
        assert s.subject_mask_sharpness > d.subject_mask_sharpness
        assert s.spectral_high_freq_ratio > d.spectral_high_freq_ratio
        assert s.faces == [] and m.faces == []
        assert len(s.crop_jpeg) > 1000 and s.crop_box["w"] == 768 == s.crop_box["h"]
    assert min(m.directional_anisotropy for m in motion) > \
        max(d.directional_anisotropy for d in defocus)


def test_half_metrics_shapes_and_shutter():
    img = textured()
    res = analyze_half_diagnostic(img, shutter_s=1 / 30, focal_35mm=85.0,
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.lapvar_tile_max >= res.lapvar_tile_med
    assert 0 < res.tile_max_cx < 1 and 0 < res.tile_max_cy < 1
    assert res.safe_shutter_ratio == pytest.approx(85 / 30)
    assert res.dino_roi_lap_p90 is None and res.subject_bg_sharpness_ratio > 0
    assert safe_shutter_ratio(1 / 100, None, 24.0) == pytest.approx(36 / 100)
    assert safe_shutter_ratio(1 / 100, None, None) == pytest.approx(0.35)
    assert safe_shutter_ratio(None, 50.0) is None


def test_crop_centres_on_sharpest_tile():
    h, w = 2000, 3000
    img = np.full((h, w, 3), 120, np.uint8)
    img[1400:1800, 2300:2700] = textured(400, 400, seed=3)
    res = analyze_half_diagnostic(img, yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "sharpest_tile"
    assert abs(res.crop_box["cx"] - 2500) < 150 and abs(res.crop_box["cy"] - 1600) < 150


def test_crop_centres_on_saliency_then_face(monkeypatch):
    h, w = 2000, 3000
    img = textured(h, w, seed=4)
    grid = [k * 1e-3 for k in range(256)]
    for r in range(4, 8):
        for c in range(2, 6):
            grid[r * 16 + c] = 1.0
    # With a 16x16 saliency grid -> focus-weighted saliency peak inside the hot patch
    res = analyze_half_diagnostic(img, dino_saliency_centroid=(0.25, 0.35),
                                  dino_saliency_grid_16x16=grid,
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "saliency_focus"
    assert abs(res.crop_box["cx"] - 750) < 200 and abs(res.crop_box["cy"] - 750) < 200
    assert res.dino_roi_lap_p90 is not None and res.subject_bg_sharpness_ratio > 0

    # With centroid only (no 16x16 grid) -> plain saliency
    res = analyze_half_diagnostic(img, dino_saliency_centroid=(0.25, 0.35),
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "saliency"
    assert (res.crop_box["cx"], res.crop_box["cy"]) == (750, 700)

    face = DetectedFaceDiagnostic(0, (0.70, 0.60, 0.10, 0.15), 0.9, 0.15, (0.75, 0.66))
    monkeypatch.setattr(fac, "detect_faces", lambda *a, **k: [face])
    res = analyze_half_diagnostic(img, dino_saliency_centroid=(0.25, 0.35),
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "face"
    assert (res.crop_box["cx"], res.crop_box["cy"]) == (2250, 1320)
    # Low-confidence hallucination (< 0.80) must NOT hijack the focus crop
    face.det_score = 0.72
    res = analyze_half_diagnostic(img, dino_saliency_centroid=(0.25, 0.35),
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "saliency"
    # Tiny distant face (< 3.5% width_ratio) must NOT hijack the focus crop either
    face.det_score, face.width_ratio = 0.92, 0.015
    res = analyze_half_diagnostic(img, dino_saliency_centroid=(0.25, 0.35),
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "saliency"


def test_crop_priority_af_point_face_af_and_bimodal_saliency(monkeypatch):
    h, w = 2000, 3000
    # Bimodal scene: left half blurred landmark, right side sharp foreground subject (pigeon)
    img = np.full((h, w, 3), 110, np.uint8)
    img[700:1300, 300:900] = cv2.GaussianBlur(textured(600, 600, seed=10), (0, 0), 9.0)
    img[700:1300, 2000:2600] = textured(600, 600, seed=11)
    grid = [0.05] * 256
    for r in range(6, 10):
        for c in range(2, 5):
            grid[r * 16 + c] = 1.0          # blurred background landmark
        for c in range(11, 14):
            grid[r * 16 + c] = 0.85         # sharp foreground pigeon

    # Without AF point: saliency_focus must land on the SHARP right subject, never empty centre
    res = analyze_half_diagnostic(img, dino_saliency_grid_16x16=grid,
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "saliency_focus"
    assert res.crop_box["cx"] > 1900

    # With non-centre AF point (no face): camera AF point wins directly
    res = analyze_half_diagnostic(img, dino_saliency_grid_16x16=grid,
                                  af_point_norm=(0.75, 0.50),
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "af_point"
    assert abs(res.crop_box["cx"] - 2250) < 5 and abs(res.crop_box["cy"] - 1000) < 5

    # Dead-centre AF point on flat empty sky -> focus-and-recompose guard falls back to sharp peak
    res = analyze_half_diagnostic(img, dino_saliency_grid_16x16=grid,
                                  af_point_norm=(0.50, 0.50),
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "saliency_focus"
    assert res.crop_box["cx"] > 1900

    # Small crowd face far from AF point: AF point wins over tiny corner bystander
    small_corner = DetectedFaceDiagnostic(0, (0.85, 0.80, 0.04, 0.06), 0.88, 0.05, (0.87, 0.83))
    monkeypatch.setattr(fac, "detect_faces", lambda *a, **k: [small_corner])
    res = analyze_half_diagnostic(img, dino_saliency_grid_16x16=grid,
                                  af_point_norm=(0.20, 0.50),
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "af_point"

    # Even a larger side bystander face far from a valid non-centre AF point must NOT hijack AF
    side_bystander = DetectedFaceDiagnostic(
        0, (0.82, 0.35, 0.12, 0.16), 0.93, 0.12, (0.88, 0.42))
    monkeypatch.setattr(fac, "detect_faces", lambda *a, **k: [side_bystander])
    res = analyze_half_diagnostic(img, dino_saliency_grid_16x16=grid,
                                  af_point_norm=(0.20, 0.50),
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "af_point"

    # Verified face matching AF point -> face_af wins
    af_face = DetectedFaceDiagnostic(0, (0.70, 0.42, 0.08, 0.12), 0.90, 0.10, (0.74, 0.47))
    monkeypatch.setattr(fac, "detect_faces", lambda *a, **k: [af_face])
    res = analyze_half_diagnostic(img, af_point_norm=(0.73, 0.48),
                                  yunet_path=NO_MODEL, landmarker_path=NO_MODEL)
    assert res.crop_center_source == "face_af"
    assert abs(res.crop_box["cx"] - int(0.74 * w)) < 5


def test_extract_af_point_norm_multibrand_and_rotations():
    from rawselect.ingest import extract_af_point_norm

    # Sony FocusLocation across all four LibRaw orient_flip rotations
    sony = {"MakerNotes:FocusLocation": "7952 5304 5964 1326"}     # (0.75, 0.25) sensor
    assert extract_af_point_norm(sony, orient_flip=0) == pytest.approx((0.75, 0.25))
    assert extract_af_point_norm(sony, orient_flip=3) == pytest.approx((0.25, 0.75))
    assert extract_af_point_norm(sony, orient_flip=5) == pytest.approx((0.25, 0.25))
    assert extract_af_point_norm(sony, orient_flip=6) == pytest.approx((0.75, 0.75))

    # Manual focus skips stale AF location
    assert extract_af_point_norm({**sony, "MakerNotes:FocusMode": "MF"}, orient_flip=0) is None
    # Invalid (0, 0) sentinel ignored
    assert extract_af_point_norm({"MakerNotes:FocusLocation": "7952 5304 0 0"}) is None

    # Nikon
    nikon = {"MakerNotes:AFImageWidth": 6000, "MakerNotes:AFImageHeight": 4000,
             "MakerNotes:AFAreaXPosition": 1800, "MakerNotes:AFAreaYPosition": 2400}
    assert extract_af_point_norm(nikon) == pytest.approx((0.30, 0.60))

    # Canon (centre-origin, y-up)
    canon = {"MakerNotes:AFImageWidth": 6000, "MakerNotes:AFImageHeight": 4000,
             "MakerNotes:AFAreaXPositions": "-600 1200",
             "MakerNotes:AFAreaYPositions": "400 -800",
             "MakerNotes:AFPointsInFocus": "1"}
    assert extract_af_point_norm(canon) == pytest.approx((0.70, 0.70))

    # Fujifilm
    fuji = {"MakerNotes:FocusPixel": "2000 1000"}
    assert extract_af_point_norm(
        fuji, raw_width=4000, raw_height=4000) == pytest.approx((0.5, 0.25))

    # Panasonic / Olympus
    pana = {"MakerNotes:AFPointPosition": "0.62 0.38"}
    assert extract_af_point_norm(pana) == pytest.approx((0.62, 0.38))


def test_preview_exposure_inner_face_clip():
    prev = np.full((1080, 1616, 3), 100, np.uint8)
    prev[:50] = 255
    prev[:10, :10] = 0
    face = DetectedFaceDiagnostic(0, (0.4, 0.4, 0.2, 0.2), 0.9, 0.2, (0.5, 0.45))
    fy0, fy1, fx0, fx1 = 432, 648, 646, 969
    prev[fy0:fy1, fx0:fx0 + 30] = 255          # bright window at the box edge: ignored
    out = analyze_preview_exposure(prev, [face])
    assert out.clip_hi_prev == pytest.approx((50 * 1616 - 100 + 216 * 30) / (1080 * 1616),
                                             rel=0.05)
    assert out.clip_lo_prev == pytest.approx(100 / (1080 * 1616))
    assert face.inner_clip_hi == 0.0 and face.preview_face_mean > 100
    prev[fy0 + 60:fy1 - 60, fx0 + 80:fx1 - 80] = 255
    analyze_preview_exposure(prev, [face])
    assert face.inner_clip_hi >= 0.10


@pytest.mark.skipif(not (YUNET.is_file() and FACE_CROP.is_file()),
                    reason="tmp/yunet.onnx or the face test crop is not on this box")
def test_real_yunet_and_landmarker():
    crop = cv2.cvtColor(cv2.imread(str(FACE_CROP)), cv2.COLOR_BGR2RGB)
    top = crop[: crop.shape[0] // 2]           # the file stacks two renderings of one face
    canvas = np.full((1600, 2400, 3), 90, np.uint8)
    y0, x0 = 300, 1200
    canvas[y0:y0 + top.shape[0], x0:x0 + top.shape[1]] = top
    lm = LANDMARKER if LANDMARKER.is_file() else NO_MODEL
    res = analyze_half_diagnostic(canvas, yunet_path=YUNET, landmarker_path=lm)
    assert res.faces, "YuNet found no face"
    f = res.faces[0]
    assert f.det_score >= 0.6 and f.width_ratio >= 0.047
    assert res.crop_center_source == "face"
    ex, ey = f.eye_center_xy_norm
    assert x0 / 2400 < ex < (x0 + top.shape[1]) / 2400
    assert y0 / 1600 < ey < (y0 + top.shape[0]) / 1600
    assert f.eye_sharpness_min is not None and f.face_sharpness is not None
    assert len(f.thumb_gray) == 32 * 32
    if lm is LANDMARKER:
        pytest.importorskip("mediapipe")
        assert f.blink_score is not None and 0 <= f.blink_score <= 1
        assert f.ear_min is not None and f.head_yaw is not None
    prev = cv2.resize(canvas, (1616, 1077), interpolation=cv2.INTER_AREA)
    analyze_preview_exposure(prev, res.faces)
    assert f.preview_face_mean is not None and f.inner_clip_hi is not None


# --------------------------------------------------------------------------- cull engine

THUMB = np.random.default_rng(7).integers(0, 255, 32 * 32, dtype=np.uint8).tobytes()


def emb(deg: float) -> np.ndarray:
    """2-D unit embedding; cos between two of them = cos(angle difference)."""
    return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))], np.float32)


def face(eye: float = 6.0, blink: float | None = 0.1, mean: float | None = 120.0,
         clip: float | None = 0.0, thumb: bytes = THUMB) -> DetectedFaceDiagnostic:
    return DetectedFaceDiagnostic(0, (0.40, 0.30, 0.10, 0.15), 0.95, 0.15, (0.45, 0.35),
                                  eye_sharpness_max=eye + 0.2, eye_sharpness_min=eye,
                                  face_sharpness=eye, blink_score=blink, thumb_gray=thumb,
                                  inner_clip_hi=clip, preview_face_mean=mean)


def frame(pid: int, t: float, deg: float, cat: str = "portrait", **kw) -> CullFrameInput:
    base = dict(photo_id=pid, capture_epoch=t, embedding=emb(deg), frame_cat=cat,
                diagnostic_source_kind="libraw_half", tone_family="camera_arw",
                topiq_crop=0.75, arniqa_crop=0.70, liqe_score=4.0, subject_mask_sharpness=6.0,
                directional_anisotropy=0.2, mean_prev=120.0)
    base.update(kw)
    return CullFrameInput(**base)


def by_id(decisions):
    return {d.photo_id: d for d in decisions}


def test_same_face_misfocus_rejected_sharp_bokeh_keeper_kept():
    frames = [
        frame(1, 0, 0, faces=[face(eye=6.0)], topiq_crop=0.80, subject_mask_sharpness=6.0),
        # same face, eye patch 0.14x as sharp; crop scores close enough not to trip the
        # general rule, so the face rule decides
        frame(2, 1, 10, faces=[face(eye=4.0)], topiq_crop=0.74, subject_mask_sharpness=5.5),
        # sharp eyes over a soft background (bokeh): low crop score is not a focus error
        frame(3, 2, 15, faces=[face(eye=6.1)], topiq_crop=0.72, subject_mask_sharpness=5.8,
              arniqa_crop=0.5),
    ]
    d = by_id(cull_shoot(frames))
    assert d[2].tier is CullTier.REJECT_HARD and d[2].deletable
    assert d[2].reasons == ["misfocus_subject"] and d[2].stars == 1
    assert d[1].tier is CullTier.KEEP and not d[1].deletable
    assert d[3].tier is CullTier.KEEP
    assert len({x.scene_id for x in d.values()}) == 1

    # a different person at the same place does not count as a sibling
    other = np.random.default_rng(99).integers(0, 255, 32 * 32, dtype=np.uint8).tobytes()
    frames[1].faces = [face(eye=4.0, thumb=other)]
    assert by_id(cull_shoot(frames))[2].tier is CullTier.KEEP


def test_soft_eye_ratio_is_review_suspect():
    frames = [frame(1, 0, 0, faces=[face(eye=6.0)]),
              frame(2, 1, 10, faces=[face(eye=6.0 + math.log(0.4))])]
    d = by_id(cull_shoot(frames))[2]
    assert d.tier is CullTier.REVIEW_SUSPECT and not d.deletable
    assert d.reasons == ["misfocus_subject"]


def test_single_frame_eye_sharpness_outlier_does_not_mass_reject_sharp_burst():
    # (a) 6-frame portrait burst where 1 frame has a specular eye-patch spike (5.58)
    # and 5 crisp frames sit at 4.32..4.37 with matching topiq_crop=0.78: none of the
    # 5 crisp frames may be flagged misfocus_subject or REJECT_HARD.
    burst = [
        frame(1, 0.0, 0, faces=[face(eye=5.58)], topiq_crop=0.79, subject_mask_sharpness=5.6),
        frame(2, 0.2, 2, faces=[face(eye=4.32)], topiq_crop=0.78, subject_mask_sharpness=5.5),
        frame(3, 0.4, 4, faces=[face(eye=4.34)], topiq_crop=0.78, subject_mask_sharpness=5.5),
        frame(4, 0.6, 6, faces=[face(eye=4.35)], topiq_crop=0.78, subject_mask_sharpness=5.5),
        frame(5, 0.8, 8, faces=[face(eye=4.36)], topiq_crop=0.78, subject_mask_sharpness=5.5),
        frame(6, 1.0, 10, faces=[face(eye=4.37)], topiq_crop=0.78, subject_mask_sharpness=5.5),
    ]
    d = by_id(cull_shoot(burst))
    for pid in range(2, 7):
        assert "misfocus_subject" not in d[pid].reasons
        assert d[pid].tier is not CullTier.REJECT_HARD

    # (b) 3-frame burst where a borderline ratio (~0.28) has topiq_crop within 0.02 of best:
    # downgraded to REVIEW_SUSPECT (not deletable), whereas genuine misfocus stays REJECT_HARD.
    borderline = [
        frame(1, 0.0, 0, faces=[face(eye=6.0)], topiq_crop=0.80),
        frame(2, 0.5, 5, faces=[face(eye=6.0 + math.log(0.28))], topiq_crop=0.78),
        frame(3, 1.0, 10, faces=[face(eye=6.0)], topiq_crop=0.79),
    ]
    d = by_id(cull_shoot(borderline))
    assert d[2].tier is CullTier.REVIEW_SUSPECT and not d[2].deletable
    assert d[2].reasons == ["misfocus_subject"]

    genuine = [
        frame(1, 0.0, 0, faces=[face(eye=6.0)], topiq_crop=0.80),
        frame(2, 0.5, 5, faces=[face(eye=4.0)], topiq_crop=0.70),
        frame(3, 1.0, 10, faces=[face(eye=6.0)], topiq_crop=0.79),
    ]
    d = by_id(cull_shoot(genuine))
    assert d[2].tier is CullTier.REJECT_HARD and d[2].deletable
    assert d[2].reasons == ["misfocus_subject"]


def test_aeb_exposure_bracket_protected_from_exposure_off_and_reject_dup():
    # (a) 3-frame portrait AEB bracket (-2, 0, +2 EV): all 3 stay KEEP (not deletable,
    # no exposure_off, no worse_in_group).
    aeb = [
        frame(1, 0.0, 0, faces=[face(mean=35.0)], mean_prev=35.0,
              topiq_crop=0.62, arniqa_crop=0.65, exposure_bias=-2.0),
        frame(2, 0.3, 1, faces=[face(mean=120.0)], mean_prev=120.0,
              topiq_crop=0.88, arniqa_crop=0.85, exposure_bias=0.0),
        frame(3, 0.6, 2, faces=[face(mean=225.0)], mean_prev=225.0,
              topiq_crop=0.65, arniqa_crop=0.68, exposure_bias=2.0),
    ]
    d = by_id(cull_shoot(aeb))
    for pid in (1, 2, 3):
        assert d[pid].tier is CullTier.KEEP and not d[pid].deletable
        assert "exposure_off" not in d[pid].reasons
        assert "worse_in_group" not in d[pid].reasons

    # (b) 3-frame manual-mode shutter bracket (fixed f/4, ISO 100, bias 0 EV): all 3 stay KEEP.
    manual_aeb = [
        frame(1, 0.0, 0, faces=[face(mean=35.0)], mean_prev=35.0,
              topiq_crop=0.62, arniqa_crop=0.65,
              exposure_bias=0.0, f_number=4.0, iso=100, shutter_s=1 / 500),
        frame(2, 0.4, 1, faces=[face(mean=120.0)], mean_prev=120.0,
              topiq_crop=0.88, arniqa_crop=0.85,
              exposure_bias=0.0, f_number=4.0, iso=100, shutter_s=1 / 125),
        frame(3, 0.8, 2, faces=[face(mean=225.0)], mean_prev=225.0,
              topiq_crop=0.65, arniqa_crop=0.68,
              exposure_bias=0.0, f_number=4.0, iso=100, shutter_s=1 / 30),
    ]
    d = by_id(cull_shoot(manual_aeb))
    for pid in (1, 2, 3):
        assert d[pid].tier is CullTier.KEEP and not d[pid].deletable
        assert "exposure_off" not in d[pid].reasons
        assert "worse_in_group" not in d[pid].reasons

    # (c) Control: normal portrait burst at constant bias=0 and shutter=1/250 where 1 frame
    # has a flash misfire (mean_prev=40 vs 120) STILL gets exposure_off (REJECT_HARD).
    misfire = [
        frame(1, 0.0, 0, faces=[face(mean=120.0)], mean_prev=120.0,
              exposure_bias=0.0, f_number=4.0, iso=100, shutter_s=1 / 250),
        frame(2, 0.3, 1, faces=[face(mean=40.0)], mean_prev=40.0,
              exposure_bias=0.0, f_number=4.0, iso=100, shutter_s=1 / 250),
        frame(3, 0.6, 2, faces=[face(mean=120.0)], mean_prev=120.0,
              exposure_bias=0.0, f_number=4.0, iso=100, shutter_s=1 / 250),
    ]
    d = by_id(cull_shoot(misfire))
    assert d[2].tier is CullTier.REJECT_HARD and d[2].deletable
    assert "exposure_off" in d[2].reasons


def test_standalone_severe_directional_blur():
    frames = [frame(1, 0, 0, cat="landscape", arniqa_crop=0.25, topiq_crop=0.25,
                    directional_anisotropy=0.7, safe_shutter_ratio=3.0)]
    d = cull_shoot(frames)[0]
    assert d.tier is CullTier.REJECT_HARD and d.deletable and d.reasons == ["motion_blur"]

    frames = [frame(1, 0, 0, cat="landscape", arniqa_crop=0.48, topiq_crop=0.6,
                    directional_anisotropy=0.6, safe_shutter_ratio=2.0)]
    d = cull_shoot(frames)[0]
    assert d.tier is CullTier.REVIEW_SUSPECT and not d.deletable
    assert d.reasons == ["motion_blur"]

    # slow shutter + moderate anisotropy is still motion; sharp single frame is kept
    frames = [frame(1, 0, 0, cat="documentary", arniqa_crop=0.40, directional_anisotropy=0.47,
                    safe_shutter_ratio=1.3),
              frame(2, 500, 0, cat="documentary")]
    d = by_id(cull_shoot(frames))
    assert d[1].reasons == ["motion_blur"] and d[1].tier is CullTier.REVIEW_SUSPECT
    assert d[2].tier is CullTier.KEEP

    # ultra-fast shutter (1/5000s @ 40mm) with straight architectural lines is NEVER motion_blur
    fast = [frame(1, 0, 0, cat="landscape", arniqa_crop=0.25, topiq_crop=0.25,
                  directional_anisotropy=0.75, safe_shutter_ratio=0.008)]
    assert cull_shoot(fast)[0].reasons == ["misfocus_subject"]

    # sharp subject over bokeh: lower crop Laplacian variance than a textured sibling must NOT
    # trip reject_hard when topiq_crop confirms the crop is equally sharp
    bokeh_pair = [
        frame(1, 0, 0, cat="landscape", topiq_crop=0.80, subject_mask_sharpness=7.5),
        frame(2, 1, 5, cat="landscape", topiq_crop=0.82, subject_mask_sharpness=5.0),
    ]
    assert by_id(cull_shoot(bokeh_pair))[2].tier is CullTier.KEEP


def test_relative_blur_in_documentary_scene():
    frames = [frame(1, 0, 0, cat="documentary", topiq_crop=0.85),
              frame(2, 1, 8, cat="documentary", topiq_crop=0.60, subject_mask_sharpness=5.9),
              frame(3, 2, 4, cat="documentary", topiq_crop=0.72, subject_mask_sharpness=5.9)]
    d = by_id(cull_shoot(frames))
    assert d[2].tier is CullTier.REJECT_HARD and d[2].reasons == ["misfocus_subject"]
    assert d[3].tier is CullTier.REVIEW_SUSPECT and not d[3].deletable
    assert d[1].tier is CullTier.KEEP


def test_corrupt_and_unsupported_raw():
    frames = [
        frame(1, 0, 0, cat="landscape", raw_health="corrupt_raw", topiq_crop=0.95,
              subject_mask_sharpness=9.0),
        frame(2, 1, 5, cat="landscape", topiq_crop=0.60, subject_mask_sharpness=6.0),
        frame(3, 2, 5, cat="landscape", raw_health="unsupported_raw", topiq_crop=0.10,
              arniqa_crop=0.1, subject_mask_sharpness=1.0, diagnostic_source_kind=None),
        frame(4, 3, 5, cat="landscape", diagnostic_source_kind=None, topiq_crop=None,
              arniqa_crop=None, subject_mask_sharpness=None),
    ]
    d = by_id(cull_shoot(frames))
    assert d[1].tier is CullTier.REVIEW_SUSPECT and not d[1].deletable
    assert d[1].reasons == ["corrupt_raw"] and d[1].stars == 1
    assert d[2].tier is CullTier.KEEP and d[2].reasons == []   # never compared to the corrupt
    assert not d[3].deletable and d[3].reasons == ["diagnostic_skipped_unsupported"]
    assert d[3].tier is CullTier.KEEP
    assert not d[4].deletable and d[4].reasons == ["diagnostic_missing"]


def test_same_source_and_tone_family_guards():
    frames = [
        frame(1, 0, 0, topiq_crop=0.85, subject_mask_sharpness=7.0, mean_prev=60.0,
              faces=[face(eye=7.0, mean=60.0)]),
        frame(2, 1, 10, diagnostic_source_kind="linear_dng_scaled_half", tone_family="lr_dng",
              topiq_crop=0.45, subject_mask_sharpness=4.0, mean_prev=200.0,
              faces=[face(eye=4.0, mean=200.0)]),
    ]
    d = by_id(cull_shoot(frames))
    assert d[2].tier is CullTier.KEEP and d[2].reasons == []
    assert d[1].tier is CullTier.KEEP

    # positive control: same source and tone family -> both rules fire
    frames[1].diagnostic_source_kind = "libraw_half"
    frames[1].tone_family = "camera_arw"
    d = by_id(cull_shoot(frames))
    assert d[2].tier is CullTier.REJECT_HARD
    assert "misfocus_subject" in d[2].reasons and "exposure_off" in d[2].reasons


def _portrait_burst(cat: str) -> list[CullFrameInput]:
    # 1-3 are near-duplicates (cos >= 0.97); 3 trails the group best clearly; 4 blinks while
    # its matched sibling 5 has open eyes; 6 is soft. Extra frames spread the percentiles.
    return [
        frame(1, 0, 0, cat=cat, topiq_crop=0.90, arniqa_crop=0.85, faces=[face()]),
        frame(2, 1, 2, cat=cat, topiq_crop=0.88, arniqa_crop=0.83, faces=[face()]),
        frame(3, 2, 4, cat=cat, topiq_crop=0.80, arniqa_crop=0.62, faces=[face()]),
        frame(4, 3, 20, cat=cat, faces=[face(blink=0.9)], topiq_crop=0.80, arniqa_crop=0.74),
        frame(5, 4, 30, cat=cat, faces=[face(blink=0.1)], topiq_crop=0.79, arniqa_crop=0.73),
        frame(6, 5, 12, cat=cat, topiq_crop=0.55, arniqa_crop=0.60, subject_mask_sharpness=4.0),
    ] + [frame(10 + k, 1000 + 500 * k, 90 + 40 * k, cat="landscape", topiq_crop=0.5,
               arniqa_crop=0.5) for k in range(4)]


def test_portrait_gets_dups_and_eyes():
    d = by_id(cull_shoot(_portrait_burst("portrait")))
    assert {d[i].scene_category for i in range(1, 7)} == {"portrait"}
    assert d[1].tier is CullTier.KEEP and d[1].stars >= 4 and d[1].group_id
    assert d[2].tier is CullTier.KEEP and d[2].group_id == d[1].group_id
    assert 2 <= d[2].stars < d[1].stars
    assert d[3].tier is CullTier.REJECT_DUP and d[3].deletable and d[3].stars == 1
    assert d[3].reasons == ["worse_in_group"]
    assert d[4].tier is CullTier.REJECT_HARD and d[4].reasons == ["eyes_closed"]
    assert d[5].tier is CullTier.KEEP
    assert d[6].tier is CullTier.REJECT_HARD and d[6].reasons == ["misfocus_subject"]

    d = by_id(cull_shoot(_portrait_burst("portrait"), ignore_eyes=True))
    assert d[4].tier is CullTier.KEEP and "eyes_closed" not in d[4].reasons
    assert d[3].tier is CullTier.REJECT_DUP


@pytest.mark.parametrize("cat", ["documentary", "landscape"])
def test_only_focus_for_documentary_and_landscape(cat):
    frames = _portrait_burst(cat)
    frames[3].mean_prev = 250.0                 # would be an exposure flag in a portrait
    frames[3].faces[0].preview_face_mean = 250.0
    d = by_id(cull_shoot(frames))
    assert all(x.group_id is None for x in d.values())
    assert d[3].tier is CullTier.KEEP and not d[3].deletable
    assert d[4].tier is CullTier.KEEP and d[4].reasons == []
    assert d[6].tier is CullTier.REJECT_HARD and d[6].reasons == ["misfocus_subject"]


def test_portrait_exposure_rules():
    frames = [frame(i, i, i * 3, faces=[face(mean=120.0)], mean_prev=120.0) for i in range(1, 6)]
    frames[2].mean_prev, frames[2].faces[0].preview_face_mean = 60.0, 60.0
    d = by_id(cull_shoot(frames))
    assert d[3].tier is CullTier.REJECT_HARD and d[3].reasons == ["exposure_off"]
    frames[2].faces[0].preview_face_mean = 120.0            # frame alone, >= 1 stop
    frames[2].mean_prev = 70.0
    d = by_id(cull_shoot(frames))
    assert d[3].tier is CullTier.REVIEW_SUSPECT and d[3].reasons == ["exposure_suspect"]
    frames[2].mean_prev = 120.0
    frames[2].faces[0].inner_clip_hi = 0.2                   # window-free inner face clipped
    d = by_id(cull_shoot(frames))
    assert d[3].tier is CullTier.REVIEW_SUSPECT and d[3].reasons == ["exposure_suspect"]


def test_scenes_and_category_vote():
    frames = [frame(1, 0, 0, cat="portrait"), frame(2, 10, 5, cat="portrait"),
              frame(3, 20, 8, cat="landscape"),
              frame(4, 200, 8, cat="landscape"),                 # time gap: new scene
              frame(5, 210, 70, cat="landscape"),                # looks different: new scene
              frame(6, 220, 70, cat=None),
              frame(7, 900, 0, cat=None)]
    from rawselect.stages.cull_engine import _unit
    scenes = build_scenes(frames, {f.photo_id: _unit(f.embedding) for f in frames})
    assert [[f.photo_id for f in s] for s in scenes] == [[1, 2, 3], [4], [5, 6], [7]]
    assert scene_category(scenes[0]) == ("portrait", False)
    assert scene_category(scenes[3]) == ("documentary", False)
    frames[2].category_manual = True
    assert scene_category(scenes[0]) == ("landscape", True)

    # no embeddings: chained by time alone
    for f in frames:
        f.embedding = None
    scenes = build_scenes(frames, dict.fromkeys((f.photo_id for f in frames), None))
    assert [len(s) for s in scenes] == [3, 3, 1]
    out = cull_shoot(frames)
    assert [x.photo_id for x in out] == [f.photo_id for f in frames]
