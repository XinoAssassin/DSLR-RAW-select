"""Shoot-level culling and grouping: CullFrameInput rows in, one CullFrameDecision per frame out
(the `cull_results` table). Pure and deterministic -- no I/O, no models, no torch.

Rules (docs/architecture.md §5.2b, docs/benchmarks.md §2.3, HANDOVER §8.5-8.11):

1. RAW health. corrupt_raw -> review_suspect, never deletable, never a reference sibling.
   unsupported_raw / missing half metrics -> no focus or blur judgement at all.
2. Scenes. Capture order; a frame joins the scene when the gap is <= 60 s and its DINOv2
   cosine to one of the scene's last 3 frames is >= 0.85 (time only without embeddings).
   Category = manual if set, else the SigLIP 2 majority; uncategorised -> documentary.
3. Comparisons only between SAME_SHOT siblings (cos >= 0.90) of the same scene that share
   the diagnostic source (libraw_half vs linear_dng_scaled_half); exposure only inside one
   tone family (camera_arw / lr_dng / camera_other).
4. Focus / blur (every category): same-face eye misfocus, same-shot relative blur, standalone
   severe blur; a flagged frame is tagged motion_blur or misfocus_subject by its anisotropy.
5. Portrait only: closed eyes, exposure off, near-duplicate groups with reject_dup.
   Documentary / landscape get the focus flags only (`only_focus`).

Sharpness values are log1p(Laplacian variance) (stages.face_and_classical), so a linear
variance ratio is exp(a - b). Thresholds are the M1 picks: tuned on few shoots, provisional."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from rawselect.common.types import CullTier

from .face_and_classical import DetectedFaceDiagnostic

SCENE_GAP_S = 60.0
SCENE_SIM = 0.85
SCENE_LOOKBACK = 3
SAME_SHOT = 0.90
DUP_SIM = 0.97

FACE_SCORE = 0.80
FACE_MIN_WIDTH = 0.047
FACE_CORR, FACE_POS, FACE_SIZE_LO, FACE_SIZE_HI = 0.60, 0.10, 0.75, 1.33

EYE_HARD, EYE_SOFT, EYE_TOPIQ_GAP = 0.30, 0.45, 0.12
EYE_OUTLIER_MIN_FRAMES = 4
EYE_OUTLIER_JUMP = math.log(2.0)   # top frame > 2x linear variance above 2nd-highest
EYE_OUTLIER_CAP = math.log(1.35)
EYE_EXTREME = 0.18
EYE_TOPIQ_NEAR_BEST = 0.03
BLUR_TOPIQ_HARD, BLUR_RATIO_HARD = 0.18, 0.22
BLUR_TOPIQ_SOFT, BLUR_RATIO_SOFT = 0.11, 0.35
SOLO_ARNIQA_HARD, SOLO_TOPIQ_HARD, SOLO_LIQE_HARD = 0.32, 0.30, 1.8
SOLO_ARNIQA_SOFT = 0.44
SOLO_SHUTTER, SOLO_ANISO, SOLO_ARNIQA_SLOW = 1.5, 0.55, 0.52
MOTION_ANISO, MOTION_ANISO_SLOW, MOTION_SHUTTER = 0.52, 0.45, 1.2
MOTION_MIN_SHUTTER = 0.35   # faster than ~1/(3*f) (e.g. 1/2000s @ 40mm) is edges, not shake
BLUR_RATIO_TOPIQ_CONFIRM = 0.05   # raw crop Laplacian drop needs TOPIQ confirmation on bokeh

BLINK_CLOSED, BLINK_OPEN, BLINK_SOLO = 0.60, 0.30, 0.80
EXPO_BOTH, EXPO_ONE, FACE_CLIP = 0.7, 1.0, 0.10
AEB_GAP_S = 4.0
AEB_MIN_BIAS_EV = 0.5
AEB_MANUAL_SHUTTER_STOPS = 0.8

DUP_GAP = 0.15
STAR_CUTS = ((0.90, 5), (0.65, 4), (0.30, 3))   # quality percentile -> stars; below -> 2

CATEGORIES = ("portrait", "documentary", "landscape")
DEFAULT_CATEGORY = "documentary"   # conservative: only focus marks


@dataclass(slots=True)
class CullFrameInput:
    photo_id: int
    capture_epoch: float | None = None
    embedding: np.ndarray | None = None              # DINOv2 (any norm)
    frame_cat: str | None = None                     # SigLIP 2 per-frame category
    category_manual: bool = False                    # frame_cat was set by the user
    raw_health: str = "ok"                           # ok | corrupt_raw | unsupported_raw
    diagnostic_source_kind: str | None = None        # libraw_half | linear_dng_scaled_half
    tone_family: str | None = None                   # camera_arw | lr_dng | camera_other
    faces: list[DetectedFaceDiagnostic] = field(default_factory=list)
    topiq_crop: float | None = None
    arniqa_crop: float | None = None
    liqe_score: float | None = None
    subject_mask_sharpness: float | None = None
    directional_anisotropy: float | None = None
    safe_shutter_ratio: float | None = None
    mean_prev: float | None = None
    exposure_bias: float | None = None
    shutter_s: float | None = None
    f_number: float | None = None
    iso: int | None = None


@dataclass(slots=True)
class CullFrameDecision:
    photo_id: int
    scene_id: str
    scene_category: str
    category_manual: bool
    group_id: str | None
    tier: CullTier
    deletable: bool
    stars: int
    quality_pct: float
    reasons: list[str]


# --------------------------------------------------------------------------- helpers

def _unit(e: np.ndarray | None) -> np.ndarray | None:
    if e is None:
        return None
    v = np.asarray(e, np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else None


def _cos(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    return None if a is None or b is None else float(a @ b)


def _has_diag(f: CullFrameInput) -> bool:
    return (f.raw_health == "ok" and f.diagnostic_source_kind is not None
            and (f.topiq_crop is not None or f.subject_mask_sharpness is not None))


def _main_face(f: CullFrameInput) -> DetectedFaceDiagnostic | None:
    return f.faces[0] if f.faces else None


def _thumb(face: DetectedFaceDiagnostic) -> np.ndarray | None:
    if not face.thumb_gray:
        return None
    t = np.frombuffer(face.thumb_gray, np.uint8).astype(np.float32)
    s = float(t.std())
    return (t - t.mean()) / s if s > 1e-6 else None


def same_face(a: DetectedFaceDiagnostic, b: DetectedFaceDiagnostic) -> bool:
    """Confident detections at the same place and size whose grey thumbnails correlate
    (HANDOVER §8.11: position and size alone matched bride with groom)."""
    if a.det_score < FACE_SCORE or b.det_score < FACE_SCORE or a.width_ratio <= 0:
        return False
    if not FACE_SIZE_LO <= b.width_ratio / a.width_ratio <= FACE_SIZE_HI:
        return False
    ca = (a.bbox_norm[0] + a.bbox_norm[2] / 2, a.bbox_norm[1] + a.bbox_norm[3] / 2)
    cb = (b.bbox_norm[0] + b.bbox_norm[2] / 2, b.bbox_norm[1] + b.bbox_norm[3] / 2)
    if abs(ca[0] - cb[0]) > FACE_POS or abs(ca[1] - cb[1]) > FACE_POS:
        return False
    ta, tb = _thumb(a), _thumb(b)
    if ta is None or tb is None or ta.size != tb.size:
        return False
    return float(ta @ tb) / ta.size >= FACE_CORR


def _matched_face(face: DetectedFaceDiagnostic,
                  other: CullFrameInput) -> DetectedFaceDiagnostic | None:
    return next((o for o in other.faces if same_face(face, o)), None)


def _stops(m: float, ref: float) -> float:
    """Approximate stops between two gamma-encoded 0-255 means (linearised with gamma 2.2)."""
    lin = lambda v: 255.0 * (max(v, 0.0) / 255.0) ** 2.2  # noqa: E731
    return math.log2((lin(m) + 1.0) / (lin(ref) + 1.0))


def _stars(q: float) -> int:
    return next((s for cut, s in STAR_CUTS if q >= cut), 2)


def _quality(frames: list[CullFrameInput]) -> dict[int, float]:
    """Mean shoot percentile of topiq_crop and arniqa_crop; 0.5 when neither is known."""
    cols = []
    for key in ("topiq_crop", "arniqa_crop"):
        vals = {f.photo_id: getattr(f, key) for f in frames if getattr(f, key) is not None}
        pct = {}
        if len(vals) >= 2:
            order = sorted(vals, key=lambda i: (vals[i], i))
            pct = {i: k / (len(order) - 1) for k, i in enumerate(order)}
        elif vals:
            pct = dict.fromkeys(vals, 0.5)
        cols.append(pct)
    out = {}
    for f in frames:
        v = [c[f.photo_id] for c in cols if f.photo_id in c]
        out[f.photo_id] = float(np.mean(v)) if v else 0.5
    return out


# --------------------------------------------------------------------------- scenes

def build_scenes(frames: list[CullFrameInput],
                 emb: dict[int, np.ndarray | None]) -> list[list[CullFrameInput]]:
    order = sorted(frames, key=lambda f: (f.capture_epoch is None, f.capture_epoch or 0.0,
                                          f.photo_id))
    scenes: list[list[CullFrameInput]] = []
    cur: list[CullFrameInput] = []
    for f in order:
        linked = False
        if cur and f.capture_epoch is not None and cur[-1].capture_epoch is not None \
                and f.capture_epoch - cur[-1].capture_epoch <= SCENE_GAP_S:
            sims = [_cos(emb[f.photo_id], emb[o.photo_id]) for o in cur[-SCENE_LOOKBACK:]]
            sims = [s for s in sims if s is not None]
            linked = max(sims) >= SCENE_SIM if sims else True   # no embeddings: time only
        if not linked and cur:
            scenes.append(cur)
            cur = []
        cur.append(f)
    if cur:
        scenes.append(cur)
    return scenes


def scene_category(scene: list[CullFrameInput]) -> tuple[str, bool]:
    manual = [f.frame_cat for f in scene if f.category_manual and f.frame_cat in CATEGORIES]
    if manual:
        return Counter(manual).most_common(1)[0][0], True
    votes = Counter(f.frame_cat for f in scene if f.frame_cat in CATEGORIES)
    if not votes:
        return DEFAULT_CATEGORY, False
    top = max(votes.values())
    # deterministic tie-break, conservative first
    for cat in ("documentary", "landscape", "portrait"):
        if votes.get(cat) == top:
            return cat, False
    return DEFAULT_CATEGORY, False


# --------------------------------------------------------------------------- rules

def _blur_tag(f: CullFrameInput) -> str:
    a, s = f.directional_anisotropy, f.safe_shutter_ratio
    if a is None:
        return "misfocus_subject"
    if s is not None and s < MOTION_MIN_SHUTTER:
        return "misfocus_subject"
    if a >= MOTION_ANISO or (a >= MOTION_ANISO_SLOW and (s or 0.0) >= MOTION_SHUTTER):
        return "motion_blur"
    return "misfocus_subject"


def _focus_flags(f: CullFrameInput, sibs: list[CullFrameInput]) -> list[tuple[str, str]]:
    """[(severity, reason)] from the focus / blur rules; severity is 'hard' or 'suspect'."""
    out: list[tuple[str, str]] = []
    tag = _blur_tag(f)
    face = _main_face(f)
    # same-face eye misfocus
    if face is not None and face.det_score >= FACE_SCORE and face.width_ratio >= FACE_MIN_WIDTH \
            and face.eye_sharpness_min is not None:
        matched = [(o, m) for o in sibs if (m := _matched_face(face, o)) is not None
                   and m.eye_sharpness_min is not None]
        if matched:
            all_eyes = sorted([face.eye_sharpness_min,
                               *(m.eye_sharpness_min for _, m in matched)])
            if len(all_eyes) >= EYE_OUTLIER_MIN_FRAMES \
                    and all_eyes[-1] - all_eyes[-2] > EYE_OUTLIER_JUMP:
                best = min(max(m.eye_sharpness_min for _, m in matched),
                           all_eyes[-2] + EYE_OUTLIER_CAP)
            else:
                best = max(m.eye_sharpness_min for _, m in matched)
            ratio = math.exp(face.eye_sharpness_min - best)
            tops = [o.topiq_crop for o, _ in matched if o.topiq_crop is not None]
            topiq_gap = (f.topiq_crop is not None and tops
                         and f.topiq_crop <= max(tops) - EYE_TOPIQ_GAP)
            topiq_near_best = bool(f.topiq_crop is not None and tops
                                   and f.topiq_crop >= max(tops) - EYE_TOPIQ_NEAR_BEST)
            if ratio <= EYE_EXTREME or (ratio <= EYE_HARD and not topiq_near_best) \
                    or (ratio <= EYE_SOFT and topiq_gap):
                out.append(("hard", tag))
            elif ratio <= EYE_SOFT:
                out.append(("suspect", tag))
    # general same-shot relative blur
    if sibs:
        tops = [o.topiq_crop for o in sibs if o.topiq_crop is not None]
        subs = [o.subject_mask_sharpness for o in sibs if o.subject_mask_sharpness is not None]
        gap = max(tops) - f.topiq_crop if tops and f.topiq_crop is not None else None
        ratio = (math.exp(f.subject_mask_sharpness - max(subs))
                 if subs and f.subject_mask_sharpness is not None else None)
        # Raw crop Laplacian variance drops when a crop contains more sky/bokeh than its sibling
        # even if the subject is sharp; require TOPIQ confirmation when TOPIQ is available.
        lap_confirmed = gap is None or gap >= BLUR_RATIO_TOPIQ_CONFIRM
        if (gap is not None and gap >= BLUR_TOPIQ_HARD) or \
                (ratio is not None and ratio <= BLUR_RATIO_HARD and lap_confirmed):
            out.append(("hard", tag))
        elif (gap is not None and gap >= BLUR_TOPIQ_SOFT) or \
                (ratio is not None and ratio <= BLUR_RATIO_SOFT and lap_confirmed):
            out.append(("suspect", tag))
    # standalone severe blur: absolute, so it also catches a burst that is shaky throughout
    ar, tq, lq = f.arniqa_crop, f.topiq_crop, f.liqe_score
    if ar is not None and ar <= SOLO_ARNIQA_HARD and (
            (tq is not None and tq <= SOLO_TOPIQ_HARD)
            or (lq is not None and lq <= SOLO_LIQE_HARD)):
        out.append(("hard", tag))
    elif not sibs and ar is not None and (
            ar <= SOLO_ARNIQA_SOFT
            or ((f.safe_shutter_ratio or 0.0) >= SOLO_SHUTTER
                and (f.directional_anisotropy or 0.0) >= SOLO_ANISO and ar <= SOLO_ARNIQA_SLOW)):
        out.append(("suspect", tag))
    return out


def _eye_flags(f: CullFrameInput, scene: list[CullFrameInput]) -> list[tuple[str, str]]:
    face = _main_face(f)
    if face is None or face.width_ratio < FACE_MIN_WIDTH or face.blink_score is None:
        return []
    if face.blink_score >= BLINK_CLOSED:
        for o in scene:
            if o is f or o.raw_health == "corrupt_raw":
                continue
            m = _matched_face(face, o)
            if m is not None and m.blink_score is not None and m.blink_score <= BLINK_OPEN:
                return [("hard", "eyes_closed")]
    if face.blink_score >= BLINK_SOLO:
        return [("suspect", "eyes_suspect")]
    return []


def _exposure_flags(f: CullFrameInput, sibs: list[CullFrameInput]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    face = _main_face(f)
    er = fe = None
    if f.mean_prev is not None:
        means = [o.mean_prev for o in sibs if o.mean_prev is not None]
        if means:
            er = _stops(f.mean_prev, float(np.median(means)))
    if face is not None and face.preview_face_mean is not None:
        fm = [m.preview_face_mean for o in sibs if (m := _matched_face(face, o)) is not None
              and m.preview_face_mean is not None]
        if fm:
            fe = _stops(face.preview_face_mean, float(np.median(fm)))
    if er is not None and fe is not None and abs(er) >= EXPO_BOTH and abs(fe) >= EXPO_BOTH \
            and er * fe > 0:
        out.append(("hard", "exposure_off"))
    elif (er is not None and abs(er) >= EXPO_ONE) or (fe is not None and abs(fe) >= EXPO_ONE):
        out.append(("suspect", "exposure_suspect"))
    if face is not None and face.inner_clip_hi is not None and face.inner_clip_hi >= FACE_CLIP \
            and not out:
        out.append(("suspect", "exposure_suspect"))
    return out


def _is_aeb_step(a: CullFrameInput, b: CullFrameInput, cos_ab: float | None) -> bool:
    """Two frames of the same shot taken within AEB_GAP_S with an intentional exposure step
    (camera AEB exposure_bias change, or manual-mode shutter bracketing at fixed f/ISO)."""
    if (a is b or a.raw_health == "corrupt_raw" or b.raw_health == "corrupt_raw"
            or a.capture_epoch is None or b.capture_epoch is None
            or abs(a.capture_epoch - b.capture_epoch) > AEB_GAP_S):
        return False
    if cos_ab is not None and cos_ab < SAME_SHOT:
        return False
    if (a.exposure_bias is not None and b.exposure_bias is not None
            and abs(a.exposure_bias - b.exposure_bias) >= AEB_MIN_BIAS_EV):
        return True
    return bool(
        (a.exposure_bias or 0.0) == (b.exposure_bias or 0.0)
        and cos_ab is not None and cos_ab >= DUP_SIM
        and a.shutter_s is not None and b.shutter_s is not None
        and a.shutter_s > 0 and b.shutter_s > 0
        and (a.f_number is not None or a.iso is not None)
        and a.f_number == b.f_number and a.iso == b.iso
        and abs(math.log2(a.shutter_s / b.shutter_s)) >= AEB_MANUAL_SHUTTER_STOPS
    )


def _aeb_frame_ids(scene: list[CullFrameInput],
                   emb: dict[int, np.ndarray | None]) -> set[int]:
    aeb: set[int] = set()
    for i, a in enumerate(scene):
        for b in scene[i + 1:]:
            if _is_aeb_step(a, b, _cos(emb[a.photo_id], emb[b.photo_id])):
                aeb.add(a.photo_id)
                aeb.add(b.photo_id)
    return aeb


def _differs_in_aeb_exposure(a: CullFrameInput, b: CullFrameInput,
                             aeb_ids: set[int]) -> bool:
    if a.photo_id not in aeb_ids or b.photo_id not in aeb_ids:
        return False
    if (a.exposure_bias is not None and b.exposure_bias is not None
            and abs(a.exposure_bias - b.exposure_bias) >= AEB_MIN_BIAS_EV):
        return True
    return bool(
        a.shutter_s is not None and b.shutter_s is not None
        and a.shutter_s > 0 and b.shutter_s > 0
        and abs(math.log2(a.shutter_s / b.shutter_s)) >= AEB_MANUAL_SHUTTER_STOPS
    )


# --------------------------------------------------------------------------- engine

def cull_shoot(frames: list[CullFrameInput], *, ignore_eyes: bool = False
               ) -> list[CullFrameDecision]:
    """One decision per input frame, in input order. ignore_eyes switches the eye rules off for
    the shoot (second-camera shoots: averted or lowered eyes are normal, HANDOVER §8.11)."""
    emb = {f.photo_id: _unit(f.embedding) for f in frames}
    quality = _quality(frames)
    decisions: dict[int, CullFrameDecision] = {}

    for scene in build_scenes(frames, emb):
        sid = f"scene-{scene[0].photo_id}"
        cat, manual = scene_category(scene)
        aeb_ids = _aeb_frame_ids(scene, emb)

        def same_shot(f: CullFrameInput, o: CullFrameInput) -> bool:
            c = _cos(emb[f.photo_id], emb[o.photo_id])
            return o is not f and c is not None and c >= SAME_SHOT  # noqa: B023

        for f in scene:
            reasons: list[tuple[str, str]] = []
            if f.raw_health == "corrupt_raw":
                decisions[f.photo_id] = CullFrameDecision(
                    f.photo_id, sid, cat, manual, None, CullTier.REVIEW_SUSPECT, False, 1,
                    quality[f.photo_id], ["corrupt_raw"])
                continue
            if _has_diag(f):
                sibs = [o for o in scene if same_shot(f, o) and _has_diag(o)
                        and o.diagnostic_source_kind == f.diagnostic_source_kind
                        and not _differs_in_aeb_exposure(f, o, aeb_ids)]
                reasons += _focus_flags(f, sibs)
            if cat == "portrait":
                if not ignore_eyes:
                    reasons += _eye_flags(f, scene)
                if f.photo_id not in aeb_ids:
                    tone_sibs = [o for o in scene if same_shot(f, o)
                                 and o.raw_health != "corrupt_raw"
                                 and f.tone_family is not None
                                 and o.tone_family == f.tone_family]
                    reasons += _exposure_flags(f, tone_sibs)
            skipped = None
            if f.raw_health == "unsupported_raw":
                skipped = "diagnostic_skipped_unsupported"
            elif not _has_diag(f):
                skipped = "diagnostic_missing"
            hard = any(s == "hard" for s, _ in reasons) and skipped != \
                "diagnostic_skipped_unsupported"
            names = list(dict.fromkeys(r for _, r in reasons))
            q = quality[f.photo_id]
            if hard:
                tier, deletable, stars = CullTier.REJECT_HARD, True, 1
            elif names:
                tier, deletable, stars = CullTier.REVIEW_SUSPECT, False, 2
            else:
                tier, deletable, stars = CullTier.KEEP, False, _stars(q)
                if skipped:
                    names = [skipped]
            decisions[f.photo_id] = CullFrameDecision(
                f.photo_id, sid, cat, manual, None, tier, deletable, stars, q, names)

        if cat == "portrait":
            _group_scene(scene, emb, decisions, quality, aeb_ids)

    return [decisions[f.photo_id] for f in frames]


def _group_scene(scene: list[CullFrameInput], emb: dict[int, np.ndarray | None],
                 decisions: dict[int, CullFrameDecision], quality: dict[int, float],
                 aeb_ids: set[int] | None = None) -> None:
    """Near-duplicate groups among surviving portrait frames (connected at cos >= DUP_SIM).
    Best member keeps 4-5 stars; members DUP_GAP or more below it become reject_dup; closer
    near-ties stay keep for the user, one star below the best (min 2). The crop scores behind
    the quality differ by diagnostic source, so reject_dup also needs the best's source."""
    aeb = aeb_ids or set()
    keep = [f for f in scene if decisions[f.photo_id].tier is CullTier.KEEP
            and emb[f.photo_id] is not None and _has_diag(f)]
    seen: set[int] = set()
    for f in keep:
        if f.photo_id in seen:
            continue
        comp, stack = [f], [f]
        seen.add(f.photo_id)
        while stack:
            x = stack.pop()
            for y in keep:
                if y.photo_id not in seen and float(emb[x.photo_id] @ emb[y.photo_id]) >= DUP_SIM:
                    seen.add(y.photo_id)
                    comp.append(y)
                    stack.append(y)
        if len(comp) < 2:
            continue
        gid = f"group-{min(c.photo_id for c in comp)}"
        best = max(comp, key=lambda c: (quality[c.photo_id], -c.photo_id))
        qb = quality[best.photo_id]
        best_stars = max(4, _stars(qb))
        for c in comp:
            d = decisions[c.photo_id]
            d.group_id = gid
            if c is best:
                d.stars = best_stars
            elif qb - quality[c.photo_id] >= DUP_GAP \
                    and c.diagnostic_source_kind == best.diagnostic_source_kind \
                    and not _differs_in_aeb_exposure(c, best, aeb):
                d.tier, d.deletable, d.stars = CullTier.REJECT_DUP, True, 1
                d.reasons = ["worse_in_group"]
            else:
                d.stars = max(2, min(_stars(quality[c.photo_id]), best_stars - 1))


__all__ = [
    "CullFrameDecision",
    "CullFrameInput",
    "build_scenes",
    "cull_shoot",
    "same_face",
    "scene_category",
]
