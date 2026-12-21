"""Single-RAW Display HDR export: a linear LibRaw decode, an HDR and an SDR rendition of it, and
an Ultra HDR gain-map JPEG (ISO 21496-1 + Ultra HDR v1 XMP + CIPA DC-007 MPF) written in pure
NumPy/OpenCV, without libultrahdr (docs/hdr-export-plan.md, Phase M4-A).

    decode_linear_raw -> apply_scene_adjustments -> tonemap_dual_renditions
                      -> encode_ultrahdr_jpeg

Every working buffer is an upright HxWx3 float32 in linear Display P3, where 1.0 is SDR diffuse
white. The SDR base is encoded with the sRGB curve and tagged with a Display P3 ICC profile; the
gain map is one luminance channel at half resolution. Readers that know neither ISO 21496-1 nor
the hdrgm XMP see the SDR base as an ordinary P3 JPEG.

No torch: this runs in rawselect-server and rawselect-worker. The source RAW is only read."""
from __future__ import annotations

import io
import logging
import math
import re
import struct
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rawpy

from rawselect.common.icc import _app2_icc_segments, _split_header, display_p3_icc

from .raw_decoder import RawCorruptError, RawDecodeError, RawUnsupportedError

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# colour
# ---------------------------------------------------------------------------

_D65 = (0.3127, 0.3290)
_REC2020_XY = ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046))
_P3_XY = ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060))


def _rgb_to_xyz(primaries: tuple[tuple[float, float], ...],
                white: tuple[float, float]) -> np.ndarray:
    def xyz(x: float, y: float) -> np.ndarray:
        return np.array([x / y, 1.0, (1.0 - x - y) / y])

    m = np.stack([xyz(*p) for p in primaries], axis=1)
    return m * np.linalg.solve(m, xyz(*white))


# linear Rec.2020 -> linear Display P3, both D65 (rows sum to 1: white stays white)
M_REC2020_TO_P3 = (np.linalg.inv(_rgb_to_xyz(_P3_XY, _D65))
                   @ _rgb_to_xyz(_REC2020_XY, _D65)).astype(np.float32)
P3_LUMA = (0.2289746, 0.6917385, 0.0792869)     # Y row of linear Display P3 -> XYZ
_LUMA_ROW = np.array([P3_LUMA], np.float32)

MID_GREY = 0.18
BASE_GAIN_RANGE = (0.25, 16.0)
_SAMPLE_PX = 1 << 20            # statistics (anchor, peak, gain map range) on <= ~1 MP
_ANCHOR_SAMPLE_PX = 1 << 18     # the target_mean_srgb bisection on <= ~0.26 MP

HDR_KNEE = 0.85     # HDR rendition is 1:1 up to HDR_KNEE * peak
SDR_KNEE = 0.5      # SDR rendition is 1:1 up to SDR_KNEE
GAIN_MAP_OFFSET = 1.0 / 64.0
_MIN_CAPACITY = 1e-3


def _luma(img: np.ndarray) -> np.ndarray:
    """HxW float32 Display P3 luminance of an HxWx3 float32 image."""
    return cv2.transform(np.ascontiguousarray(img, dtype=np.float32), _LUMA_ROW)


def _sample(img: np.ndarray, max_px: int = _SAMPLE_PX) -> np.ndarray:
    h, w = img.shape[:2]
    step = max(1, math.ceil(math.sqrt(h * w / max_px)))
    return img[::step, ::step]


def srgb_oetf(linear: np.ndarray) -> np.ndarray:
    """Linear 0..1 -> sRGB-encoded 0..1 (float); input is clipped to 0..1."""
    x = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92,
                    1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def srgb_eotf(encoded: np.ndarray) -> np.ndarray:
    """sRGB-encoded 0..1 -> linear 0..1 (float)."""
    v = np.clip(np.asarray(encoded, dtype=np.float32), 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92,
                    np.power((v + 0.055) / 1.055, 2.4)).astype(np.float32)


_OETF_LUT: list[np.ndarray] = []


def _srgb_u8(linear: np.ndarray) -> np.ndarray:
    """Linear 0..1 float -> sRGB uint8 through a 16-bit lookup table (exact to the 8-bit code,
    and a fraction of the cost of a float power on 42 MP)."""
    if not _OETF_LUT:
        codes = srgb_oetf(np.arange(65536, dtype=np.float32) / 65535.0)
        _OETF_LUT.append(np.round(codes * 255.0).astype(np.uint8))
    idx = np.clip(linear, 0.0, 1.0)
    idx *= 65535.0
    idx += 0.5
    return _OETF_LUT[0][idx.astype(np.uint16)]


def _check_linear(img: np.ndarray) -> None:
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 linear image, got {img.shape}")
    if img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError("empty image")


# ---------------------------------------------------------------------------
# recipe
# ---------------------------------------------------------------------------

RECIPE_RANGES: dict[str, tuple[float, float]] = {
    "exposure_ev": (-3.0, 3.0),
    "hdr_headroom_ev": (0.5, 4.0),
    "highlights": (-1.0, 1.0),
    "shadows": (-1.0, 1.0),
    "contrast": (-0.5, 0.5),
    "saturation": (-0.5, 0.5),
    "wb_temp": (-1.0, 1.0),
    "wb_tint": (-1.0, 1.0),
}


@dataclass(frozen=True, slots=True)
class HdrRecipe:
    """The non-destructive per-photo edit (docs/hdr-export-plan.md §2.2). Out-of-range values
    are clamped by clamped() and from_dict(), never rejected."""
    exposure_ev: float = 0.0
    hdr_headroom_ev: float = 2.0
    highlights: float = 0.0
    shadows: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    wb_temp: float = 0.0
    wb_tint: float = 0.0
    preset: str | None = None

    def clamped(self) -> HdrRecipe:
        """Every value inside RECIPE_RANGES; NaN / inf fall back to the default."""
        defaults = {f.name: f.default for f in fields(self)}
        vals = {}
        for name, (lo, hi) in RECIPE_RANGES.items():
            v = float(getattr(self, name))
            vals[name] = min(max(v, lo), hi) if math.isfinite(v) else defaults[name]
        return replace(self, **vals)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> HdrRecipe:
        """Recipe from stored / posted JSON: unknown keys and unparseable values are ignored,
        missing ones take the default, the rest is clamped."""
        if not data:
            return cls()
        kw: dict[str, Any] = {}
        for name in RECIPE_RANGES:
            value = data.get(name)
            if value is None or isinstance(value, bool):
                continue
            try:
                kw[name] = float(value)
            except (TypeError, ValueError):
                continue
        preset = data.get("preset")
        kw["preset"] = str(preset) if isinstance(preset, str) and preset else None
        return cls(**kw).clamped()


HDR_PRESETS: dict[str, HdrRecipe] = {
    "natural": HdrRecipe(exposure_ev=0.0, hdr_headroom_ev=1.6, highlights=-0.15, shadows=0.10,
                         contrast=0.05, saturation=0.05, preset="natural"),
    "vivid_daylight": HdrRecipe(exposure_ev=0.0, hdr_headroom_ev=2.4, highlights=-0.20,
                                shadows=0.20, contrast=0.10, saturation=0.12,
                                preset="vivid_daylight"),
    "night_neon": HdrRecipe(exposure_ev=0.0, hdr_headroom_ev=3.0, highlights=-0.10,
                            shadows=0.15, contrast=0.12, saturation=0.10, preset="night_neon"),
}


# ---------------------------------------------------------------------------
# linear decode
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class DecodedLinearRaw:
    linear_p3: np.ndarray   # HxWx3 float32 linear Display P3, upright, base_gain applied
    width: int
    height: int
    base_gain: float        # auto-exposure multiplier applied so 0 EV looks natural
    peak_linear: float      # 99.95th percentile luminance after base_gain: real headroom
    is_half: bool


@contextmanager
def _libraw_errors(name: str) -> Iterator[None]:
    """LibRaw exceptions -> the raw_decoder error classes (photos.raw_health)."""
    try:
        yield
    except (rawpy.LibRawFileUnsupportedError, rawpy.LibRawNotImplementedError) as e:
        raise RawUnsupportedError(f"{name}: {e}") from e
    except (OSError, rawpy.LibRawDataError, rawpy.LibRawIOError) as e:
        raise RawCorruptError(f"{name}: {e}") from e
    except rawpy.LibRawError as e:
        raise RawDecodeError(f"{name}: {e}") from e


def _rec2020_u16_to_p3(rgb16: np.ndarray) -> np.ndarray:
    """uint16 linear Rec.2020 -> float32 linear Display P3 in 0..1, in row bands so a 42 MP
    frame never holds a second full-size float temporary. Out-of-P3 excursions clip to 0."""
    h, w = rgb16.shape[:2]
    out = np.empty((h, w, 3), np.float32)
    m = (M_REC2020_TO_P3 / 65535.0).astype(np.float32)
    band = max(1, (1 << 22) // max(w, 1))
    for y in range(0, h, band):
        out[y:y + band] = cv2.transform(rgb16[y:y + band].astype(np.float32), m)
    np.maximum(out, 0.0, out=out)
    return out


def _anchor_gain(y: np.ndarray, target_mean_srgb: float | None) -> float:
    """Exposure multiplier for 0 EV. Default: the median of the lit pixels goes to 18 % grey.
    With target_mean_srgb (0..255, e.g. quality_metrics.mean_prev of the camera JPEG) the gain
    is bisected so the clipped sRGB-encoded mean matches it instead."""
    lo, hi = BASE_GAIN_RANGE
    lit = y[y > 1e-4]
    if lit.size == 0:
        return 1.0
    if target_mean_srgb is None or not math.isfinite(target_mean_srgb):
        gain = MID_GREY / float(np.median(lit))
    else:
        target = min(max(float(target_mean_srgb), 1.0), 254.0) / 255.0
        ys = _sample(y, _ANCHOR_SAMPLE_PX).ravel()
        a, b = math.log2(lo), math.log2(hi)

        def mean_at(log_gain: float) -> float:
            return float(srgb_oetf(ys * np.float32(2.0 ** log_gain)).mean())

        if mean_at(b) <= target:
            return hi
        if mean_at(a) >= target:
            return lo
        for _ in range(20):         # the encoded mean grows monotonically with the gain
            mid = 0.5 * (a + b)
            a, b = (mid, b) if mean_at(mid) < target else (a, mid)
        gain = 2.0 ** (0.5 * (a + b))
    return float(min(max(gain, lo), hi))


def decode_linear_raw(source: Path | bytes, *, half_size: bool = False,
                      max_long_side: int | None = None,
                      target_mean_srgb: float | None = None) -> DecodedLinearRaw:
    """16-bit linear LibRaw decode (camera WB, Rec.2020, highlight blend, no auto-bright) of a
    RAW file or its bytes, as upright linear Display P3 with the auto-exposure anchor applied.

    half_size halves Bayer files (LibRaw ignores it on linear DNGs; pass max_long_side to bound
    those). max_long_side resizes in linear light with INTER_AREA, never upscaling.
    Raises RawUnsupportedError / RawCorruptError / RawDecodeError like decode_raw_half."""
    in_memory = isinstance(source, bytes | bytearray | memoryview)
    name = "<bytes>" if in_memory else Path(source).name
    with _libraw_errors(name), \
            rawpy.imread(io.BytesIO(source) if in_memory else str(source)) as raw:
        rgb16 = raw.postprocess(half_size=half_size, use_camera_wb=True, no_auto_bright=True,
                                output_bps=16, gamma=(1, 1),
                                output_color=rawpy.ColorSpace.Rec2020,
                                highlight_mode=rawpy.HighlightMode.Blend)
    h, w = rgb16.shape[:2]
    if max_long_side and max(h, w) > max_long_side:
        s = max_long_side / max(h, w)
        rgb16 = cv2.resize(rgb16, (max(1, round(w * s)), max(1, round(h * s))),
                           interpolation=cv2.INTER_AREA)
    linear = _rec2020_u16_to_p3(rgb16)
    del rgb16
    y = _luma(_sample(linear))
    gain = _anchor_gain(y, target_mean_srgb)
    linear *= np.float32(gain)
    peak = float(np.percentile(y * np.float32(gain), 99.95)) if y.size else 0.0
    return DecodedLinearRaw(linear_p3=linear, width=linear.shape[1], height=linear.shape[0],
                            base_gain=gain, peak_linear=peak, is_half=half_size)


# ---------------------------------------------------------------------------
# scene adjustments and the two renditions
# ---------------------------------------------------------------------------

_SHADOW_SCALE = 0.12        # shadows act on exp(-Y / 0.12)
_HIGHLIGHT_HALF = 0.6       # highlights act on Y / (Y + 0.6)
_CONTRAST_SLOPE = 0.8
_HUGE = 1e6
_EPS = 1e-12

# The per-pixel work below goes through OpenCV where NumPy is slow on HxWx3 float32 (float
# powers, broadcast multiplies), so a 1600 px slider render stays in tens of ms.


def _sanitized_copy(img: np.ndarray) -> np.ndarray:
    """C-contiguous float32 copy, NaN -> 0, clipped to [0, _HUGE]."""
    out = np.array(img, dtype=np.float32, copy=True, order="C")
    if not np.isfinite(out).all():
        np.nan_to_num(out, copy=False, nan=0.0, posinf=_HUGE, neginf=0.0)
    np.clip(out, 0.0, _HUGE, out=out)
    return out


def _rgb3(plane: np.ndarray) -> np.ndarray:
    return cv2.merge((plane, plane, plane))


def _channel_max(img: np.ndarray) -> np.ndarray:
    return np.maximum(np.maximum(img[..., 0], img[..., 1]), img[..., 2])


def _channel_min(img: np.ndarray) -> np.ndarray:
    return np.minimum(np.minimum(img[..., 0], img[..., 1]), img[..., 2])


def apply_scene_adjustments(linear_p3: np.ndarray, recipe: HdrRecipe) -> np.ndarray:
    """The recipe's scene-referred edits on a copy of `linear_p3` (the input, e.g. a cached
    decode, is never modified): white balance nudge, exposure, then shadows / highlights /
    contrast as one luminance ratio (hue kept), then chroma.

    Every tone step is monotonic in luminance and keeps 0 at 0: shadows scale by
    2**(s * exp(-Y/0.12)), highlights by 2**(h * Y/(Y+0.6)), contrast is the power curve
    0.18 * (Y/0.18)**(1 + 0.8c). Saturation scales chroma around Y, capped per pixel so no
    channel goes negative."""
    _check_linear(linear_p3)
    r = recipe.clamped()
    out = _sanitized_copy(linear_p3)

    gains = np.array([2.0 ** (0.25 * r.wb_temp), 2.0 ** (-0.15 * r.wb_tint),
                      2.0 ** (-0.25 * r.wb_temp)])
    gains /= float(gains @ np.array(P3_LUMA))               # white keeps its luminance
    gains *= 2.0 ** r.exposure_ev
    if not np.allclose(gains, 1.0):
        cv2.multiply(out, (*gains.tolist(), 0.0), dst=out)
    if not (r.shadows or r.highlights or r.contrast or r.saturation):
        return out

    y = _luma(out)
    ratio = None
    if r.shadows or r.highlights or r.contrast:
        ev = np.zeros_like(y)
        if r.shadows:
            ev += np.float32(r.shadows) * cv2.exp(y * np.float32(-1.0 / _SHADOW_SCALE))
        if r.highlights:
            ev += np.float32(r.highlights) * (y / (y + np.float32(_HIGHLIGHT_HALF)))
        y_new = y * cv2.exp(ev * np.float32(math.log(2.0)))
        if r.contrast:
            k = 1.0 + _CONTRAST_SLOPE * r.contrast
            y_new = np.float32(MID_GREY) * cv2.pow(y_new * np.float32(1.0 / MID_GREY), k)
        ratio = y_new / np.maximum(y, np.float32(_EPS))

    if r.saturation:
        k = np.full_like(y, 1.0 + r.saturation)
        if r.saturation > 0:        # cap per pixel so no channel crosses 0: hue stays put
            spread = y - _channel_min(out)
            np.minimum(k, y / np.maximum(spread, np.float32(_EPS)), out=k)
        # tone ratio R and chroma k in one pass: R * (y + k (rgb - y)) = kR rgb + (1-k)R y;
        # the cap above does not depend on R, which scales rgb and y alike
        offset = (1.0 - k) * y
        if ratio is not None:
            k *= ratio
            offset *= ratio
        cv2.multiply(out, _rgb3(k), dst=out)
        cv2.add(out, _rgb3(offset), dst=out)
    else:
        cv2.multiply(out, _rgb3(ratio), dst=out)
    np.maximum(out, 0.0, out=out)          # float error of the chroma step
    return out


def _rolloff(y: np.ndarray, knee: float, top: float, reach: float = math.inf) -> np.ndarray:
    """Identity up to `knee`, then knee + e / (1 + b e) with e = y - knee: C1 at the knee,
    strictly increasing, and equal to `top` at y = `reach` (approached asymptotically when
    reach is infinite). Needs reach >= top > knee."""
    b = 1.0 / (top - knee) - (0.0 if math.isinf(reach) else 1.0 / (reach - knee))
    e = np.maximum(y - np.float32(knee), 0.0)
    out = np.minimum(y, np.float32(knee))
    out += e / (1.0 + np.float32(b) * e)
    return out


def _shoulder(rgb: np.ndarray, y: np.ndarray, knee: float, top: float, reach: float,
              desat_from: float, desat_amount: float) -> None:
    """In place: luminance y -> _rolloff(y) as a ratio (chromaticity kept), then each pixel's
    channels pulled toward its luminance (luminance and hue kept) so none exceeds `top`, with
    chroma faded by up to `desat_amount` as the new luminance climbs from desat_from * top to
    top: bright sources go white instead of clipping to magenta or yellow.

    Only pixels above the knee or with a channel over `top` can change (the ratio is 1 below
    the knee, and desat_from * top >= knee), so only those are touched: on a photo that is a
    small share of the frame."""
    sel = (y > np.float32(knee)) | (_channel_max(rgb) > np.float32(top))
    if not sel.any():
        return
    px, ys = rgb[sel], y[sel]
    ys_new = _rolloff(np.minimum(ys, np.float32(reach)), knee, top, reach)
    px *= (ys_new / np.maximum(ys, np.float32(_EPS)))[:, None]
    u = np.clip((ys_new * np.float32(1.0 / top) - np.float32(desat_from))
                * np.float32(1.0 / (1.0 - desat_from)), 0.0, 1.0)
    t = 1.0 - np.float32(desat_amount) * u * u
    # the largest t that keeps max(channel) <= top; >= 1 when nothing is over
    fit = (np.float32(top) - ys_new) / np.maximum(_channel_max(px) - ys_new, np.float32(_EPS))
    np.minimum(t, np.maximum(fit, 0.0), out=t)
    px -= ys_new[:, None]
    px *= t[:, None]
    px += ys_new[:, None]
    rgb[sel] = px


def tonemap_dual_renditions(scene_p3: np.ndarray,
                            hdr_headroom_ev: float) -> tuple[np.ndarray, np.ndarray]:
    """(hdr_linear_p3, sdr_linear_p3) from one scene-referred image; `scene_p3` is not modified.

    H: 1:1 up to 0.85 * peak (peak = 2**headroom), then a rational shoulder into [0, peak),
    applied as a luminance ratio, with chroma faded near peak.
    S: from H, 1:1 up to 0.5, then a shoulder taking (0.5, peak] onto (0.5, 1], with chroma
    faded near white. 0 <= S <= 1, 0 <= H <= peak, both monotonic in luminance, finite."""
    _check_linear(scene_p3)
    lo, hi = RECIPE_RANGES["hdr_headroom_ev"]
    headroom = min(max(float(hdr_headroom_ev), lo), hi) if math.isfinite(hdr_headroom_ev) else 2.0
    peak = float(2.0 ** headroom)

    hdr = _sanitized_copy(scene_p3)
    _shoulder(hdr, _luma(hdr), HDR_KNEE * peak, peak, math.inf,
              desat_from=HDR_KNEE, desat_amount=0.35)
    np.clip(hdr, 0.0, peak, out=hdr)

    sdr = hdr.copy()
    _shoulder(sdr, _luma(hdr), SDR_KNEE, 1.0, peak, desat_from=0.75, desat_amount=0.5)
    np.clip(sdr, 0.0, 1.0, out=sdr)
    return hdr, sdr


# ---------------------------------------------------------------------------
# gain map
# ---------------------------------------------------------------------------

_ISO_DEN = 1_000_000


def _q6(v: float) -> float:
    """v on the ISO 21496-1 1e-6 grid, so what is written is what parses back."""
    return round(float(v) * _ISO_DEN) / _ISO_DEN


@dataclass(frozen=True, slots=True)
class GainMapMetadata:
    gain_map_min: float         # log2
    gain_map_max: float         # log2
    gamma: float
    offset_sdr: float
    offset_hdr: float
    hdr_capacity_min: float     # log2 display headroom where the gain map starts to apply
    hdr_capacity_max: float     # log2 display headroom where it applies in full
    base_rendition_is_hdr: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_gain_map(sdr_linear_p3: np.ndarray, hdr_linear_p3: np.ndarray, *,
                     scale_divisor: int = 2) -> tuple[np.ndarray, GainMapMetadata]:
    """(gain_u8, metadata): the luminance gain log2((Y_H + 1/64) / (Y_S + 1/64)), area-averaged
    down by scale_divisor (1 for images under 128 px on the short side), quantised to uint8
    between its 0.05th and 99.95th percentiles (min <= 0)."""
    _check_linear(sdr_linear_p3)
    if sdr_linear_p3.shape != hdr_linear_p3.shape:
        raise ValueError(f"SDR {sdr_linear_p3.shape} and HDR {hdr_linear_p3.shape} differ")
    k = np.float32(GAIN_MAP_OFFSET)
    gain = np.log2((_luma(hdr_linear_p3) + k) / (_luma(sdr_linear_p3) + k))
    h, w = gain.shape
    d = max(1, int(scale_divisor)) if min(h, w) >= 128 else 1
    if d > 1:
        gain = cv2.resize(gain, (-(-w // d), -(-h // d)), interpolation=cv2.INTER_AREA)
    sample = _sample(gain)
    g_min = _q6(min(float(np.percentile(sample, 0.05)), 0.0))
    g_max = _q6(max(float(np.percentile(sample, 99.95)), g_min + 1e-3))
    q = np.clip((gain - np.float32(g_min)) / np.float32(g_max - g_min), 0.0, 1.0)
    gain_u8 = np.round(q * 255.0).astype(np.uint8)
    meta = GainMapMetadata(gain_map_min=g_min, gain_map_max=g_max, gamma=1.0,
                           offset_sdr=_q6(GAIN_MAP_OFFSET), offset_hdr=_q6(GAIN_MAP_OFFSET),
                           hdr_capacity_min=0.0,
                           hdr_capacity_max=_q6(max(_MIN_CAPACITY, g_max)),
                           base_rendition_is_hdr=False)
    return gain_u8, meta


# ---------------------------------------------------------------------------
# Ultra HDR JPEG container
# ---------------------------------------------------------------------------

_XMP_NS = b"http://ns.adobe.com/xap/1.0/\0"
_ISO_NS = b"urn:iso:std:iso:ts:21496:-1\0"
_EXIF_SIG = b"Exif\0\0"
_MPF_SIG = b"MPF\0"
_MPF_TIFF_LEN = 8 + 2 + 3 * 12 + 4 + 2 * 16     # header, IFD (3 tags), next-IFD, 2 MP entries
_MPF_SEGMENT_LEN = 4 + len(_MPF_SIG) + _MPF_TIFF_LEN
_MP_PRIMARY = 0x030000                          # baseline MP primary image, JPEG

_ISO_MULTI_CHANNEL = 0x80
_ISO_USE_BASE_COLOUR_SPACE = 0x40
_ISO_COMMON_DENOMINATOR = 0x08
_ISO_BACKWARD_DIRECTION = 0x04


def _segment(marker: int, body: bytes) -> bytes:
    if len(body) + 2 > 0xFFFF:
        raise ValueError(f"JPEG APP segment too large: {len(body)} bytes")
    return bytes([0xFF, marker]) + struct.pack(">H", len(body) + 2) + body


def _payload(seg: bytes) -> bytes:
    """A marker segment's body, after fill bytes, marker and length."""
    k = 0
    while k < len(seg) and seg[k] == 0xFF:
        k += 1
    return seg[k + 3:]


def _with_app_segments(jpeg: bytes, segments: list[bytes]) -> bytes:
    """`segments` right after SOI; every APP0-APP2 segment of `jpeg` (JFIF, EXIF, XMP, ICC,
    MPF, ISO) dropped so nothing is duplicated. Compressed data is copied verbatim."""
    segs, rest = _split_header(jpeg)
    kept = b"".join(s for m, s in segs if m not in (0xE0, 0xE1, 0xE2))
    return b"\xff\xd8" + b"".join(segments) + kept + rest


def _fmt(v: float) -> str:
    return f"{v:.6f}"


def _gainmap_xmp(meta: GainMapMetadata) -> bytes:
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="rawselect">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"'
        ' hdrgm:Version="1.0"'
        f' hdrgm:GainMapMin="{_fmt(meta.gain_map_min)}"'
        f' hdrgm:GainMapMax="{_fmt(meta.gain_map_max)}"'
        f' hdrgm:Gamma="{_fmt(meta.gamma)}"'
        f' hdrgm:OffsetSDR="{_fmt(meta.offset_sdr)}"'
        f' hdrgm:OffsetHDR="{_fmt(meta.offset_hdr)}"'
        f' hdrgm:HDRCapacityMin="{_fmt(meta.hdr_capacity_min)}"'
        f' hdrgm:HDRCapacityMax="{_fmt(meta.hdr_capacity_max)}"'
        f' hdrgm:BaseRenditionIsHDR="{"True" if meta.base_rendition_is_hdr else "False"}"/>'
        '</rdf:RDF></x:xmpmeta>').encode()


def _primary_xmp(gainmap_len: int) -> bytes:
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="rawselect">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about=""'
        ' xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"'
        ' xmlns:Container="http://ns.google.com/photos/1.0/container/"'
        ' xmlns:Item="http://ns.google.com/photos/1.0/container/item/"'
        ' hdrgm:Version="1.0">'
        '<Container:Directory><rdf:Seq>'
        '<rdf:li rdf:parseType="Resource">'
        '<Container:Item Item:Semantic="Primary" Item:Mime="image/jpeg"/></rdf:li>'
        '<rdf:li rdf:parseType="Resource">'
        f'<Container:Item Item:Semantic="GainMap" Item:Mime="image/jpeg"'
        f' Item:Length="{gainmap_len}"/></rdf:li>'
        '</rdf:Seq></Container:Directory>'
        '</rdf:Description></rdf:RDF></x:xmpmeta>').encode()


def _iso_num(v: float) -> int:
    return int(round(v * _ISO_DEN))


def _iso_gainmap_payload(meta: GainMapMetadata) -> bytes:
    """ISO 21496-1 version 0 metadata: one channel in the base colour space, every value as
    its own numerator/denominator pair (denominator 1e6)."""
    if meta.base_rendition_is_hdr:
        raise ValueError("only an SDR base rendition is written")
    d = _ISO_DEN
    return (struct.pack(">HHB", 0, 0, _ISO_USE_BASE_COLOUR_SPACE)
            + struct.pack(">II", _iso_num(meta.hdr_capacity_min), d)
            + struct.pack(">II", _iso_num(meta.hdr_capacity_max), d)
            + struct.pack(">iI", _iso_num(meta.gain_map_min), d)
            + struct.pack(">iI", _iso_num(meta.gain_map_max), d)
            + struct.pack(">II", _iso_num(meta.gamma), d)
            + struct.pack(">iI", _iso_num(meta.offset_sdr), d)
            + struct.pack(">iI", _iso_num(meta.offset_hdr), d))


def _parse_iso_payload(p: bytes) -> GainMapMetadata:
    pos = 0

    def take(fmt: str) -> tuple:
        nonlocal pos
        n = struct.calcsize(fmt)
        if pos + n > len(p):
            raise ValueError("truncated ISO 21496-1 metadata")
        out = struct.unpack_from(fmt, p, pos)
        pos += n
        return out

    def frac(num: int, den: int) -> float:
        if den == 0:
            raise ValueError("zero denominator in ISO 21496-1 metadata")
        return num / den

    min_version, _writer = take(">HH")
    if min_version != 0:
        raise ValueError(f"unsupported ISO 21496-1 minimum version {min_version}")
    (flags,) = take(">B")
    channels = 3 if flags & _ISO_MULTI_CHANNEL else 1
    per_channel = []
    if flags & _ISO_COMMON_DENOMINATOR:
        den, base_n, alt_n = take(">III")
        base, alt = frac(base_n, den), frac(alt_n, den)
        for _ in range(channels):
            mn, mx, ga, bo, ao = take(">iiIii")
            per_channel.append(tuple(frac(v, den) for v in (mn, mx, ga, bo, ao)))
    else:
        base, alt = frac(*take(">II")), frac(*take(">II"))
        for _ in range(channels):
            per_channel.append((frac(*take(">iI")), frac(*take(">iI")), frac(*take(">II")),
                                frac(*take(">iI")), frac(*take(">iI"))))
    mn, mx, ga, base_off, alt_off = per_channel[0]
    if flags & _ISO_BACKWARD_DIRECTION:         # HDR base: offsets and headrooms swap roles
        return GainMapMetadata(mn, mx, ga, offset_sdr=alt_off, offset_hdr=base_off,
                               hdr_capacity_min=alt, hdr_capacity_max=base,
                               base_rendition_is_hdr=True)
    return GainMapMetadata(mn, mx, ga, offset_sdr=base_off, offset_hdr=alt_off,
                           hdr_capacity_min=base, hdr_capacity_max=alt,
                           base_rendition_is_hdr=False)


def _parse_xmp_meta(xmp: bytes) -> GainMapMetadata | None:
    attrs = dict(re.findall(r'hdrgm:(\w+)="([^"]*)"', xmp.decode("utf-8", "replace")))
    if "GainMapMax" not in attrs:
        return None

    def num(key: str, default: float) -> float:
        try:
            return float(attrs.get(key, default))
        except ValueError:
            return default

    return GainMapMetadata(
        gain_map_min=num("GainMapMin", 0.0), gain_map_max=num("GainMapMax", 0.0),
        gamma=num("Gamma", 1.0), offset_sdr=num("OffsetSDR", GAIN_MAP_OFFSET),
        offset_hdr=num("OffsetHDR", GAIN_MAP_OFFSET),
        hdr_capacity_min=num("HDRCapacityMin", 0.0),
        hdr_capacity_max=num("HDRCapacityMax", num("GainMapMax", 0.0)),
        base_rendition_is_hdr=attrs.get("BaseRenditionIsHDR", "False").lower() == "true")


def _mpf_segment(primary_len: int, gainmap_len: int, tiff_offset: int) -> bytes:
    """CIPA DC-007 APP2: big-endian TIFF with MPFVersion, NumberOfImages = 2 and two MP
    entries. Offsets count from the TIFF header (tiff_offset bytes into the primary)."""
    entries_at = 8 + 2 + 3 * 12 + 4
    tiff = (b"MM\x00\x2a" + struct.pack(">I", 8)
            + struct.pack(">H", 3)
            + struct.pack(">HHI4s", 0xB000, 7, 4, b"0100")
            + struct.pack(">HHII", 0xB001, 4, 1, 2)
            + struct.pack(">HHII", 0xB002, 7, 32, entries_at)
            + struct.pack(">I", 0)
            + struct.pack(">IIIHH", _MP_PRIMARY, primary_len, 0, 0, 0)
            + struct.pack(">IIIHH", 0, gainmap_len, primary_len - tiff_offset, 0, 0))
    assert len(tiff) == _MPF_TIFF_LEN, len(tiff)
    return _segment(0xE2, _MPF_SIG + tiff)


def _imencode(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def encode_ultrahdr_jpeg(sdr_linear_p3: np.ndarray, hdr_linear_p3: np.ndarray, *,
                         quality: int = 92, gainmap_quality: int = 85,
                         gainmap_scale_divisor: int = 2,
                         exif: bytes | None = None) -> tuple[bytes, GainMapMetadata]:
    """(jpeg_bytes, metadata): SDR primary + gain map JPEG, readable as Ultra HDR v1 (XMP +
    MPF) and as ISO 21496-1.

    Primary: [EXIF], Display P3 ICC, ISO 21496-1 version marker, XMP with the
    Container:Directory, MPF. Gain map: hdrgm XMP, ISO 21496-1 metadata. `exif` is a TIFF
    EXIF block (with or without the b"Exif\\0\\0" prefix), placed before the MPF offsets are
    computed, so nothing has to rewrite the file afterwards."""
    gain_u8, meta = compute_gain_map(sdr_linear_p3, hdr_linear_p3,
                                     scale_divisor=gainmap_scale_divisor)
    gainmap = _with_app_segments(_imencode(gain_u8, gainmap_quality), [
        _segment(0xE1, _XMP_NS + _gainmap_xmp(meta)),
        _segment(0xE2, _ISO_NS + _iso_gainmap_payload(meta)),
    ])
    base = _imencode(cv2.cvtColor(_srgb_u8(sdr_linear_p3), cv2.COLOR_RGB2BGR), quality)

    head = []
    if exif:
        head.append(_segment(0xE1, exif if exif.startswith(_EXIF_SIG) else _EXIF_SIG + exif))
    head += [_app2_icc_segments(display_p3_icc()),
             _segment(0xE2, _ISO_NS + struct.pack(">HH", 0, 0)),
             _segment(0xE1, _XMP_NS + _primary_xmp(len(gainmap)))]
    head_bytes = b"".join(head)
    stripped = _with_app_segments(base, [])
    # MPF follows the other new segments; its TIFF header sits after marker, length, "MPF\0"
    tiff_offset = 2 + len(head_bytes) + 4 + len(_MPF_SIG)
    primary_len = len(stripped) + len(head_bytes) + _MPF_SEGMENT_LEN
    mpf = _mpf_segment(primary_len, len(gainmap), tiff_offset)
    primary = stripped[:2] + head_bytes + mpf + stripped[2:]
    if len(primary) != primary_len:     # the MPF entry would point into the wrong bytes
        raise AssertionError(f"primary length {len(primary)} != {primary_len}")
    return primary + gainmap, meta


def _read_mpf(primary_head: bytes) -> tuple[int, list[tuple[int, int, int]]]:
    """(tiff_offset, [(attribute, size, offset), ...]) from the first JPEG's MPF APP2."""
    segs, _ = _split_header(primary_head)
    pos = 2
    for m, s in segs:
        body = _payload(s)
        if m == 0xE2 and body.startswith(_MPF_SIG):
            tiff = body[len(_MPF_SIG):]
            tiff_offset = pos + (len(s) - len(body)) + len(_MPF_SIG)
            break
        pos += len(s)
    else:
        raise ValueError("no MPF APP2 segment: not an Ultra HDR / MPO JPEG")
    if tiff[:4] == b"MM\x00\x2a":
        e = ">"
    elif tiff[:4] == b"II\x2a\x00":
        e = "<"
    else:
        raise ValueError("MPF segment has no TIFF header")
    try:
        ifd = struct.unpack_from(e + "I", tiff, 4)[0]
        count = struct.unpack_from(e + "H", tiff, ifd)[0]
        tags = {}
        for i in range(count):
            tag, _typ, n, value = struct.unpack_from(e + "HHII", tiff, ifd + 2 + 12 * i)
            tags[tag] = (n, value)
        n_images = tags[0xB001][1]
        n_bytes, at = tags[0xB002]
        if n_images < 2 or n_bytes < 16 * n_images:
            raise ValueError(f"MPF declares {n_images} image(s)")
        entries = [struct.unpack_from(e + "III", tiff, at + 16 * i) for i in range(n_images)]
    except (struct.error, KeyError) as exc:
        raise ValueError(f"malformed MPF segment: {exc}") from exc
    return tiff_offset, entries


def parse_ultrahdr_jpeg(data: bytes) -> tuple[bytes, bytes, GainMapMetadata]:
    """(primary_jpeg, gainmap_jpeg, metadata) of an Ultra HDR JPEG, split at the MPF offsets.
    Metadata comes from the gain map's ISO 21496-1 block, or its hdrgm XMP when absent.
    Raises ValueError for anything that is not a well-formed two-image gain-map JPEG."""
    tiff_offset, entries = _read_mpf(data)
    _attr, size, offset = entries[1]
    start = tiff_offset + offset
    primary, gainmap = data[:start], data[start:start + size]
    for name, part in (("primary", primary), ("gain map", gainmap)):
        if len(part) < 4 or part[:2] != b"\xff\xd8" or part[-2:] != b"\xff\xd9":
            raise ValueError(f"MPF offsets do not frame the {name} JPEG")
    if len(gainmap) != size:
        raise ValueError("gain map JPEG is truncated")
    meta: GainMapMetadata | None = None
    xmp_meta: GainMapMetadata | None = None
    for m, s in _split_header(gainmap)[0]:
        body = _payload(s)
        if m == 0xE2 and body.startswith(_ISO_NS) and len(body) > len(_ISO_NS) + 4:
            meta = _parse_iso_payload(body[len(_ISO_NS):])
        elif m == 0xE1 and body.startswith(_XMP_NS):
            xmp_meta = _parse_xmp_meta(body[len(_XMP_NS):])
    meta = meta or xmp_meta
    if meta is None:
        raise ValueError("gain map JPEG carries no ISO 21496-1 or hdrgm metadata")
    return primary, gainmap, meta


# ---------------------------------------------------------------------------
# capture EXIF and the one-call renders
# ---------------------------------------------------------------------------

_EXIF_IFD0_TAGS = (0x010F, 0x0110, 0x0132, 0x013B, 0x8298)   # make, model, date, artist, (c)
_EXIF_SUB_TAGS = (
    0x829A, 0x829D, 0x8822, 0x8827, 0x8830, 0x8832, 0x9000,     # exposure, f, program, ISO
    0x9003, 0x9004, 0x9010, 0x9011, 0x9012, 0x9290, 0x9291, 0x9292,     # dates, offsets
    0x9204, 0x9207, 0x9208, 0x9209, 0x920A, 0xA402, 0xA403, 0xA405, 0xA406,
    0xA432, 0xA433, 0xA434,                                    # lens spec, make, model
)


_ISO_CAPTURE_RE = re.compile(
    r"^\s*(\d{4})[-:](\d{2})[-:](\d{2})[T ](\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d+))?"
    r"(?:([Zz])|([+-])(\d{2}):?(\d{2}))?\s*$"
)


def _clean_str(value: Any) -> str | None:
    if isinstance(value, str):
        s = value.strip()
        return s or None
    return None


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _parse_iso_capture_time(value: Any) -> tuple[str, str | None, str | None] | None:
    """ISO 8601 capture timestamp -> (EXIF 'YYYY:MM:DD HH:MM:SS', subsec, offset)."""
    if isinstance(value, datetime):
        text = value.isoformat()
    elif isinstance(value, str):
        text = value
    else:
        return None
    m = _ISO_CAPTURE_RE.match(text)
    if not m:
        return None
    yr, mo, dy, hr, mi, sc, frac, z, sign, oh, om = m.groups()
    exif_dt = f"{yr}:{mo}:{dy} {hr}:{mi}:{sc}"
    subsec = frac.rstrip("0") if frac else None
    if subsec == "":
        subsec = None
    if z:
        offset = "+00:00"
    elif sign:
        offset = f"{sign}{oh}:{om}"
    else:
        offset = None
    return exif_dt, subsec, offset


def synthesize_capture_exif(meta: Mapping[str, Any] | None, width: int,
                            height: int) -> bytes | None:
    """b"Exif\\0\\0" + TIFF synthesized from an EXIF metadata mapping (store's EXIF_COLUMNS +
    capture_time, or an ExtractedExif-like dict) for non-TIFF RAW formats such as .CR3/.RAF.
    Returns None when no camera/capture/GPS tags are present or on serialization failure."""
    if not meta:
        return None
    from PIL import Image, TiffImagePlugin

    ifd_rational = TiffImagePlugin.IFDRational

    def to_rational(v: float, max_denom: int = 1_000_000) -> Any | None:
        frac = Fraction(v).limit_denominator(max_denom)
        if abs(frac.numerator) > 0x7FFFFFFF or not (1 <= frac.denominator <= 0x7FFFFFFF):
            return None
        return ifd_rational(frac.numerator, frac.denominator)

    def to_dms(deg_abs: float) -> tuple[Any, Any, Any]:
        total_sec = round(abs(deg_abs) * 3600.0, 4)
        d = int(total_sec // 3600)
        rem = total_sec - d * 3600
        m = int(rem // 60)
        s = round(rem - m * 60, 4)
        if s >= 60.0:
            s = 0.0
            m += 1
            if m >= 60:
                m = 0
                d += 1
        return (ifd_rational(d, 1), ifd_rational(m, 1), to_rational(s, 10_000))

    try:
        top: dict[int, Any] = {}
        capture: dict[int, Any] = {}
        gps: dict[int, Any] = {}

        if (make := _clean_str(meta.get("camera_make"))) is not None:
            top[0x010F] = make
        if (model := _clean_str(meta.get("camera_model"))) is not None:
            top[0x0110] = model

        if (lens := _clean_str(meta.get("lens_model"))) is not None:
            capture[0xA434] = lens
        if (shutter := _finite_float(meta.get("shutter_s"))) is not None and shutter > 0:
            if (r := to_rational(shutter, 1_000_000)) is not None:
                capture[0x829A] = r
        if (fnum := _finite_float(meta.get("f_number"))) is not None and fnum > 0:
            if (r := to_rational(fnum, 10_000)) is not None:
                capture[0x829D] = r
        if (iso_f := _finite_float(meta.get("iso"))) is not None and iso_f > 0:
            if (iso_i := int(round(iso_f))) > 0:
                capture[0x8827] = min(iso_i, 65535)
        if (bias := _finite_float(meta.get("exposure_bias"))) is not None:
            if (r := to_rational(bias, 1_000)) is not None:
                capture[0x9204] = r
        if (focal := _finite_float(meta.get("focal_length_mm"))) is not None and focal > 0:
            if (r := to_rational(focal, 10_000)) is not None:
                capture[0x920A] = r
        if (fl35_f := _finite_float(meta.get("focal_35mm"))) is not None and fl35_f > 0:
            if (fl35_i := int(round(fl35_f))) > 0:
                capture[0xA405] = min(fl35_i, 65535)

        raw_ct = meta.get("capture_time") or meta.get("capture_time_iso")
        if (parsed_ct := _parse_iso_capture_time(raw_ct)) is not None:
            exif_dt, subsec, offset = parsed_ct
            top[0x0132] = exif_dt
            capture[0x9003] = exif_dt
            capture[0x9004] = exif_dt
            if subsec:
                capture[0x9291] = subsec
                capture[0x9292] = subsec
            if offset:
                capture[0x9011] = offset
                capture[0x9012] = offset

        lat = _finite_float(meta.get("gps_lat"))
        lon = _finite_float(meta.get("gps_lon"))
        if (lat is not None and lon is not None
                and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0
                and not (lat == 0.0 and lon == 0.0)):
            gps[0x0001] = "N" if lat >= 0 else "S"
            gps[0x0002] = to_dms(lat)
            gps[0x0003] = "E" if lon >= 0 else "W"
            gps[0x0004] = to_dms(lon)
            if (alt := _finite_float(meta.get("gps_alt"))) is not None:
                if (alt_r := to_rational(abs(alt), 1_000)) is not None:
                    gps[0x0005] = b"\x01" if alt < 0 else b"\x00"
                    gps[0x0006] = alt_r

        if not (top or capture or gps):
            return None

        out = Image.Exif()
        out.update(top)
        out[0x0112] = 1
        out[0x0131] = "rawselect"
        exif_ifd = out.get_ifd(0x8769)
        exif_ifd.update(capture)
        exif_ifd.update({0xA001: 0xFFFF, 0xA002: int(width), 0xA003: int(height)})
        if gps:
            out.get_ifd(0x8825).update(gps)
        data = out.tobytes()
    except Exception as e:
        log.debug("capture EXIF synthesis failed: %s", e)
        return None
    if len(data) + 2 > 0xFFFF:
        log.debug("synthesized capture EXIF too large for one APP1 segment")
        return None
    return data


def read_capture_exif(raw_path: Path, width: int, height: int, *,
                      fallback_meta: Mapping[str, Any] | None = None) -> bytes | None:
    """b"Exif\\0\\0" + TIFF with the capture tags of `raw_path` (camera, lens, exposure,
    dates, GPS) for the exported JPEG: Orientation 1 (the pixels are upright), ColorSpace
    'uncalibrated' (the ICC profile says Display P3), the output's pixel size. No maker notes,
    no serial numbers. Falls back to `synthesize_capture_exif(fallback_meta, width, height)`
    when the RAW has no readable TIFF header (e.g. .CR3/.RAF/.RW2/.ORF): EXIF is best effort
    and never fails an export."""
    from PIL import Image

    data: bytes | None = None
    try:
        src = Image.Exif()
        with open(raw_path, "rb") as fp, warnings.catch_warnings():
            warnings.simplefilter("ignore")         # "Corrupt EXIF data" on odd headers
            src.load_from_fp(fp)
            ifd0, sub, gps = dict(src), dict(src.get_ifd(0x8769)), dict(src.get_ifd(0x8825))
        top = {t: ifd0[t] for t in _EXIF_IFD0_TAGS if ifd0.get(t) is not None}
        capture = {t: sub[t] for t in _EXIF_SUB_TAGS if sub.get(t) is not None}
        if top or capture or gps:
            out = Image.Exif()
            out.update(top)
            out[0x0112] = 1
            out[0x0131] = "rawselect"
            exif_ifd = out.get_ifd(0x8769)
            exif_ifd.update(capture)
            exif_ifd.update({0xA001: 0xFFFF, 0xA002: int(width), 0xA003: int(height)})
            if gps:
                out.get_ifd(0x8825).update(gps)
            candidate = out.tobytes()
            if len(candidate) + 2 > 0xFFFF:
                log.debug("capture EXIF of %s too large for one APP1 segment", raw_path)
            else:
                data = candidate
    except Exception as e:                  # Pillow raises a zoo of types on odd headers
        log.debug("capture EXIF not copied from %s: %s", raw_path, e)
    if data is not None:
        return data
    if fallback_meta is not None:
        return synthesize_capture_exif(fallback_meta, width, height)
    return None


def render_hdr_jpeg(linear_raw: DecodedLinearRaw, recipe: HdrRecipe | None = None, *,
                    quality: int = 92, gainmap_quality: int = 85,
                    exif: bytes | None = None) -> tuple[bytes, GainMapMetadata]:
    """Ultra HDR JPEG of a decoded RAW under `recipe` (default HdrRecipe()). The decode is not
    modified, so it can be cached and re-rendered per slider move."""
    recipe = (recipe or HdrRecipe()).clamped()
    scene = apply_scene_adjustments(linear_raw.linear_p3, recipe)
    hdr, sdr = tonemap_dual_renditions(scene, recipe.hdr_headroom_ev)
    del scene
    return encode_ultrahdr_jpeg(sdr, hdr, quality=quality, gainmap_quality=gainmap_quality,
                                exif=exif)


def render_hdr_from_path(raw_path: Path, recipe: HdrRecipe | None = None, *,
                         half_size: bool = False, max_long_side: int | None = None,
                         target_mean_srgb: float | None = None, quality: int = 92,
                         copy_exif: bool = True,
                         fallback_exif: Mapping[str, Any] | None = None
                         ) -> tuple[bytes, GainMapMetadata]:
    """decode_linear_raw + render_hdr_jpeg. With copy_exif the capture EXIF/GPS of the RAW
    goes into the primary before the MPF offsets are fixed (read_capture_exif): no exiftool
    pass runs on the finished file, so the gain map can never be stripped from it."""
    decoded = decode_linear_raw(raw_path, half_size=half_size, max_long_side=max_long_side,
                                target_mean_srgb=target_mean_srgb)
    exif = (read_capture_exif(raw_path, decoded.width, decoded.height,
                              fallback_meta=fallback_exif)
            if copy_exif else None)
    return render_hdr_jpeg(decoded, recipe, quality=quality, exif=exif)


__all__ = [
    "BASE_GAIN_RANGE",
    "GAIN_MAP_OFFSET",
    "HDR_KNEE",
    "HDR_PRESETS",
    "MID_GREY",
    "M_REC2020_TO_P3",
    "P3_LUMA",
    "RECIPE_RANGES",
    "SDR_KNEE",
    "DecodedLinearRaw",
    "GainMapMetadata",
    "HdrRecipe",
    "apply_scene_adjustments",
    "compute_gain_map",
    "decode_linear_raw",
    "encode_ultrahdr_jpeg",
    "parse_ultrahdr_jpeg",
    "read_capture_exif",
    "render_hdr_from_path",
    "render_hdr_jpeg",
    "srgb_eotf",
    "srgb_oetf",
    "synthesize_capture_exif",
    "tonemap_dual_renditions",
]
