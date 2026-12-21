"""Phase M4-A: Display P3 ICC, HDR recipe, dual-rendition tone mapping, the Ultra HDR gain-map
JPEG container (ISO 21496-1 + hdrgm XMP + MPF), the linear decode and `rawselect hdr-render`."""
from __future__ import annotations

import io
import math
import re
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import rawpy
from PIL import Image, ImageCms

from rawselect import cli
from rawselect.common import display_p3_icc, inject_jpeg_icc_bytes
from rawselect.imaging import hdr
from rawselect.imaging.raw_decoder import RawCorruptError, RawUnsupportedError

A7R3_ARW = Path(r"D:\Pictures\DSLRs\2025\2025-05-01\_NJS0436.ARW")
LR_DNG = Path(r"D:\Pictures\DSLRs\2025\2025-05-09\_NJS1944.dng")

_XMP_NS = b"http://ns.adobe.com/xap/1.0/\0"
_ISO_NS = b"urn:iso:std:iso:ts:21496:-1\0"


def _need(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"{path} is not reachable")
    return path


def _luma(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float64) @ np.array(hdr.P3_LUMA)


def _app_segments(jpeg: bytes) -> list[tuple[int, bytes]]:
    """[(marker, payload)] of the header segments, parsed independently of the engine."""
    assert jpeg[:2] == b"\xff\xd8"
    out, i = [], 2
    while jpeg[i] == 0xFF and jpeg[i + 1] not in (0xDA, 0xD9):
        marker = jpeg[i + 1]
        ln = struct.unpack(">H", jpeg[i + 2:i + 4])[0]
        out.append((marker, jpeg[i + 4:i + 2 + ln]))
        i += 2 + ln
    return out


def _payloads(jpeg: bytes, marker: int, prefix: bytes) -> list[bytes]:
    return [p for m, p in _app_segments(jpeg) if m == marker and p.startswith(prefix)]


# ---------------------------------------------------------------------------
# Display P3 ICC
# ---------------------------------------------------------------------------

def test_display_p3_icc_is_a_valid_v2_profile():
    icc = display_p3_icc()
    assert display_p3_icc() is icc                                  # cached
    assert struct.unpack(">I", icc[:4])[0] == len(icc)
    assert icc[8:10] == bytes([2, 0x10]) and icc[36:40] == b"acsp"   # ICC v2.1
    assert icc[12:20] == b"mntrRGB "
    profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    assert "Display P3" in ImageCms.getProfileDescription(profile)
    assert icc.count(b"curv") == 1                                  # one shared 1024-entry TRC
    at = icc.index(b"curv")
    assert struct.unpack(">I", icc[at + 8:at + 12])[0] == 1024


def test_display_p3_icc_converts_like_the_published_primaries():
    """sRGB -> Display P3 through LittleCMS with our profile matches the matrix maths."""
    srgb_xy = ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060))
    m = (np.linalg.inv(hdr._rgb_to_xyz(hdr._P3_XY, hdr._D65))
         @ hdr._rgb_to_xyz(srgb_xy, hdr._D65))
    colours = np.array([[200, 100, 50], [30, 160, 90], [128, 128, 128], [255, 255, 255],
                        [20, 40, 220]], np.uint8)
    lin = hdr.srgb_eotf(colours / 255.0) @ m.T
    want = np.round(hdr.srgb_oetf(lin) * 255.0)

    p3 = ImageCms.ImageCmsProfile(io.BytesIO(display_p3_icc()))
    srgb = ImageCms.createProfile("sRGB")
    xform = ImageCms.buildTransform(srgb, p3, "RGB", "RGB",
                                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
    got = np.asarray(ImageCms.applyTransform(Image.fromarray(colours[None]), xform))[0]
    assert np.abs(got.astype(int) - want).max() <= 2, (got, want)


def test_inject_jpeg_icc_bytes_keeps_pixels_and_is_idempotent():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, (48, 64, 3), np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    plain = buf.tobytes()
    tagged = inject_jpeg_icc_bytes(plain, display_p3_icc())
    twice = inject_jpeg_icc_bytes(tagged, display_p3_icc())
    assert twice == tagged
    a = cv2.imdecode(np.frombuffer(plain, np.uint8), cv2.IMREAD_COLOR)
    b = cv2.imdecode(np.frombuffer(tagged, np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(a, b)
    with Image.open(io.BytesIO(tagged)) as im:
        assert im.info["icc_profile"] == display_p3_icc()
    assert tagged.endswith(plain[plain.index(b"\xff\xdb"):])         # compressed data verbatim


# ---------------------------------------------------------------------------
# recipe
# ---------------------------------------------------------------------------

def test_recipe_clamps_and_round_trips():
    wild = hdr.HdrRecipe(exposure_ev=9, hdr_headroom_ev=0.1, highlights=-7, shadows=3,
                         contrast=2, saturation=-2, wb_temp=5, wb_tint=-5, preset="x")
    c = wild.clamped()
    assert (c.exposure_ev, c.hdr_headroom_ev, c.highlights, c.shadows) == (3.0, 0.5, -1.0, 1.0)
    assert (c.contrast, c.saturation, c.wb_temp, c.wb_tint) == (0.5, -0.5, 1.0, -1.0)
    assert c.preset == "x"
    assert hdr.HdrRecipe(exposure_ev=float("nan")).clamped().exposure_ev == 0.0
    r = hdr.HdrRecipe(exposure_ev=0.7, hdr_headroom_ev=2.5, shadows=-0.2, preset="natural")
    assert hdr.HdrRecipe.from_dict(r.to_dict()) == r
    assert hdr.HdrRecipe.from_dict(None) == hdr.HdrRecipe() == hdr.HdrRecipe.from_dict({})


def test_recipe_from_dict_ignores_junk_and_clamps():
    r = hdr.HdrRecipe.from_dict({"exposure_ev": "1.5", "contrast": 9, "shadows": "lots",
                                 "highlights": None, "saturation": True, "bogus": 1,
                                 "preset": 42})
    assert r == hdr.HdrRecipe(exposure_ev=1.5, contrast=0.5)


@pytest.mark.parametrize("name", sorted(hdr.HDR_PRESETS))
def test_presets_are_in_range_and_named(name):
    p = hdr.HDR_PRESETS[name]
    assert p.preset == name and p.clamped() == p
    assert p.hdr_headroom_ev == {"natural": 1.6, "vivid_daylight": 2.4, "night_neon": 3.0}[name]


# ---------------------------------------------------------------------------
# scene adjustments
# ---------------------------------------------------------------------------

def _grey_ramp(top: float = 8.0, n: int = 2048) -> np.ndarray:
    v = np.linspace(0.0, top, n, dtype=np.float32)
    return np.repeat(v[None, :, None], 3, axis=2)


def test_scene_adjustments_do_not_touch_the_input_and_default_is_identity():
    img = _grey_ramp() * np.array([1.0, 0.8, 0.6], np.float32)
    before = img.copy()
    out = hdr.apply_scene_adjustments(img, hdr.HdrRecipe())
    assert np.array_equal(img, before) and out is not img
    np.testing.assert_allclose(out, img, rtol=1e-6)
    for preset in hdr.HDR_PRESETS.values():
        hdr.apply_scene_adjustments(img, preset)
        assert np.array_equal(img, before)


def test_scene_adjustment_tone_steps():
    ramp = _grey_ramp()
    y0 = _luma(ramp)[0]
    up = _luma(hdr.apply_scene_adjustments(ramp, hdr.HdrRecipe(exposure_ev=1.0)))[0]
    np.testing.assert_allclose(up, 2 * y0, rtol=1e-5, atol=1e-7)

    lift = _luma(hdr.apply_scene_adjustments(ramp, hdr.HdrRecipe(shadows=1.0)))[0]
    assert lift[0] == 0.0                                   # black stays black
    dark = (y0 > 0.005) & (y0 < 0.05)
    assert np.all(lift[dark] > 1.5 * y0[dark])
    assert np.allclose(lift[y0 > 2], y0[y0 > 2], rtol=1e-6)

    rec = _luma(hdr.apply_scene_adjustments(ramp, hdr.HdrRecipe(highlights=-1.0)))[0]
    assert np.all(rec[y0 > 4] < 0.6 * y0[y0 > 4])

    i = int(np.argmin(abs(y0 - 0.18)))
    for c in (-0.5, 0.5):
        con = _luma(hdr.apply_scene_adjustments(ramp, hdr.HdrRecipe(contrast=c)))[0]
        assert con[i] == pytest.approx(y0[i], rel=1e-2)    # pivot at middle grey
        assert (con[-1] > y0[-1]) == (c > 0)

    for preset in (*hdr.HDR_PRESETS.values(), hdr.HdrRecipe(shadows=-1, highlights=1,
                                                             contrast=-0.5)):
        y = _luma(hdr.apply_scene_adjustments(ramp, preset))[0]
        assert y[0] == 0.0 and np.all(np.diff(y) > 0), preset


def test_scene_adjustment_colour_steps():
    rng = np.random.default_rng(5)
    img = rng.random((32, 32, 3)).astype(np.float32)
    y = _luma(img)
    for s in (-0.5, 0.5):
        out = hdr.apply_scene_adjustments(img, hdr.HdrRecipe(saturation=s))
        assert out.min() >= 0.0
        np.testing.assert_allclose(_luma(out), y, rtol=1e-4, atol=1e-6)
        spread_in = img.max(axis=2) - img.min(axis=2)
        spread_out = out.max(axis=2) - out.min(axis=2)
        assert (spread_out.mean() > spread_in.mean()) == (s > 0)
    grey = np.full((4, 4, 3), 0.3, np.float32)
    np.testing.assert_allclose(hdr.apply_scene_adjustments(grey, hdr.HdrRecipe(saturation=0.5)),
                               grey, rtol=1e-6)
    warm = hdr.apply_scene_adjustments(grey, hdr.HdrRecipe(wb_temp=1.0, wb_tint=0.5))
    assert warm[0, 0, 0] > warm[0, 0, 2]
    assert _luma(warm)[0, 0] == pytest.approx(0.3, rel=1e-5)  # white keeps its luminance


# ---------------------------------------------------------------------------
# tone mapping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("headroom", [0.5, 1.6, 2.0, 3.0, 4.0])
def test_tonemap_grey_ramp_bounds_and_monotonicity(headroom):
    peak = 2.0 ** headroom
    ramp = _grey_ramp(8.0, 4096)
    h, s = hdr.tonemap_dual_renditions(ramp, headroom)
    assert np.isfinite(h).all() and np.isfinite(s).all()
    assert 0.0 <= s.min() and s.max() <= 1.0
    assert 0.0 <= h.min() and h.max() <= peak
    ys, yh, y0 = _luma(s)[0], _luma(h)[0], _luma(ramp)[0]
    assert np.all(np.diff(ys) > 0) and np.all(np.diff(yh) > 0)
    mid = y0 <= 0.5
    np.testing.assert_allclose(ys[mid], y0[mid], rtol=1e-5, atol=1e-7)   # SDR 1:1 to 0.5
    np.testing.assert_allclose(yh[mid], y0[mid], rtol=1e-5, atol=1e-7)
    bright = y0 >= 1.2 * peak
    assert np.all(yh[bright] > 1.0) and np.all(yh[bright] > 0.9 * peak)
    assert ys[-1] > 0.95


def test_tonemap_keeps_hdr_values_above_sdr_white():
    h, s = hdr.tonemap_dual_renditions(np.full((2, 2, 3), 2.0, np.float32), 2.0)
    np.testing.assert_allclose(h, 2.0, rtol=1e-6)           # below the 0.85 * 4 knee: 1:1
    assert np.all(s < 1.0) and np.all(s > 0.5)


def test_tonemap_never_emits_nan_or_inf_and_contains_saturated_colours():
    img = np.zeros((3, 4, 3), np.float32)
    img[0, 0] = 0.0
    img[0, 1] = 100.0
    img[0, 2] = (np.inf, 1.0, np.nan)
    img[0, 3] = (-5.0, 2.0, 1e30)
    img[1] = [(50.0, 0, 0), (0, 50.0, 0), (0, 0, 50.0), (40.0, 30.0, 0)]
    img[2] = [(0, 0, 3.0), (0.9, 0, 0.9), (1e-9, 0, 0), (0.2, 0.18, 0.15)]
    before = img.copy()
    for headroom in (0.5, 2.0, 4.0, float("nan")):
        h, s = hdr.tonemap_dual_renditions(img, headroom)
        peak = 2.0 ** (2.0 if math.isnan(headroom) else headroom)
        assert np.isfinite(h).all() and np.isfinite(s).all()
        assert h.min() >= 0.0 and h.max() <= peak + 1e-5
        assert s.min() >= 0.0 and s.max() <= 1.0
        assert np.array_equal(img, before, equal_nan=True)
    h, s = hdr.tonemap_dual_renditions(img, 2.0)
    assert h[1, 0, 0] > h[1, 0, 1] and s[1, 0, 0] > s[1, 0, 1]   # bright red stays reddish


# ---------------------------------------------------------------------------
# gain map and container
# ---------------------------------------------------------------------------

def _scene(h: int = 256, w: int = 384) -> np.ndarray:
    """Mid grey, a sunlit white patch at 8x SDR white, a gradient and a coloured patch."""
    img = np.full((256, 384, 3), 0.18, np.float32)
    img[32:96, 32:128] = 8.0
    img[160:224, 32:352] = np.linspace(0.0, 6.0, 320, dtype=np.float32)[None, :, None]
    img[32:96, 224:320] = (0.6, 0.25, 0.1)
    if (h, w) != img.shape[:2]:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    return img


def test_compute_gain_map_shapes_and_range():
    h, s = hdr.tonemap_dual_renditions(_scene(), 2.0)
    gain, meta = hdr.compute_gain_map(s, h)
    assert gain.dtype == np.uint8 and gain.shape == (128, 192)
    assert meta.gain_map_min <= 0.0 < meta.gain_map_max <= 2.0 + 1e-3
    assert meta.hdr_capacity_min == 0.0 and meta.hdr_capacity_max == meta.gain_map_max
    assert (meta.gamma, meta.offset_sdr, meta.offset_hdr) == (1.0, 1 / 64, 1 / 64)
    assert meta.base_rendition_is_hdr is False
    assert gain.max() == 255 and gain[20:44, 20:60].min() >= 250     # the 8x patch, halved

    odd, _ = hdr.compute_gain_map(np.zeros((129, 131, 3), np.float32),
                                  np.zeros((129, 131, 3), np.float32), scale_divisor=2)
    assert odd.shape == (65, 66)                                # ceil division
    small, flat = hdr.compute_gain_map(np.full((40, 50, 3), 0.3, np.float32),
                                       np.full((40, 50, 3), 0.3, np.float32))
    assert small.shape == (40, 50)                              # < 128 px: full resolution
    assert flat.gain_map_min == 0.0 and flat.gain_map_max == pytest.approx(1e-3)
    assert flat.hdr_capacity_max > flat.hdr_capacity_min
    with pytest.raises(ValueError):
        hdr.compute_gain_map(np.zeros((8, 8, 3), np.float32), np.zeros((8, 9, 3), np.float32))


@pytest.fixture(scope="module")
def ultrahdr() -> dict:
    scene = _scene()
    h, s = hdr.tonemap_dual_renditions(scene, 2.0)
    data, meta = hdr.encode_ultrahdr_jpeg(s, h)
    primary, gainmap, parsed = hdr.parse_ultrahdr_jpeg(data)
    return dict(scene=scene, hdr=h, sdr=s, data=data, meta=meta, primary=primary,
                gainmap=gainmap, parsed=parsed)


def test_round_trip_splits_exactly_and_metadata_survives(ultrahdr):
    assert ultrahdr["primary"] + ultrahdr["gainmap"] == ultrahdr["data"]
    assert ultrahdr["parsed"] == ultrahdr["meta"]
    for part in (ultrahdr["primary"], ultrahdr["gainmap"]):
        assert part[:2] == b"\xff\xd8" and part[-2:] == b"\xff\xd9"


def test_primary_jpeg_carries_p3_icc_xmp_iso_and_mpf(ultrahdr):
    primary, gainmap = ultrahdr["primary"], ultrahdr["gainmap"]
    bgr = cv2.imdecode(np.frombuffer(primary, np.uint8), cv2.IMREAD_COLOR)
    assert bgr.shape == (256, 384, 3)
    with Image.open(io.BytesIO(primary)) as im:
        im.load()
        assert im.size == (384, 256) and im.mode == "RGB"
        assert im.info["icc_profile"] == display_p3_icc()
    assert not _payloads(primary, 0xE0, b"JFIF")              # cv2's JFIF stripped
    assert _payloads(primary, 0xE2, _ISO_NS) == [_ISO_NS + b"\0\0\0\0"]

    (xmp,) = _payloads(primary, 0xE1, _XMP_NS)
    text = xmp.decode("utf-8")
    assert 'hdrgm:Version="1.0"' in text and "Container:Directory" in text
    assert 'Item:Semantic="Primary"' in text and 'Item:Semantic="GainMap"' in text
    assert re.search(r'Item:Length="(\d+)"', text).group(1) == str(len(gainmap))

    (mpf,) = _payloads(primary, 0xE2, b"MPF\0")
    tiff_offset = primary.index(b"MPF\0") + 4
    assert primary[tiff_offset:tiff_offset + 4] == b"MM\x00\x2a"
    tiff = mpf[4:]
    ifd = struct.unpack(">I", tiff[4:8])[0]
    tags = {}
    for i in range(struct.unpack(">H", tiff[ifd:ifd + 2])[0]):
        tag, typ, n, val = struct.unpack(">HHII", tiff[ifd + 2 + 12 * i:ifd + 14 + 12 * i])
        tags[tag] = (typ, n, val, tiff[ifd + 10 + 12 * i:ifd + 14 + 12 * i])
    assert tags[0xB000][3] == b"0100" and tags[0xB001][2] == 2
    typ, n, at, _ = tags[0xB002]
    assert (typ, n) == (7, 32)
    e0 = struct.unpack(">IIIHH", tiff[at:at + 16])
    e1 = struct.unpack(">IIIHH", tiff[at + 16:at + 32])
    assert e0 == (0x030000, len(primary), 0, 0, 0)
    assert e1[:3] == (0, len(gainmap), len(primary) - tiff_offset)
    assert tiff_offset + e1[2] == len(primary)


def test_gainmap_jpeg_carries_iso_and_matching_xmp(ultrahdr):
    gainmap, meta = ultrahdr["gainmap"], ultrahdr["meta"]
    gm = cv2.imdecode(np.frombuffer(gainmap, np.uint8), cv2.IMREAD_UNCHANGED)
    assert gm.ndim == 2 and gm.shape == (128, 192)
    with Image.open(io.BytesIO(gainmap)) as im:
        assert im.mode == "L"

    (iso,) = _payloads(gainmap, 0xE2, _ISO_NS)
    body = iso[len(_ISO_NS):]
    assert struct.unpack(">HHB", body[:5]) == (0, 0, 0x40)
    vals = struct.unpack(">IIII" + "iIiIIIiIiI", body[5:])
    fr = [vals[i] / vals[i + 1] for i in range(0, len(vals), 2)]
    assert all(vals[i] == 1_000_000 for i in range(1, len(vals), 2))
    assert fr == pytest.approx([meta.hdr_capacity_min, meta.hdr_capacity_max, meta.gain_map_min,
                                meta.gain_map_max, 1.0, 1 / 64, 1 / 64], abs=1e-6)

    (xmp,) = _payloads(gainmap, 0xE1, _XMP_NS)
    attrs = dict(re.findall(r'hdrgm:(\w+)="([^"]*)"', xmp.decode("utf-8")))
    assert attrs["Version"] == "1.0" and attrs["BaseRenditionIsHDR"] == "False"
    for key, want in (("GainMapMin", meta.gain_map_min), ("GainMapMax", meta.gain_map_max),
                      ("HDRCapacityMax", meta.hdr_capacity_max), ("Gamma", 1.0),
                      ("OffsetSDR", 1 / 64), ("OffsetHDR", 1 / 64)):
        assert float(attrs[key]) == pytest.approx(want, abs=1e-6), key


def test_gain_map_reconstructs_the_hdr_rendition(ultrahdr):
    """Decode as an HDR viewer would at full headroom: SDR base -> linear, times the gain."""
    meta = ultrahdr["parsed"]
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(ultrahdr["primary"], np.uint8),
                                    cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    sdr = hdr.srgb_eotf(rgb / 255.0)
    q = cv2.imdecode(np.frombuffer(ultrahdr["gainmap"], np.uint8), cv2.IMREAD_UNCHANGED)
    q = cv2.resize(q.astype(np.float32) / 255.0, (sdr.shape[1], sdr.shape[0]),
                   interpolation=cv2.INTER_LINEAR)
    log_gain = meta.gain_map_min + q ** (1 / meta.gamma) * (meta.gain_map_max
                                                            - meta.gain_map_min)
    rec = (sdr + meta.offset_sdr) * np.exp2(log_gain)[..., None] - meta.offset_hdr

    bright = (slice(40, 88), slice(40, 120))
    grey = (slice(110, 150), slice(150, 200))
    assert _luma(sdr[bright]).mean() <= 1.0
    assert _luma(rec[bright]).mean() > 2.5                   # real headroom above SDR white
    assert _luma(rec[bright]).mean() == pytest.approx(_luma(ultrahdr["hdr"][bright]).mean(),
                                                      rel=0.08)
    ratio = _luma(rec[grey]).mean() / _luma(sdr[grey]).mean()
    assert ratio == pytest.approx(1.0, abs=0.05)              # midtones untouched


def test_exif_goes_in_before_the_mpf_offsets():
    ex = Image.Exif()
    ex[0x010F] = "SONY"
    ex[0x0112] = 1
    h, s = hdr.tonemap_dual_renditions(_scene(64, 96), 2.0)
    data, meta = hdr.encode_ultrahdr_jpeg(s, h, exif=ex.tobytes())
    primary, gainmap, parsed = hdr.parse_ultrahdr_jpeg(data)
    assert parsed == meta and primary + gainmap == data
    assert _app_segments(primary)[0][1].startswith(b"Exif\0\0")   # EXIF first after SOI
    with Image.open(io.BytesIO(primary)) as im:
        assert im.getexif()[0x010F] == "SONY" and im.getexif()[0x0112] == 1
    bare, _ = hdr.encode_ultrahdr_jpeg(s, h, exif=ex.tobytes()[6:])   # no "Exif\0\0" prefix
    assert hdr.parse_ultrahdr_jpeg(bare)[0] == primary


def test_non_tiff_raw_synthesizes_capture_exif_and_preserves_ultrahdr(tmp_path: Path):
    cr3 = tmp_path / "IMG_0001.CR3"
    cr3.write_bytes(b"\x00\x00\x00\x18ftypcrx " + b"\x00" * 32)
    fallback_meta = {
        "camera_make": "Canon",
        "camera_model": "Canon EOS R5",
        "lens_model": "RF50mm F1.2 L USM",
        "shutter_s": 1.0 / 250.0,
        "f_number": 1.4,
        "iso": 800,
        "exposure_bias": -0.7,
        "focal_length_mm": 50.0,
        "focal_35mm": 50.0,
        "capture_time": "2025-05-17T14:03:22.450000+08:00",
        "gps_lat": -33.8687,
        "gps_lon": -70.6693,
        "gps_alt": -12.5,
    }
    exif_bytes = hdr.read_capture_exif(cr3, 1600, 1067, fallback_meta=fallback_meta)
    assert exif_bytes is not None and exif_bytes.startswith(b"Exif\x00\x00")

    h, s = hdr.tonemap_dual_renditions(_scene(64, 96), 2.0)
    jpeg, meta = hdr.encode_ultrahdr_jpeg(s, h, exif=exif_bytes)
    primary, gainmap, parsed = hdr.parse_ultrahdr_jpeg(jpeg)
    assert parsed == meta and primary + gainmap == jpeg

    with Image.open(io.BytesIO(jpeg)) as im:
        ex = im.getexif()
        assert ex[0x010F] == "Canon"
        assert ex[0x0110] == "Canon EOS R5"
        assert ex[0x0112] == 1
        assert ex[0x0131] == "rawselect"
        assert ex[0x0132] == "2025:05:17 14:03:22"

        sub = ex.get_ifd(0x8769)
        assert sub[0x9003] == "2025:05:17 14:03:22"
        assert sub[0x9004] == "2025:05:17 14:03:22"
        assert sub[0x9011] == "+08:00"
        assert sub[0x9012] == "+08:00"
        assert sub[0x9291] == "45"
        assert sub[0x9292] == "45"
        assert sub[0xA434] == "RF50mm F1.2 L USM"
        assert float(sub[0x829A]) == pytest.approx(1.0 / 250.0, rel=1e-5)
        assert float(sub[0x829D]) == pytest.approx(1.4, rel=1e-4)
        assert sub[0x8827] == 800
        assert float(sub[0x9204]) == pytest.approx(-0.7, abs=1e-3)
        assert float(sub[0x920A]) == pytest.approx(50.0, rel=1e-4)
        assert sub[0xA405] == 50
        assert sub[0xA001] == 0xFFFF
        assert sub[0xA002] == 1600
        assert sub[0xA003] == 1067

        gps = ex.get_ifd(0x8825)
        assert gps[0x0001] == "S"
        lat_dms = tuple(float(v) for v in gps[0x0002])
        assert lat_dms[0] == 33.0 and lat_dms[1] == 52.0
        assert lat_dms[2] == pytest.approx(7.32, abs=1e-3)
        assert gps[0x0003] == "W"
        lon_dms = tuple(float(v) for v in gps[0x0004])
        assert lon_dms[0] == 70.0 and lon_dms[1] == 40.0
        assert lon_dms[2] == pytest.approx(9.48, abs=1e-3)
        assert gps[0x0005] == b"\x01"
        assert float(gps[0x0006]) == pytest.approx(12.5, abs=1e-3)


def test_synthesize_capture_exif_edge_cases_and_tiff_precedence(tmp_path: Path, monkeypatch):
    cr3 = tmp_path / "EMPTY.CR3"
    cr3.write_bytes(b"\x00\x00\x00\x18ftypcrx ")
    assert hdr.read_capture_exif(cr3, 1600, 1067) is None
    assert hdr.read_capture_exif(cr3, 1600, 1067, fallback_meta=None) is None
    assert hdr.read_capture_exif(cr3, 1600, 1067, fallback_meta={}) is None
    assert hdr.synthesize_capture_exif(
        {"raw_width": 6000, "raw_height": 4000, "gps_lat": 0.0, "gps_lon": 0.0},
        1600, 1067,
    ) is None

    # UTC "Z" offset, positive NE GPS + positive altitude, high ISO clamped to EXIF SHORT
    ex_bytes = hdr.synthesize_capture_exif({
        "camera_make": "FUJIFILM",
        "iso": 102400,
        "capture_time_iso": "2025-06-01T09:15:00.000Z",
        "gps_lat": 35.6762,
        "gps_lon": 139.6503,
        "gps_alt": 42.25,
    }, 800, 600)
    assert ex_bytes is not None
    parsed = Image.Exif()
    parsed.load(ex_bytes)
    assert parsed[0x010F] == "FUJIFILM"
    sub = parsed.get_ifd(0x8769)
    assert sub[0x8827] == 65535
    assert sub[0x9003] == "2025:06:01 09:15:00"
    assert sub[0x9011] == "+00:00"
    assert 0x9291 not in sub
    gps = parsed.get_ifd(0x8825)
    assert gps[0x0001] == "N" and gps[0x0003] == "E"
    assert gps[0x0005] == b"\x00" and float(gps[0x0006]) == pytest.approx(42.25, abs=1e-3)

    # Direct TIFF header takes precedence over fallback_meta
    tiff_raw = tmp_path / "REAL_TIFF.ARW"
    src_ex = Image.Exif()
    src_ex[0x010F] = "SONY"
    tiff_raw.write_bytes(src_ex.tobytes()[6:])   # bare TIFF header (no Exif\0\0)
    direct = hdr.read_capture_exif(tiff_raw, 1200, 800, fallback_meta={"camera_make": "Canon"})
    assert direct is not None
    got = Image.Exif()
    got.load(direct)
    assert got[0x010F] == "SONY"

    # render_hdr_from_path threads fallback_exif when copy_exif=True and skips when False
    monkeypatch.setattr(
        hdr, "decode_linear_raw",
        lambda *_a, **_kw: hdr.DecodedLinearRaw(
            linear_p3=_scene(64, 96), width=96, height=64,
            base_gain=1.0, peak_linear=8.0, is_half=True,
        ),
    )
    out_with, _ = hdr.render_hdr_from_path(
        cr3, fallback_exif={"camera_make": "Canon", "camera_model": "EOS R6"},
    )
    with Image.open(io.BytesIO(out_with)) as im:
        assert im.getexif()[0x010F] == "Canon"
        assert im.getexif()[0x0110] == "EOS R6"
    out_without, _ = hdr.render_hdr_from_path(
        cr3, copy_exif=False, fallback_exif={"camera_make": "Canon"},
    )
    assert not _payloads(hdr.parse_ultrahdr_jpeg(out_without)[0], 0xE1, b"Exif\0\0")


def test_parse_rejects_plain_and_damaged_jpegs(ultrahdr):
    ok, plain = cv2.imencode(".jpg", np.zeros((16, 16, 3), np.uint8))
    with pytest.raises(ValueError, match="MPF"):
        hdr.parse_ultrahdr_jpeg(plain.tobytes())
    with pytest.raises(ValueError):
        hdr.parse_ultrahdr_jpeg(ultrahdr["data"][:-100])
    with pytest.raises(ValueError):
        hdr.parse_ultrahdr_jpeg(b"not a jpeg")


def test_iso_parser_reads_common_denominator_and_backward_variants():
    d = 1000
    payload = (struct.pack(">HHB", 0, 7, 0x40 | 0x08 | 0x04) + struct.pack(">III", d, 2500, 0)
               + struct.pack(">iiIii", -500, 2500, 1000, 15, 16))
    meta = hdr._parse_iso_payload(payload)
    assert meta == hdr.GainMapMetadata(-0.5, 2.5, 1.0, offset_sdr=0.016, offset_hdr=0.015,
                                       hdr_capacity_min=0.0, hdr_capacity_max=2.5,
                                       base_rendition_is_hdr=True)
    with pytest.raises(ValueError, match="version"):
        hdr._parse_iso_payload(struct.pack(">HHB", 1, 0, 0))
    with pytest.raises(ValueError, match="truncated"):
        hdr._parse_iso_payload(payload[:-3])


# ---------------------------------------------------------------------------
# linear decode (fake LibRaw)
# ---------------------------------------------------------------------------

class _FakeRaw:
    def __init__(self, rgb16: np.ndarray, calls: list):
        self._rgb16, self._calls = rgb16, calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def postprocess(self, **kw):
        self._calls.append(kw)
        return self._rgb16.copy()


def _fake_imread(monkeypatch, rgb16=None, error=None) -> list:
    calls: list = []

    def imread(src):
        if error is not None:
            raise error
        return _FakeRaw(rgb16, calls)

    monkeypatch.setattr(rawpy, "imread", imread)
    return calls


def test_decode_linear_raw_anchors_mid_grey_and_resizes(monkeypatch):
    rgb16 = np.full((300, 400, 3), 2000, np.uint16)               # grey, linear 0.0305
    rgb16[:30, :40] = 60000
    calls = _fake_imread(monkeypatch, rgb16)
    d = hdr.decode_linear_raw(b"raw-bytes", half_size=True, max_long_side=200)
    kw = calls[0]
    assert kw["half_size"] is True and kw["no_auto_bright"] is True
    assert kw["gamma"] == (1, 1) and kw["output_bps"] == 16
    assert kw["output_color"] == rawpy.ColorSpace.Rec2020
    assert kw["highlight_mode"] == rawpy.HighlightMode.Blend
    assert (d.width, d.height, d.is_half) == (200, 150, True)
    assert d.linear_p3.dtype == np.float32 and d.linear_p3.shape == (150, 200, 3)
    assert d.base_gain == pytest.approx(0.18 / (2000 / 65535), rel=1e-3)
    assert float(np.median(_luma(d.linear_p3))) == pytest.approx(0.18, rel=1e-3)
    assert d.peak_linear == pytest.approx(60000 / 65535 * d.base_gain, rel=1e-2)


def test_decode_linear_raw_target_mean_and_gain_clamp(monkeypatch):
    rgb16 = np.tile(np.linspace(0, 30000, 256, dtype=np.uint16)[None, :, None], (64, 1, 3))
    _fake_imread(monkeypatch, rgb16)
    d = hdr.decode_linear_raw(b"x", target_mean_srgb=118.0)
    mean = float(hdr.srgb_oetf(_luma(d.linear_p3).astype(np.float32)).mean()) * 255
    assert mean == pytest.approx(118.0, abs=1.0)
    _fake_imread(monkeypatch, np.full((8, 8, 3), 30, np.uint16))  # nearly black: capped
    assert hdr.decode_linear_raw(b"x").base_gain == 16.0
    _fake_imread(monkeypatch, np.zeros((8, 8, 3), np.uint16))     # black: no anchor
    assert hdr.decode_linear_raw(b"x").base_gain == 1.0


def test_rec2020_to_p3_matrix_keeps_white_and_maps_primaries():
    m = hdr.M_REC2020_TO_P3
    np.testing.assert_allclose(m.sum(axis=1), 1.0, atol=1e-6)
    assert m[0, 0] > 1.0 and m[0, 1] < 0.0        # Rec.2020 red lies outside P3
    p3 = hdr._rec2020_u16_to_p3(np.array([[[65535, 0, 0], [65535, 65535, 65535]]], np.uint16))
    assert p3.min() >= 0.0
    np.testing.assert_allclose(p3[0, 1], 1.0, atol=1e-5)


@pytest.mark.parametrize(("error", "cls"), [
    (rawpy.LibRawFileUnsupportedError("nope"), RawUnsupportedError),
    (rawpy.LibRawIOError("io"), RawCorruptError),
])
def test_decode_linear_raw_maps_libraw_errors(monkeypatch, error, cls):
    _fake_imread(monkeypatch, error=error)
    with pytest.raises(cls):
        hdr.decode_linear_raw(Path("x.ARW"))


def test_render_hdr_jpeg_leaves_the_decode_alone():
    lin = _scene(96, 128)
    d = hdr.DecodedLinearRaw(linear_p3=lin.copy(), width=128, height=96, base_gain=1.0,
                             peak_linear=8.0, is_half=True)
    data, meta = hdr.render_hdr_jpeg(d, hdr.HDR_PRESETS["night_neon"])
    assert np.array_equal(d.linear_p3, lin)
    assert hdr.parse_ultrahdr_jpeg(data)[2] == meta
    assert meta.gain_map_max > 1.0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_hdr_render(tmp_path: Path, monkeypatch, capsys):
    src = tmp_path / "_NJS0001.ARW"
    src.write_bytes(b"II*\0not really a raw")
    seen: dict = {}

    def fake_decode(path, *, half_size=False, max_long_side=None, target_mean_srgb=None):
        seen.update(path=path, half_size=half_size, max_long_side=max_long_side)
        return hdr.DecodedLinearRaw(linear_p3=_scene(96, 128), width=128, height=96,
                                    base_gain=2.5, peak_linear=8.0, is_half=half_size)

    real_render = hdr.render_hdr_jpeg

    def spy_render(decoded, recipe=None, **kw):
        seen["recipe"] = recipe
        return real_render(decoded, recipe, **kw)

    monkeypatch.setattr(hdr, "decode_linear_raw", fake_decode)
    monkeypatch.setattr(hdr, "render_hdr_jpeg", spy_render)
    out = tmp_path / "out" / "x.jpg"
    rc = cli.main(["hdr-render", str(src), "-o", str(out), "--preset", "vivid_daylight",
                   "--headroom", "9", "--exposure", "0.5", "--half", "--max-long-side", "1600",
                   "--quality", "90"])
    assert rc == 0
    assert seen["half_size"] is True and seen["max_long_side"] == 1600
    r = seen["recipe"]
    assert (r.preset, r.hdr_headroom_ev, r.exposure_ev, r.shadows) == (
        "vivid_daylight", 4.0, 0.5, 0.20)
    primary, _, meta = hdr.parse_ultrahdr_jpeg(out.read_bytes())
    text = capsys.readouterr().out
    assert "128x96" in text and "base_gain 2.500" in text and "peak_linear 8.000" in text
    assert f"gain_map_max {meta.gain_map_max:+.2f} EV" in text and " KB " in text
    assert "exif        none" in text


def test_cli_hdr_render_refuses_bad_input(tmp_path: Path, capsys):
    missing = tmp_path / "nope.ARW"
    assert cli.main(["hdr-render", str(missing), "-o", str(tmp_path / "a.jpg")]) == 1
    src = tmp_path / "a.ARW"
    src.write_bytes(b"x")
    assert cli.main(["hdr-render", str(src), "-o", str(src)]) == 1
    assert src.read_bytes() == b"x"
    assert cli.main(["hdr-render", str(src), "-o", str(tmp_path / "b.jpg"),
                     "--quality", "0"]) == 1
    assert cli.main(["hdr-render", str(src), "-o", str(tmp_path / "b.jpg")]) == 1   # not a RAW
    assert "decode failed" in capsys.readouterr().err
    assert not (tmp_path / "b.jpg").exists()


def test_hdr_import_does_not_load_torch():
    code = ("import sys, rawselect.imaging.hdr, rawselect.cli; "
            "sys.exit(1 if 'torch' in sys.modules else 0)")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         encoding="utf-8", timeout=120)
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# real RAW files (skipped where the library is not mounted)
# ---------------------------------------------------------------------------

def test_real_a7r3_arw_renders_ultrahdr():
    path = _need(A7R3_ARW)
    data, meta = hdr.render_hdr_from_path(path, half_size=True, max_long_side=1024)
    primary, gainmap, parsed = hdr.parse_ultrahdr_jpeg(data)
    assert parsed == meta and meta.gain_map_max > 0.5
    with Image.open(io.BytesIO(primary)) as im:
        assert max(im.size) == 1024
        assert im.info["icc_profile"] == display_p3_icc()
        exif = im.getexif()
        assert exif[0x010F] == "SONY" and exif[0x0112] == 1
        assert exif.get_ifd(0x8769)[0xA001] == 0xFFFF
    data_no_exif, _ = hdr.render_hdr_from_path(path, half_size=True, max_long_side=1024,
                                               copy_exif=False)
    assert not _payloads(hdr.parse_ultrahdr_jpeg(data_no_exif)[0], 0xE1, b"Exif\0\0")
    with pytest.raises(RawCorruptError):
        hdr.decode_linear_raw(path.read_bytes()[:1 << 20])


def test_real_lightroom_dng_decodes_linear():
    path = _need(LR_DNG)
    d = hdr.decode_linear_raw(path, half_size=True, max_long_side=800)
    assert max(d.width, d.height) == 800 and d.linear_p3.min() >= 0.0
    assert 0.25 <= d.base_gain <= 16.0 and d.peak_linear > 0.18
    data, meta = hdr.render_hdr_jpeg(d)
    assert hdr.parse_ultrahdr_jpeg(data)[2] == meta
