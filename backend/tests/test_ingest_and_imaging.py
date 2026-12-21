"""Unit tests for rawselect.ingest and rawselect.imaging. Everything is synthetic: no RAW file,
no ExifTool install and no NAS path is needed."""
from __future__ import annotations

import io
import json
import logging
import os
import re
import struct
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from rawselect.common import (
    FileKind,
    PreviewColorSpace,
    PreviewSourceKind,
    adobe_rgb_icc,
    adobergb_to_srgb_bgr,
    inject_jpeg_icc,
    srgb_icc,
)
from rawselect.imaging import (
    build_three_tier_previews,
    crop_focus_patch_1to1,
    decode_raw_half,
    render_preview_from_half,
    store_focus_crop,
)
from rawselect.imaging import raw_decoder as raw_decoder_mod
from rawselect.ingest import (
    ExifToolError,
    ExifToolNotFound,
    ExifToolPool,
    ExifToolProcess,
    capture_time_from_raw_tags,
    extract_embedded_preview,
    extract_exif_fallback,
    parse_exif_datetime,
    parse_exiftool_json,
    scan_directory,
)
from rawselect.ingest import exiftool as exiftool_mod

KEY_RE = r"^[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{64}%s$"


def _touch(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _picture(w: int, h: int, seed: int = 0) -> np.ndarray:
    """Smooth colourful BGR test image with a little texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / w * 255, yy / h * 255, (xx + yy) / (w + h) * 255], axis=-1)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _jpeg(w: int, h: int, seed: int = 0, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", _picture(w, h, seed), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def _decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    assert img is not None
    return img


# ---------------------------------------------------------------------------
# scanner
# ---------------------------------------------------------------------------

@pytest.fixture
def library(tmp_path: Path) -> Path:
    root = tmp_path / "dslr"
    day = root / "2025" / "2025-05-17"
    _touch(day / "_NJS0001.ARW", b"a" * 10)
    _touch(day / "_NJS0001.dng", b"d" * 20)
    _touch(day / "_NJS0001.JPG", b"j" * 30)
    _touch(day / "_NJS0001.xmp")
    _touch(day / "_NJS0002.ARW")
    _touch(day / "_NJS0003.JPG")                 # standalone: nobody's companion
    _touch(day / "_NJS0004.dng")
    _touch(day / "_NJS0004.HIF")
    _touch(day / "C0001.MP4")
    _touch(day / "clip.mov")
    _touch(day / "._NJS0002.ARW")                # macOS resource fork
    _touch(day / "notes.txt")
    _touch(day / "_trash" / "_NJS0010.ARW")      # nested trash
    _touch(root / "2025" / "2025-05-18" / "_NJS0001.ARW")
    _touch(root / "_trash" / "2025" / "2025-05-17" / "_NJS0009.ARW")
    _touch(root / ".hidden" / "_NJS0011.ARW")
    return root


def test_scan_groups_arw_dng_jpg_into_one_logical_photo(library: Path):
    groups = scan_directory(library)
    assert [(g.rel_dir, g.stem) for g in groups] == [
        ("2025/2025-05-17", "_NJS0001"),
        ("2025/2025-05-17", "_NJS0002"),
        ("2025/2025-05-17", "_NJS0004"),
        ("2025/2025-05-18", "_NJS0001"),
    ]
    g = groups[0]
    assert g.shoot == "2025-05-17"
    assert [f.ext for f in g.raw_files] == ["arw"]
    assert [f.ext for f in g.dng_files] == ["dng"]
    assert [f.ext for f in g.companion_files] == ["jpg"]
    arw = g.raw_files[0]
    assert arw.rel_path == "2025/2025-05-17/_NJS0001.ARW"
    assert arw.abs_path == library / "2025" / "2025-05-17" / "_NJS0001.ARW"
    assert (arw.rel_dir, arw.stem, arw.file_kind) == ("2025/2025-05-17", "_NJS0001",
                                                      FileKind.RAW_NATIVE)
    assert (arw.size_bytes, g.dng_files[0].size_bytes, g.companion_files[0].size_bytes) \
        == (10, 20, 30)
    assert arw.mtime_epoch == pytest.approx(arw.abs_path.stat().st_mtime)
    assert g.dng_files[0].file_kind is FileKind.DNG
    assert g.companion_files[0].file_kind is FileKind.COMPANION_NON_RAW

    dng_hif = groups[2]
    assert not dng_hif.raw_files and [f.ext for f in dng_hif.companion_files] == ["hif"]


def test_scan_ignores_trash_hidden_videos_sidecars_and_standalone_jpg(library: Path):
    files = [f for g in scan_directory(library)
             for f in (*g.raw_files, *g.dng_files, *g.companion_files)]
    names = {f.abs_path.name for f in files}
    assert names == {"_NJS0001.ARW", "_NJS0001.dng", "_NJS0001.JPG", "_NJS0002.ARW",
                     "_NJS0004.dng", "_NJS0004.HIF"}
    assert not any("_trash" in f.rel_path or ".hidden" in f.rel_path for f in files)
    assert "_NJS0003" not in {g.stem for g in scan_directory(library)}


def test_scan_target_rel_dir_keeps_paths_relative_to_media_root(library: Path):
    groups = scan_directory(library, "2025\\2025-05-18\\")
    assert [(g.shoot, g.rel_dir, g.stem) for g in groups] \
        == [("2025-05-18", "2025/2025-05-18", "_NJS0001")]
    assert groups[0].raw_files[0].rel_path == "2025/2025-05-18/_NJS0001.ARW"
    assert len(scan_directory(library, "2025")) == 4


def test_scan_refuses_trash_missing_and_traversal_targets(library: Path):
    assert scan_directory(library, "_trash/2025/2025-05-17") == []
    assert scan_directory(library, ".hidden") == []
    with pytest.raises(NotADirectoryError):
        scan_directory(library, "2031/nope")
    with pytest.raises(NotADirectoryError):
        scan_directory(library / "unmounted")
    with pytest.raises(ValueError):
        scan_directory(library, "../outside")


def test_scan_custom_trash_dirname_and_root_level_files(tmp_path: Path):
    _touch(tmp_path / "DSC0001.NEF")
    _touch(tmp_path / "bin" / "DSC0002.NEF")
    groups = scan_directory(tmp_path, trash_dirname="bin")
    assert [(g.shoot, g.rel_dir, g.stem) for g in groups] == [("root", "", "DSC0001")]
    assert groups[0].raw_files[0].rel_path == "DSC0001.NEF"


# ---------------------------------------------------------------------------
# embedded preview
# ---------------------------------------------------------------------------

def _corrupt_sof_segment(w: int, h: int, size: int) -> bytes:
    """SOI + a well-formed SOF0 announcing w x h, then junk instead of tables and scan data."""
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, h, w, 3) + bytes(
        [1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1])
    return b"\xff\xd8" + sof + b"\x55" * size + b"\xff\xd9"


@pytest.mark.parametrize("n_tiles", [4, 2])
def test_preview_skips_dng_tiles_and_picks_the_real_preview(tmp_path: Path, n_tiles: int):
    tile = _jpeg(512, 448, seed=1, quality=98)
    preview = _jpeg(1024, 683, seed=2, quality=60)
    assert len(tile) > len(preview), "tiles must be the larger candidates for this test"
    body = b"II*\0" + b"\0" * 5000 + b"".join(tile + b"\0" * 300 for _ in range(n_tiles))
    path = _touch(tmp_path / "_NJS0001.dng", body + preview + b"\0" * 2000)

    got = extract_embedded_preview(path)
    assert got is not None
    assert (got.width, got.height) == (1024, 683)
    assert got.jpeg_bytes == preview
    assert got.source_kind is PreviewSourceKind.DNG_EMBEDDED
    assert got.head_bytes_read == path.stat().st_size


def test_preview_tile_only_dng_has_no_preview(tmp_path: Path):
    body = b"II*\0" + b"".join(_jpeg(512, 448, seed=s) + b"\0" * 64 for s in range(4))
    assert extract_embedded_preview(_touch(tmp_path / "tiles.dng", body)) is None
    assert extract_embedded_preview(_touch(tmp_path / "empty.ARW", b"II*\0" + b"\0" * 999)) is None


def test_preview_skips_segment_with_valid_sof_that_does_not_decode(tmp_path: Path):
    good = _jpeg(1616, 1080, seed=3, quality=70)
    bad = _corrupt_sof_segment(2000, 1500, len(good) + 50_000)
    path = _touch(tmp_path / "_NJS0002.ARW", b"II*\0" + bad + b"\0" * 100 + good)

    got = extract_embedded_preview(path)
    assert got is not None
    assert (got.width, got.height) == (1616, 1080)
    assert got.jpeg_bytes == good
    assert got.source_kind is PreviewSourceKind.RAW_NATIVE


def test_preview_respects_min_width_and_prefers_the_largest(tmp_path: Path):
    thumb, mid = _jpeg(160, 120, seed=4), _jpeg(640, 426, seed=5)
    path = _touch(tmp_path / "a.ARW", b"MM\0*" + thumb + b"\0" * 10 + mid + b"\0" * 10)
    got = extract_embedded_preview(path)
    assert got is not None and (got.width, got.height) == (640, 426)
    assert extract_embedded_preview(path, min_w=800) is None
    only_thumb = _touch(tmp_path / "b.ARW", b"MM\0*" + thumb)
    assert extract_embedded_preview(only_thumb) is None
    assert extract_embedded_preview(only_thumb, min_w=100).jpeg_bytes == thumb


def test_preview_escalates_past_the_first_head(tmp_path: Path):
    preview = _jpeg(1616, 1080, seed=6, quality=70)
    thumb = _jpeg(160, 120, seed=7)
    body = b"II*\0" + thumb + b"\0" * 1_600_000 + preview + b"\0" * 3_000_000
    path = _touch(tmp_path / "_NJS0003.ARW", body)

    got = extract_embedded_preview(path)
    assert got is not None
    assert got.jpeg_bytes == preview
    assert got.head_bytes_read == 4_000_000      # 1.5 MB was not enough, 4 MB was

    early = _touch(tmp_path / "_NJS0004.ARW", b"II*\0" + preview + b"\0" * 3_000_000)
    assert extract_embedded_preview(early).head_bytes_read == 1_500_000


def test_preview_dng_reads_on_past_a_small_frame_but_falls_back_to_it(tmp_path: Path):
    small, full = _jpeg(512, 342, seed=8), _jpeg(1024, 683, seed=9)
    deep = _touch(tmp_path / "deep.dng",
                  b"II*\0" + small + b"\0" * 2_600_000 + full + b"\0" * 100)
    got = extract_embedded_preview(deep)
    assert (got.width, got.jpeg_bytes) == (1024, full)
    assert got.head_bytes_read > 2_500_000

    lonely = _touch(tmp_path / "lonely.dng", b"II*\0" + small + b"\0" * 2_600_000)
    got = extract_embedded_preview(lonely)
    assert got is not None and (got.width, got.height) == (512, 342)


# ---------------------------------------------------------------------------
# three-tier cache
# ---------------------------------------------------------------------------

def _marked_jpeg(w: int, h: int) -> bytes:
    """Mid-grey frame with a saturated red block in the top-left corner (sensor orientation)."""
    img = np.full((h, w, 3), 128, np.uint8)
    img[: h // 4, : w // 4] = (40, 60, 230)      # BGR
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


def test_three_tier_adobe_rgb_rotated(tmp_path: Path):
    thumbs, previews = tmp_path / "thumbs", tmp_path / "previews"
    src = _marked_jpeg(808, 540)
    art = build_three_tier_previews(src, 6, PreviewColorSpace.ADOBE_RGB,
                                    PreviewSourceKind.RAW_NATIVE, thumbs, previews)

    assert re.match(KEY_RE % r"_orig\.jpg", art.preview_orig_key)
    assert re.match(KEY_RE % r"_srgb\.jpg", art.preview_srgb_key)
    assert re.match(KEY_RE % r"_thumb\.webp", art.thumb_key)
    assert art.preview_srgb_key != art.preview_orig_key
    assert (art.preview_width, art.preview_height) == (540, 808)      # flip 6 = 90 CW
    assert art.colorspace is PreviewColorSpace.ADOBE_RGB
    assert art.source_kind is PreviewSourceKind.RAW_NATIVE

    orig_bytes = (previews / art.preview_orig_key).read_bytes()
    srgb_bytes = (previews / art.preview_srgb_key).read_bytes()
    assert Image.open(io.BytesIO(orig_bytes)).info["icc_profile"] == adobe_rgb_icc()
    assert Image.open(io.BytesIO(srgb_bytes)).info["icc_profile"] == srgb_icc()

    orig, srgb = _decode(orig_bytes), _decode(srgb_bytes)
    assert orig.shape == srgb.shape == (808, 540, 3)
    # 90 CW moves the top-left marker to the top-right corner
    assert orig[50, 500, 2] > 200 and orig[50, 40, 2] < 150 and orig[750, 500, 2] < 150
    # the sRGB copy is the converted picture, not a second copy of the Adobe RGB pixels
    expect = adobergb_to_srgb_bgr(orig).astype(np.int16)
    assert np.abs(srgb.astype(np.int16) - expect).mean() < 2.0
    assert np.abs(srgb.astype(np.int16) - orig.astype(np.int16)).max() > 10

    thumb = Image.open(thumbs / art.thumb_key)
    assert thumb.format == "WEBP" and thumb.size == (241, 360)
    px = np.asarray(thumb.convert("RGB"))
    assert px[20, 220, 0] > 200 and px[20, 20, 0] < 170              # upright, RGB order
    assert (thumbs / art.thumb_key).stat().st_size < 30_000

    assert not list(tmp_path.rglob("*.tmp"))
    assert len([p for p in previews.rglob("*") if p.is_file()]) == 2
    assert len([p for p in thumbs.rglob("*") if p.is_file()]) == 1


def test_three_tier_srgb_shares_one_preview_file_and_keeps_the_stream(tmp_path: Path):
    thumbs, previews = tmp_path / "thumbs", tmp_path / "previews"
    src = _jpeg(1024, 683, seed=11)
    art = build_three_tier_previews(src, 0, PreviewColorSpace.SRGB,
                                    PreviewSourceKind.DNG_EMBEDDED, thumbs, previews)
    assert art.preview_srgb_key == art.preview_orig_key
    assert (art.preview_width, art.preview_height) == (1024, 683)
    files = [p for p in previews.rglob("*") if p.is_file()]
    assert len(files) == 1
    # flip 0: the embedded stream is kept bit for bit, only the ICC segment is added
    assert files[0].read_bytes() == inject_jpeg_icc(src, PreviewColorSpace.SRGB)
    assert Image.open(thumbs / art.thumb_key).size == (360, 240)

    before = files[0].stat().st_mtime_ns
    again = build_three_tier_previews(src, 0, PreviewColorSpace.SRGB,
                                      PreviewSourceKind.DNG_EMBEDDED, thumbs, previews)
    assert again == art and files[0].stat().st_mtime_ns == before     # idempotent, no rewrite


def test_three_tier_small_preview_is_not_upscaled_and_garbage_is_rejected(tmp_path: Path):
    art = build_three_tier_previews(_jpeg(200, 120, seed=12), 3, PreviewColorSpace.SRGB,
                                    PreviewSourceKind.HALF_RENDERED, tmp_path / "t",
                                    tmp_path / "p")
    assert (art.preview_width, art.preview_height) == (200, 120)
    assert Image.open(tmp_path / "t" / art.thumb_key).size == (200, 120)
    with pytest.raises(ValueError):
        build_three_tier_previews(b"not a jpeg", 0, PreviewColorSpace.SRGB,
                                  PreviewSourceKind.RAW_NATIVE, tmp_path / "t", tmp_path / "p")


def test_store_focus_crop(tmp_path: Path):
    crop = _jpeg(768, 768, seed=13)
    key = store_focus_crop(crop, tmp_path)
    assert re.match(KEY_RE % r"_crop\.jpg", key)
    assert (tmp_path / key).read_bytes() == crop
    assert store_focus_crop(crop, tmp_path) == key
    assert not list(tmp_path.rglob("*.tmp"))
    with pytest.raises(ValueError):
        store_focus_crop(b"RIFF....WEBP", tmp_path)


# ---------------------------------------------------------------------------
# half decode: preview render and 1:1 focus crop
# ---------------------------------------------------------------------------

def _blurry_with_sharp_patch(w: int, h: int, patch: tuple[int, int, int, int]) -> np.ndarray:
    """Out-of-focus noise everywhere, a crisp 8 px checkerboard inside patch (x0, y0, x1, y1)."""
    rng = np.random.default_rng(21)
    base = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 6)
    x0, y0, x1, y1 = patch
    yy, xx = np.mgrid[y0:y1, x0:x1]
    board = (((xx // 8) + (yy // 8)) % 2 * 255).astype(np.uint8)
    base[y0:y1, x0:x1] = board[..., None]
    return base


def test_focus_crop_auto_lands_on_the_sharp_patch():
    w, h = 3200, 2400                            # 4x4 grid -> 800x600 tiles
    patch = (1700, 650, 2000, 950)               # inside tile row 1, col 2, off its centre
    img = _blurry_with_sharp_patch(w, h, patch)
    jpeg, box = crop_focus_patch_1to1(img)

    assert set(box) == {"cx", "cy", "w", "h", "src_w", "src_h"}
    assert (box["w"], box["h"], box["src_w"], box["src_h"]) == (768, 768, w, h)
    x0, y0 = box["cx"] - 384, box["cy"] - 384
    assert x0 <= patch[0] and y0 <= patch[1]     # the crop contains the whole patch
    assert x0 + 768 >= patch[2] and y0 + 768 >= patch[3]
    assert abs(box["cx"] - 1850) <= 10 and abs(box["cy"] - 800) <= 10    # the patch centre

    crop = _decode(jpeg)
    assert crop.shape == (768, 768, 3)
    # 1:1, unscaled: the crop equals the source window up to JPEG noise
    window = img[y0:y0 + 768, x0:x0 + 768, ::-1]
    assert np.abs(crop.astype(np.int16) - window.astype(np.int16)).mean() < 6.0
    lap = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
    assert float((lap * lap).mean()) > 1000


def test_focus_crop_explicit_center_is_clamped_inside_the_image():
    img = np.zeros((1000, 1500, 3), np.uint8)
    _, box = crop_focus_patch_1to1(img, (0.5, 0.5))
    assert (box["cx"], box["cy"], box["w"], box["h"]) == (750, 500, 768, 768)
    _, box = crop_focus_patch_1to1(img, (0.0, 0.0))
    assert (box["cx"], box["cy"]) == (384, 384)
    _, box = crop_focus_patch_1to1(img, (1.0, 7.5))
    assert (box["cx"], box["cy"]) == (1500 - 384, 1000 - 384)
    jpeg, box = crop_focus_patch_1to1(img, (0.25, 0.9), crop_size=200)
    assert (box["cx"], box["cy"], box["w"], box["h"]) == (375, 900, 200, 200)
    assert _decode(jpeg).shape == (200, 200, 3)


def test_focus_crop_handles_images_smaller_than_the_crop():
    img = _picture(500, 400, seed=3)
    jpeg, box = crop_focus_patch_1to1(img)
    assert box == {"cx": 250, "cy": 200, "w": 500, "h": 400, "src_w": 500, "src_h": 400}
    assert _decode(jpeg).shape == (400, 500, 3)
    _, box = crop_focus_patch_1to1(np.full((2000, 3000, 3), 90, np.uint8))
    assert (box["cx"], box["cy"]) == (1500, 1000)          # featureless: image centre
    jpeg, box = crop_focus_patch_1to1(_picture(2000, 400, seed=4), (0.9, 0.1))
    assert (box["w"], box["h"], box["cy"]) == (768, 400, 200)
    assert _decode(jpeg).shape == (400, 768, 3)
    with pytest.raises(ValueError):
        crop_focus_patch_1to1(np.zeros((100, 100), np.uint8))


def test_render_preview_from_half():
    half = _picture(3984, 2660, seed=5)[..., ::-1].copy()          # RGB
    jpeg, w, h = render_preview_from_half(half)
    assert (w, h) == (1616, 1079)
    out = _decode(jpeg)
    assert out.shape == (1079, 1616, 3)
    # RGB in, correct colours out: the test picture's B channel ramps along x
    assert out[540, 1500, 0] > out[540, 100, 0] + 100

    portrait = np.ascontiguousarray(np.rot90(half))
    _, w, h = render_preview_from_half(portrait, long_side=808)
    assert (w, h) == (539, 808)
    _, w, h = render_preview_from_half(_picture(300, 200), long_side=1616)
    assert (w, h) == (300, 200)                                    # never upscaled


def test_decode_raw_half_uses_the_s6_parameters(monkeypatch: pytest.MonkeyPatch):
    seen: dict = {}

    class FakeRaw:
        class sizes:
            flip = 6

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def postprocess(self, **kw):
            seen.update(kw)
            return np.zeros((30, 20, 3), np.uint8)

    def fake_imread(path):
        seen["path"] = path
        return FakeRaw()

    monkeypatch.setattr(raw_decoder_mod.rawpy, "imread", fake_imread)
    half = decode_raw_half(Path("x") / "_NJS0001.ARW")
    assert (half.width, half.height, half.raw_flip) == (20, 30, 6)
    assert half.rgb.shape == (30, 20, 3)
    assert seen == {"path": str(Path("x") / "_NJS0001.ARW"), "half_size": True,
                    "use_camera_wb": True, "no_auto_bright": False, "output_bps": 8}


# ---------------------------------------------------------------------------
# ExifTool JSON parsing
# ---------------------------------------------------------------------------

ARW_TAGS = {
    "SourceFile": "/media/dslr/2025/2025-05-17/_NJS0001.ARW",
    "Composite:SubSecDateTimeOriginal": "2025:05:17 09:13:25.123+08:00",
    "ExifIFD:DateTimeOriginal": "2025:05:17 09:13:25",
    "ExifIFD:OffsetTimeOriginal": "+08:00",
    "IFD0:Orientation": 6,
    "IFD1:Orientation": 1,
    "ExifIFD:ColorSpace": 65535,
    "InteropIFD:InteropIndex": "R03",
    "IFD0:Make": "SONY",
    "IFD0:Model": "ILCE-7RM3",
    "ExifIFD:LensModel": "40mm F1.4 DG HSM | Art 018",
    "ExifIFD:FocalLength": 40.0,
    "ExifIFD:FocalLengthIn35mmFormat": 40,
    "ExifIFD:ExposureTime": 0.004,
    "ExifIFD:FNumber": 1.4,
    "ExifIFD:ISO": 100,
    "ExifIFD:ExposureCompensation": -0.7,
    "GPS:GPSLatitude": 30.271401388,
    "GPS:GPSLatitudeRef": "N",
    "GPS:GPSLongitude": 120.415377778,
    "GPS:GPSLongitudeRef": "E",
    "GPS:GPSAltitude": 12.5,
    "GPS:GPSAltitudeRef": 0,
    "IFD0:ImageWidth": 1616,
    "IFD0:ImageHeight": 1080,
    "IFD1:ImageWidth": 160,
    "IFD1:ImageHeight": 120,
    "SubIFD:ImageWidth": 7968,
    "SubIFD:ImageHeight": 5320,
    "ExifIFD:ExifImageWidth": 7952,
    "ExifIFD:ExifImageHeight": 5304,
    "File:FileType": "ARW",
}


def test_parse_exiftool_json_numeric_output():
    e = parse_exiftool_json(ARW_TAGS)
    tz = timezone(timedelta(hours=8))
    assert e.capture_time_iso == "2025-05-17T09:13:25.123000+08:00"
    assert e.capture_epoch == pytest.approx(
        datetime(2025, 5, 17, 9, 13, 25, 123000, tzinfo=tz).timestamp())
    assert e.orient_flip == 6                         # EXIF 6 (IFD0, not the IFD1 thumbnail)
    assert e.colorspace is PreviewColorSpace.ADOBE_RGB
    assert (e.camera_make, e.camera_model) == ("SONY", "ILCE-7RM3")
    assert e.lens_model == "40mm F1.4 DG HSM | Art 018"
    assert (e.focal_length_mm, e.focal_35mm) == (40.0, 40.0)
    assert e.shutter_s == pytest.approx(1 / 250)
    assert e.f_number == pytest.approx(1.4)
    assert e.iso == 100 and isinstance(e.iso, int)
    assert e.exposure_bias == pytest.approx(-0.7)
    assert (e.gps_lat, e.gps_lon, e.gps_alt) == pytest.approx((30.271401388, 120.415377778, 12.5))
    assert (e.raw_width, e.raw_height) == (7968, 5320)   # the RAW IFD, not preview/thumbnail
    assert "SourceFile" not in e.raw_tags
    assert e.raw_tags["InteropIFD:InteropIndex"] == "R03"


def test_parse_exiftool_json_bare_keys_fractions_and_southern_western_gps():
    e = parse_exiftool_json({
        "SourceFile": "C:/pics/a.ARW",
        "DateTimeOriginal": "2025:05:17 09:13:25", "SubSecTimeOriginal": "05",
        "Orientation": 8, "ColorSpace": 1, "InteropIndex": "R98",
        "ExposureTime": "1/250", "FNumber": "2.8", "ISO": "3200 3200",
        "GPSLatitude": 33.8688, "GPSLatitudeRef": "S",
        "GPSLongitude": 70.6693, "GPSLongitudeRef": "W",
        "GPSAltitude": 20.0, "GPSAltitudeRef": 1,
        "ExifImageWidth": 7952, "ExifImageHeight": 5304,
    })
    assert e.capture_time_iso == "2025-05-17T09:13:25.050000"      # no offset: stays naive
    assert e.capture_epoch == pytest.approx(
        datetime(2025, 5, 17, 9, 13, 25, 50000, tzinfo=UTC).timestamp())
    assert e.orient_flip == 5                                      # EXIF 8 = 90 CCW
    assert e.colorspace is PreviewColorSpace.SRGB
    assert e.shutter_s == pytest.approx(0.004)
    assert e.f_number == pytest.approx(2.8)
    assert e.iso == 3200
    assert (e.gps_lat, e.gps_lon, e.gps_alt) == pytest.approx((-33.8688, -70.6693, -20.0))
    assert (e.raw_width, e.raw_height) == (7952, 5304)

    # Composite values are signed already under -n: the Ref must not flip them back
    signed = parse_exiftool_json({
        "Composite:GPSLatitude": -33.8688, "GPS:GPSLatitude": 33.8688, "GPS:GPSLatitudeRef": "S",
        "Composite:GPSLongitude": -70.6693, "GPS:GPSLongitude": 70.6693,
        "GPS:GPSLongitudeRef": "W"})
    assert (signed.gps_lat, signed.gps_lon) == pytest.approx((-33.8688, -70.6693))


def test_parse_exiftool_json_dng_and_empty_values():
    dng = {"ExifIFD:ColorSpace": 65535, "InteropIFD:InteropIndex": "R03",
           "IFD0:PreviewColorSpace": 2}
    # a DNG's preview follows PreviewColorSpace, whatever the camera's EXIF ColorSpace said
    assert parse_exiftool_json(dng, Path("a.dng")).colorspace is PreviewColorSpace.SRGB
    assert parse_exiftool_json({"PreviewColorSpace": 3}, Path("a.DNG")).colorspace \
        is PreviewColorSpace.ADOBE_RGB
    assert parse_exiftool_json({"File:FileType": "DNG", "SubIFD:PreviewColorSpace": 3}
                               ).colorspace is PreviewColorSpace.ADOBE_RGB

    e = parse_exiftool_json({
        "DateTimeOriginal": "0000:00:00 00:00:00", "Orientation": 2,
        "ExposureTime": 0, "FNumber": "undef", "ISO": "",
        "GPSLatitude": 0, "GPSLongitude": 0, "GPSAltitude": 3.0, "FocalLength": 0})
    assert (e.capture_time_iso, e.capture_epoch) == (None, None)
    assert e.orient_flip == 0                                      # mirrored: not produced here
    assert (e.shutter_s, e.f_number, e.iso, e.focal_length_mm) == (None, None, None, None)
    assert (e.gps_lat, e.gps_lon, e.gps_alt) == (None, None, None)
    assert (e.raw_width, e.raw_height) == (None, None)
    assert e.colorspace is PreviewColorSpace.SRGB and e.exposure_bias is None


def test_parse_exif_datetime_forms():
    assert parse_exif_datetime("2025:05:17 09:13:25Z") == (
        "2025-05-17T09:13:25+00:00", 1747473205.0)
    assert parse_exif_datetime("2025:05:17 09:13:25", None, "-05:00")[1] == 1747473205.0 + 5 * 3600
    assert parse_exif_datetime("2025:05:17 09:13:25", 7)[0] == "2025-05-17T09:13:25.700000"
    assert parse_exif_datetime("garbage") == (None, None)
    assert parse_exif_datetime(None) == (None, None)


def test_capture_time_from_raw_tags():
    import rawselect.ingest as ingest_pkg
    from rawselect.ingest import exiftool as exiftool_mod

    assert "capture_time_from_raw_tags" in exiftool_mod.__all__
    assert "capture_time_from_raw_tags" in ingest_pkg.__all__

    # Group-qualified ExifTool tags with subsec + offset
    assert capture_time_from_raw_tags({
        "ExifIFD:DateTimeOriginal": "2025:05:17 14:03:22",
        "ExifIFD:SubSecTimeOriginal": "45",
        "ExifIFD:OffsetTimeOriginal": "+08:00",
    }) == "2025-05-17T14:03:22.450000+08:00"

    # Matches ExtractedExif.capture_time_iso on the full ARW tag fixture
    assert capture_time_from_raw_tags(ARW_TAGS) == parse_exiftool_json(ARW_TAGS).capture_time_iso

    # Bare keys without offset stay naive
    assert capture_time_from_raw_tags({
        "DateTimeOriginal": "2025:05:17 14:03:22",
    }) == "2025-05-17T14:03:22"

    # Empty, None, or reset clock -> None
    assert capture_time_from_raw_tags(None) is None
    assert capture_time_from_raw_tags({}) is None
    assert capture_time_from_raw_tags({"ExifIFD:DateTimeOriginal": "0000:00:00 00:00:00"}) is None


# ---------------------------------------------------------------------------
# ExifTool stay_open protocol, against a stand-in executable
# ---------------------------------------------------------------------------

FAKE_EXIFTOOL = r'''
import json, os, sys, time
state = sys.argv[1]
assert sys.argv[2:] == ["-stay_open", "True", "-@", "-"], sys.argv
inp, out = sys.stdin.buffer, sys.stdout.buffer
args = []
while True:
    line = inp.readline()
    if not line:
        break
    arg = line.decode("utf-8").rstrip("\r\n")
    args.append(arg)
    if args[-2:] == ["-stay_open", "False"]:
        open(os.path.join(state, "closed"), "a").close()
        break
    if not arg.startswith("-execute"):
        continue
    n, cmd, args = arg[len("-execute"):], args[:-1], []
    with open(os.path.join(state, "args.json"), "w", encoding="utf-8") as fh:
        json.dump(cmd, fh, ensure_ascii=False)
    items = []
    for f in (a for a in cmd if not a.startswith("-") and a != "filename=utf8"):
        name = os.path.basename(f)
        crashed = os.path.join(state, "crashed")
        if "CRASH" in name and not os.path.exists(crashed):
            open(crashed, "a").close()
            os._exit(3)
        if "HANG" in name:
            time.sleep(8)
        if "MISSING" in name:
            sys.stderr.write("Error: File not found - " + name + "\n")
            sys.stderr.flush()
            continue
        item = {"SourceFile": f.replace("\\", "/")}
        if "BAD" in name:
            item["ExifTool:Error"] = "File format error"
        else:
            item.update({"IFD0:Orientation": 6, "IFD0:Model": name,
                         "ExifIFD:ExposureTime": 0.004, "System:Pid": os.getpid()})
        items.append(item)
    if items:
        out.write(json.dumps(items, ensure_ascii=False, indent=1).encode("utf-8") + b"\r\n")
    out.write(("{ready" + n + "}\r\n").encode("ascii"))
    out.flush()
'''


@pytest.fixture
def fake_exiftool(tmp_path: Path) -> tuple[list[str], Path]:
    state = tmp_path / "exiftool_state"
    state.mkdir()
    script = tmp_path / "fake_exiftool.py"
    script.write_text(FAKE_EXIFTOOL, encoding="utf-8")
    # the base interpreter, not the venv launcher: a launcher would outlive kill() as a child
    python = getattr(sys, "_base_executable", None) or sys.executable
    return [python, str(script), str(state)], state


def test_exiftool_process_roundtrip_utf8_and_clean_shutdown(fake_exiftool, tmp_path: Path):
    cmd, state = fake_exiftool
    photo = tmp_path / "测试 目录" / "_NJS0001.ARW"
    with ExifToolProcess(cmd) as proc:
        assert not proc.running                       # lazy: nothing spawned yet
        e = proc.extract(photo)
        assert proc.running and proc.restarts == 0
        assert (e.orient_flip, e.camera_model) == (6, "_NJS0001.ARW")
        assert e.shutter_s == pytest.approx(0.004)
        first_pid = e.raw_tags["System:Pid"]
        assert proc.extract(photo).raw_tags["System:Pid"] == first_pid   # same child reused

        sent = json.loads((state / "args.json").read_text(encoding="utf-8"))
        assert sent[:7] == ["-json", "-n", "-a", "-G1", "-q", "-charset", "filename=utf8"]
        assert "-Orientation" in sent and "-InteropIndex" in sent and "-GPSLatitude" in sent
        assert sent[-1] == os.path.abspath(photo)     # non-ASCII path arrives intact

        tags = proc.read_tags([tmp_path / "b.ARW", tmp_path / "MISSING.ARW", tmp_path / "a.ARW"])
        assert [t and t["IFD0:Model"] for t in tags] == ["b.ARW", None, "a.ARW"]
        with pytest.raises(ExifToolError, match="returned nothing"):
            proc.extract(tmp_path / "MISSING.ARW")
        with pytest.raises(ExifToolError, match="File format error"):
            proc.extract(tmp_path / "BAD.ARW")
        with pytest.raises(ValueError):
            proc.execute(["-ver\n-stay_open"])
    assert not proc.running
    assert (state / "closed").exists()                # got `-stay_open False`, not a kill


def test_exiftool_process_restarts_a_dead_worker(fake_exiftool, tmp_path: Path):
    cmd, state = fake_exiftool
    with ExifToolProcess(cmd) as proc:
        pid = proc.extract(tmp_path / "a.ARW").raw_tags["System:Pid"]
        e = proc.extract(tmp_path / "CRASH.ARW")      # child dies mid-command, once
        assert (state / "crashed").exists()
        assert proc.restarts == 1
        assert e.camera_model == "CRASH.ARW" and e.raw_tags["System:Pid"] != pid

        proc._proc.kill()                             # killed from outside between commands
        proc._proc.wait()
        assert proc.extract(tmp_path / "b.ARW").camera_model == "b.ARW"
        assert proc.restarts == 2


def test_exiftool_process_kills_a_hung_worker_and_recovers(fake_exiftool, tmp_path: Path):
    cmd, _ = fake_exiftool
    with ExifToolProcess(cmd) as proc:
        proc.start()
        hung = proc._proc
        with pytest.raises(ExifToolError, match="no answer"):
            proc.execute(["-json", str(tmp_path / "HANG.ARW")], timeout=0.5)
        assert hung.wait(timeout=5) is not None and not proc.running
        assert proc.extract(tmp_path / "a.ARW").camera_model == "a.ARW"


def _tiff_with_exif(path: Path) -> Path:
    """A TIFF carrying the EXIF an ARW header has, saved under a RAW extension."""
    exif = Image.Exif()
    exif[0x010F], exif[0x0110], exif[0x0112] = "SONY", "ILCE-7RM3", 6
    sub = exif.get_ifd(0x8769)
    sub[0x9003], sub[0x9011] = "2025:05:17 09:13:25", "+08:00"
    sub[0x829A], sub[0x829D] = IFDRational(1, 200), IFDRational(14, 10)
    sub[0x8827], sub[0x920A], sub[0xA434] = 400, IFDRational(40, 1), "40mm F1.4 DG HSM"
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = "S", (IFDRational(33), IFDRational(30), IFDRational(0))
    gps[3], gps[4] = "E", (IFDRational(151), IFDRational(15), IFDRational(0))
    gps[5], gps[6] = b"\x00", IFDRational(58, 1)
    exif[0x8769], exif[0x8825] = sub, gps             # Pillow only writes sub-IFDs it sees here
    Image.new("RGB", (16, 16), (10, 20, 30)).save(path, format="TIFF", exif=exif)
    return path


def test_exif_fallback_reads_the_tiff_header(tmp_path: Path):
    e = extract_exif_fallback(_tiff_with_exif(tmp_path / "_NJS0001.ARW"))
    assert (e.camera_make, e.camera_model, e.lens_model) == ("SONY", "ILCE-7RM3",
                                                             "40mm F1.4 DG HSM")
    assert e.orient_flip == 6
    assert e.capture_time_iso == "2025-05-17T09:13:25+08:00"
    assert e.capture_epoch == pytest.approx(1747473205.0 - 8 * 3600)
    assert e.shutter_s == pytest.approx(1 / 200) and e.f_number == pytest.approx(1.4)
    assert (e.iso, e.focal_length_mm) == (400, 40.0)
    assert (e.gps_lat, e.gps_lon, e.gps_alt) == pytest.approx((-33.5, 151.25, 58.0))
    assert e.colorspace is PreviewColorSpace.SRGB
    assert e.raw_tags["Fallback:Source"] == "pillow+rawpy"
    json.dumps(e.raw_tags)                            # JSONB-ready

    junk = extract_exif_fallback(_touch(tmp_path / "junk.ARW", b"\x00" * 4096))
    assert (junk.capture_time_iso, junk.orient_flip, junk.iso) == (None, 0, None)
    with pytest.raises(FileNotFoundError):
        extract_exif_fallback(tmp_path / "nope.ARW")


def test_exiftool_pool_batches_in_order_and_falls_back_per_file(fake_exiftool, tmp_path: Path,
                                                               caplog):
    cmd, state = fake_exiftool
    bad = _tiff_with_exif(tmp_path / "BAD.ARW")
    paths = [tmp_path / f"f{i}.ARW" for i in range(5)]
    paths.insert(3, bad)
    with caplog.at_level(logging.WARNING, logger="rawselect.ingest.exiftool"):
        with ExifToolPool(size=2, executable=cmd, batch_size=2) as pool:
            assert pool.available
            assert pool.extract_many([]) == []
            out = pool.extract_many(paths)
            assert pool.extract(paths[0]).camera_model == "f0.ARW"
    assert [e.camera_model for e in out] == ["f0.ARW", "f1.ARW", "f2.ARW", "ILCE-7RM3",
                                             "f3.ARW", "f4.ARW"]
    assert out[3].raw_tags["Fallback:Source"] == "pillow+rawpy"       # ExifTool refused it
    assert "File format error" in caplog.text
    assert len({e.raw_tags["System:Pid"] for e in out if "System:Pid" in e.raw_tags}) <= 2
    assert (state / "closed").exists()
    with pytest.raises(RuntimeError):
        pool.extract(paths[0])


def test_pool_and_process_without_an_exiftool_install(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(exiftool_mod, "find_exiftool", lambda: None)
    photo = _tiff_with_exif(tmp_path / "_NJS0002.ARW")
    with ExifToolPool(size=2) as pool:
        assert not pool.available
        assert pool.extract(photo).camera_model == "ILCE-7RM3"
        assert [e.iso for e in pool.extract_many([photo, photo, photo])] == [400, 400, 400]
    with pytest.raises(ExifToolNotFound):
        ExifToolProcess().start()
    with pytest.raises(ExifToolNotFound):
        ExifToolProcess(str(tmp_path / "no-such-exiftool")).extract(photo)
