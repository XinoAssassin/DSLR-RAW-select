"""Unit tests for rawselect.common, including parity with the proven tools/ implementations."""
from __future__ import annotations

import io
import os
import struct
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pytest
from PIL import Image

from rawselect.common import (
    COMPANION_IMAGE_EXTS,
    DNG_EXTS,
    IGNORED_VIDEO_EXTS,
    RAW_NATIVE_EXTS,
    CullTier,
    FileKind,
    PreviewColorSpace,
    PreviewSourceKind,
    Settings,
    StageStatus,
    adobe_rgb_icc,
    adobergb_to_srgb_bgr,
    adobergb_to_srgb_rgb,
    configure_console_utf8,
    detect_raw_colorspace,
    exif_to_flip,
    get_settings,
    infer_shoot_name,
    inject_jpeg_icc,
    is_inside_trash,
    normalize_rel_dir,
    rotate_chw_tensor,
    rotate_ndarray,
    setup_logging,
    sha256_bytes,
    sharded_cache_relpath,
    split_logical_key,
    srgb_icc,
)

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import iccprofiles as tools_icc  # noqa: E402
import rawscreener as tools_rs  # noqa: E402

FLIPS = (0, 3, 5, 6)


# ---------------------------------------------------------------------------
# types / log / config
# ---------------------------------------------------------------------------

def test_enum_values_are_the_db_contract():
    assert FileKind.DNG == "dng_lr_or_native"
    assert PreviewColorSpace.ADOBE_RGB == "adobe_rgb"
    assert PreviewSourceKind.HALF_RENDERED == "half_rendered"
    assert StageStatus.SKIPPED == "skipped"
    assert {t.value for t in CullTier} == {"keep", "reject_hard", "reject_dup", "review_suspect"}


def test_extension_sets_are_disjoint_and_lower_case():
    sets = [RAW_NATIVE_EXTS, DNG_EXTS, COMPANION_IMAGE_EXTS, IGNORED_VIDEO_EXTS]
    for i, a in enumerate(sets):
        assert all(x == x.lower() and not x.startswith(".") for x in a)
        for b in sets[i + 1:]:
            assert not a & b
    assert "arw" in RAW_NATIVE_EXTS and "dng" not in RAW_NATIVE_EXTS


def test_logging_utf8(capsys):
    configure_console_utf8()
    log = setup_logging("debug", service="test-svc")
    setup_logging("DEBUG", service="test-svc")            # idempotent: still one handler
    log.info("拍摄 2025-05-17")
    err = capsys.readouterr().err
    assert err.count("拍摄 2025-05-17") == 1
    assert "test-svc" in err and "INFO" in err


def test_settings_defaults(monkeypatch):
    for k in list(os.environ):
        if k.startswith("RAWSELECT_"):
            monkeypatch.delenv(k)
    s = Settings()
    assert s.media_root == Path("/media/dslr")
    assert s.trash_dirname == "_trash"
    assert s.gpu_memory_fraction == pytest.approx(0.80)
    assert s.iqa_max_long_side == 1024
    assert s.prefer_nvjpeg is True


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("RAWSELECT_RAW_DECODE_WORKERS", "12")
    monkeypatch.setenv("RAWSELECT_PREFER_NVJPEG", "false")
    monkeypatch.setenv("RAWSELECT_MEDIA_ROOT", "/mnt/data/Pictures/DSLR")
    monkeypatch.setenv("RAWSELECT_UNKNOWN_THING", "x")          # extra="ignore"
    get_settings.cache_clear()
    try:
        s = get_settings()
        assert s.raw_decode_workers == 12
        assert s.prefer_nvjpeg is False
        assert s.media_root == Path("/mnt/data/Pictures/DSLR")
        assert get_settings() is s
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, want", [
    ("", ""), ("/", ""), (".", ""), ("2025/2025-05-17", "2025/2025-05-17"),
    ("/2025/2025-05-17/", "2025/2025-05-17"), ("2025\\2025-05-17\\", "2025/2025-05-17"),
    ("2025//./2025-05-17", "2025/2025-05-17"), (Path("2025") / "2025-05-17", "2025/2025-05-17"),
    ("2025/婚礼 外拍", "2025/婚礼 外拍"),
])
def test_normalize_rel_dir(raw, want):
    assert normalize_rel_dir(raw) == want


@pytest.mark.parametrize("bad", ["..", "../etc", "2025/../../x", "2025\\..\\x", "C:/x", "C:\\x"])
def test_normalize_rel_dir_rejects_traversal(bad):
    with pytest.raises(ValueError):
        normalize_rel_dir(bad)


@pytest.mark.parametrize("root, path, want", [
    (PurePosixPath("/media/dslr"), PurePosixPath("/media/dslr/2025/2025-05-17/_NJS0001.ARW"),
     ("2025/2025-05-17", "_NJS0001", "arw")),
    (PureWindowsPath(r"P:\DSLR"), PureWindowsPath(r"P:\DSLR\2025\2025-05-17\_NJS0001.dng"),
     ("2025/2025-05-17", "_NJS0001", "dng")),
    (PureWindowsPath(r"p:\DSLR"), PureWindowsPath(r"P:\DSLR\2025\a.b.HIF"), ("2025", "a.b", "hif")),
    ("/media/dslr/", "/media/dslr/_NJS0001.ARW", ("", "_NJS0001", "arw")),
    ("/media/dslr", "/media/dslr/2025/README", ("2025", "README", "")),
])
def test_split_logical_key(root, path, want):
    assert split_logical_key(root, path) == want


@pytest.mark.parametrize("path", ["/media/other/2025/a.arw", "/media/dslrX/a.arw", "/media/dslr",
                                  "/media/dslr/2025/../../etc/a.arw"])
def test_split_logical_key_outside_root(path):
    with pytest.raises(ValueError):
        split_logical_key(PurePosixPath("/media/dslr"), PurePosixPath(path))


def test_infer_shoot_name():
    assert infer_shoot_name("2025/2025-05-17") == "2025-05-17"
    assert infer_shoot_name("2024/2024-03-01") == "2024-03-01"
    assert infer_shoot_name("2025-05-17") == "2025-05-17"
    assert infer_shoot_name("2025") == "2025"
    assert infer_shoot_name("") == "root"
    assert infer_shoot_name("2025/20250517_portrait") == "20250517_portrait"
    assert infer_shoot_name("2025/2025-05-17/selected") == "2025-05-17_selected"
    assert infer_shoot_name("2024/misc") == "2024_misc"
    assert infer_shoot_name("2025/misc") == "2025_misc"
    assert infer_shoot_name("2024/misc") != infer_shoot_name("2025/misc")
    assert infer_shoot_name("2025/b") == "2025_b"
    assert infer_shoot_name("Trips/Japan") == "Trips_Japan"
    assert infer_shoot_name("Trips/2025-05-01 Kyoto") == "Trips_2025-05-01 Kyoto"
    assert infer_shoot_name(r"2024\misc") == "2024_misc"


def test_sharded_cache_relpath_and_sha():
    h = sha256_bytes(b"rawselect")
    assert len(h) == 64
    assert sharded_cache_relpath(h) == f"{h[:2]}/{h[2:4]}/{h}.jpg"
    assert sharded_cache_relpath(h.upper(), "_srgb", "webp") == f"{h[:2]}/{h[2:4]}/{h}_srgb.webp"
    with pytest.raises(ValueError):
        sharded_cache_relpath("../../etc/passwd")


def test_is_inside_trash():
    assert is_inside_trash("_trash")
    assert is_inside_trash("_trash/2025/2025-05-17")
    assert is_inside_trash("/_trash\\2025")
    assert not is_inside_trash("2025/_trash")
    assert not is_inside_trash("_trash2/2025")
    assert not is_inside_trash("")
    assert is_inside_trash(".Trash/x", trash_dirname=".Trash")


# ---------------------------------------------------------------------------
# orientation
# ---------------------------------------------------------------------------

def test_exif_to_flip():
    assert [exif_to_flip(o) for o in (None, 1, 3, 6, 8)] == [0, 0, 3, 6, 5]
    assert all(exif_to_flip(o) == 0 for o in (0, 2, 4, 5, 7, 99))


def _cv2_reference(img, flip):
    """The tools/rawscreener.py ORIENT_ROT + cv2.rotate path."""
    import cv2
    k = tools_rs.ORIENT_ROT.get(flip)
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == -1:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return img


@pytest.mark.parametrize("flip", FLIPS)
def test_rotate_ndarray_matches_tools_cv2(flip):
    img = np.random.default_rng(flip).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    out = rotate_ndarray(img, flip)
    assert out.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(out, _cv2_reference(img, flip))
    if flip in (5, 6):
        assert out.shape == (7, 5, 3)
    np.testing.assert_array_equal(rotate_ndarray(img[..., 0], flip), out[..., 0])


def test_rotate_direction():
    img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    np.testing.assert_array_equal(rotate_ndarray(img, 6), [[3, 1], [4, 2]])   # 90 CW
    np.testing.assert_array_equal(rotate_ndarray(img, 5), [[2, 4], [1, 3]])   # 90 CCW
    np.testing.assert_array_equal(rotate_ndarray(img, 3), [[4, 3], [2, 1]])


@pytest.mark.parametrize("flip", FLIPS)
def test_rotate_chw_tensor_matches_ndarray(flip):
    torch = pytest.importorskip("torch")
    hwc = np.random.default_rng(10 + flip).integers(0, 256, (6, 9, 3), dtype=np.uint8)
    chw = torch.from_numpy(hwc.copy()).permute(2, 0, 1)
    got = rotate_chw_tensor(chw, flip).permute(1, 2, 0).contiguous().numpy()
    np.testing.assert_array_equal(got, rotate_ndarray(hwc, flip))
    # tools/rawscreener.py GPU path: torch.rot90 with _TORCH_ROT over dims (1, 2)
    k = tools_rs._TORCH_ROT.get(tools_rs.ORIENT_ROT.get(flip))
    ref = torch.rot90(chw, k, dims=(1, 2)) if k else chw
    assert torch.equal(rotate_chw_tensor(chw, flip), ref)
    batch = chw.unsqueeze(0)
    assert torch.equal(rotate_chw_tensor(batch, flip)[0], ref)


# ---------------------------------------------------------------------------
# icc
# ---------------------------------------------------------------------------

def test_icc_byte_parity_with_tools():
    assert adobe_rgb_icc() == tools_icc.adobe_rgb_icc()
    # LittleCMS stamps the creation second into the ICC header (24:36) and profile ID (84:100).
    s1, s2 = srgb_icc(), tools_icc.srgb_icc()
    assert len(s1) == len(s2)
    assert s1[:24] == s2[:24] and s1[36:84] == s2[36:84] and s1[100:] == s2[100:]
    p = adobe_rgb_icc()
    assert struct.unpack(">I", p[:4])[0] == len(p) and p[36:40] == b"acsp"


def test_icc_profiles_load_in_littlecms():
    from PIL import ImageCms
    desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(adobe_rgb_icc())))
    assert "Adobe RGB" in desc


def _jpeg(icc: bytes | None = None, exif: bool = False) -> bytes:
    rng = np.random.default_rng(7)
    im = Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    buf = io.BytesIO()
    kw = {"quality": 90}
    if icc is not None:
        kw["icc_profile"] = icc
    if exif:
        ex = Image.Exif()
        ex[0x0112] = 6
        kw["exif"] = ex.tobytes()
    im.save(buf, "JPEG", **kw)
    return buf.getvalue()


def _decode(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def _scan(b: bytes) -> bytes:
    return b[b.index(b"\xff\xda"):]


@pytest.mark.parametrize("cs, profile", [(PreviewColorSpace.ADOBE_RGB, adobe_rgb_icc),
                                         (PreviewColorSpace.SRGB, srgb_icc)])
def test_inject_jpeg_icc_lossless(cs, profile):
    src = _jpeg()
    out = inject_jpeg_icc(src, cs)
    im = Image.open(io.BytesIO(out))
    assert im.info["icc_profile"] == profile()
    np.testing.assert_array_equal(_decode(out), _decode(src))
    assert _scan(out) == _scan(src)                      # entropy-coded data untouched
    assert out[:2] == b"\xff\xd8"


def test_inject_jpeg_icc_idempotent_and_replaces():
    src = _jpeg(icc=srgb_icc(), exif=True)
    once = inject_jpeg_icc(src, PreviewColorSpace.ADOBE_RGB)
    twice = inject_jpeg_icc(once, PreviewColorSpace.ADOBE_RGB)
    assert once == twice
    assert once.count(b"ICC_PROFILE\0") == 1
    im = Image.open(io.BytesIO(once))
    assert im.info["icc_profile"] == adobe_rgb_icc()
    assert im.getexif()[0x0112] == 6                     # EXIF kept
    back = inject_jpeg_icc(once, "srgb")
    assert Image.open(io.BytesIO(back)).info["icc_profile"] == srgb_icc()
    np.testing.assert_array_equal(_decode(back), _decode(src))


def test_inject_jpeg_icc_rejects_non_jpeg():
    with pytest.raises(ValueError):
        inject_jpeg_icc(b"\x89PNG\r\n\x1a\n", PreviewColorSpace.SRGB)


# ---------------------------------------------------------------------------
# colorspace
# ---------------------------------------------------------------------------

def _tiff(entries_by_ifd: list[list[tuple[int, int, int, bytes]]], e: str = "<") -> bytes:
    """Chain of IFDs, written back to back. Entries are (tag, type, count, 4-byte value); a
    value of b'@N' is replaced by the offset of IFD N (for EXIF / Interop pointers)."""
    offs, pos = [], 8
    for ents in entries_by_ifd:
        offs.append(pos)
        pos += 2 + 12 * len(ents) + 4
    out = (b"II*\0" if e == "<" else b"MM\0*") + struct.pack(e + "I", offs[0])
    for ents in entries_by_ifd:
        out += struct.pack(e + "H", len(ents))
        for tag, typ, cnt, val in ents:
            if val.startswith(b"@"):
                val = struct.pack(e + "I", offs[int(val[1:])])
            out += struct.pack(e + "HHI", tag, typ, cnt) + val
        out += struct.pack(e + "I", 0)
    return out


def _short(v: int, e: str = "<") -> bytes:
    return struct.pack(e + "H", v) + b"\0\0"


def _arw_header(colorspace: int, interop: bytes, e: str = "<") -> bytes:
    return _tiff([
        [(0x8769, 4, 1, b"@1")],
        [(0xA001, 3, 1, _short(colorspace, e)), (0xA005, 4, 1, b"@2")],
        [(0x0001, 2, 4, interop)],
    ], e)


@pytest.mark.parametrize("name, data, want, tools_want", [
    ("a.ARW", _arw_header(0xFFFF, b"R03\0"), PreviewColorSpace.ADOBE_RGB, "AdobeRGB"),
    ("b.arw", _arw_header(0xFFFF, b"R03\0", ">"), PreviewColorSpace.ADOBE_RGB, "AdobeRGB"),
    ("c.ARW", _arw_header(1, b"R98\0"), PreviewColorSpace.SRGB, "sRGB"),
    ("d.ARW", _arw_header(0xFFFF, b"R98\0"), PreviewColorSpace.SRGB, "unknown"),
    ("e.DNG", _tiff([[(0xC71A, 3, 1, _short(2))]]), PreviewColorSpace.SRGB, "sRGB"),
    ("f.dng", _tiff([[(0xC71A, 3, 1, _short(3))]]), PreviewColorSpace.ADOBE_RGB, "AdobeRGB"),
    ("g.dng", _tiff([[(0xC71A, 3, 1, _short(4))]]), PreviewColorSpace.SRGB, "ProPhoto"),
    ("h.ARW", b"not a tiff at all", PreviewColorSpace.SRGB, "unknown"),
])
def test_detect_raw_colorspace(tmp_path, name, data, want, tools_want):
    p = tmp_path / name
    p.write_bytes(data)
    assert detect_raw_colorspace(p) is want
    assert tools_rs.preview_colorspace(str(p)) == tools_want


def test_detect_raw_colorspace_missing_file(tmp_path):
    assert detect_raw_colorspace(tmp_path / "nope.ARW") is PreviewColorSpace.SRGB


def test_detect_raw_colorspace_real_files():
    """Optional parity on the real library (read-only); skipped when the corpus is absent."""
    root = Path(r"D:\Pictures\DSLRs\2025")
    if not root.is_dir():
        pytest.skip("corpus not mounted")
    files = []
    for shoot in sorted(root.iterdir())[:6]:
        if shoot.is_dir():
            files += sorted(f for f in shoot.iterdir() if f.suffix.lower() in (".arw", ".dng"))[:2]
    if not files:
        pytest.skip("no RAW files found")
    for f in files:
        want = PreviewColorSpace.ADOBE_RGB if tools_rs.preview_colorspace(str(f)) == "AdobeRGB" \
            else PreviewColorSpace.SRGB
        assert detect_raw_colorspace(f) is want, f


def test_adobergb_to_srgb_parity_with_tools():
    rng = np.random.default_rng(3)
    bgr = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[:, None, None], 3, axis=2)
    for img in (bgr, ramp):
        ref = tools_rs.adobergb_to_srgb(img)
        np.testing.assert_array_equal(adobergb_to_srgb_bgr(img), ref)
        np.testing.assert_array_equal(adobergb_to_srgb_rgb(img[..., ::-1]), ref[..., ::-1])
    out = adobergb_to_srgb_bgr(bgr)
    assert out.dtype == np.uint8 and out.shape == bgr.shape and out.flags["C_CONTIGUOUS"]


def test_adobergb_to_srgb_neutrals_and_gamut():
    grey = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    np.testing.assert_array_equal(adobergb_to_srgb_rgb(grey), grey)     # shared D65 white
    green = adobergb_to_srgb_rgb(np.array([[[0, 255, 0]]], dtype=np.uint8))[0, 0]
    assert green[1] == 255 and green[0] == 0                  # Adobe green clips outside sRGB
