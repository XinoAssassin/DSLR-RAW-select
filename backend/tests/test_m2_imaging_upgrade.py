"""Wave M2-1A: migration 0002, the extract_thumb() preview locator, the linear-DNG-safe half
decode and the three-track cache builder (docs/architecture.md §5.2b).

Synthetic by default. The tests marked `real` read actual RAW files from the NAS (P:\\DSLR) or
the local test corpus and are skipped when those are not reachable."""
from __future__ import annotations

import io
import os
import re
import uuid
from pathlib import Path

import cv2
import numpy as np
import psycopg
import pytest
import rawpy
from PIL import Image

from rawselect.common import (
    PreviewColorSpace,
    PreviewSourceKind,
    adobergb_to_srgb_bgr,
    inject_jpeg_icc,
    srgb_icc,
)
from rawselect.db import SCHEMA_DIR, apply_migrations, discover_migrations
from rawselect.imaging import (
    DIAG_LIBRAW_HALF,
    DIAG_LINEAR_DNG_SCALED_HALF,
    DISPLAY_MAX_LONG_SIDE,
    MODEL_MIN_EMBEDDED_LONG_SIDE,
    DecodedHalf,
    RawCorruptError,
    RawDecodeError,
    RawUnsupportedError,
    build_model_preview_from_embedded,
    build_three_tier_previews,
    decode_raw_half,
    render_preview_from_half,
)
from rawselect.imaging import raw_decoder as raw_decoder_mod
from rawselect.ingest import (
    TONE_CAMERA_ARW,
    TONE_CAMERA_OTHER,
    TONE_LR_DNG,
    classify_tone_family,
    extract_embedded_preview,
    extract_embedded_preview_decoded,
)

KEY_RE = r"^[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{64}%s$"


def _picture(w: int, h: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / w * 255, yy / h * 255, (xx + yy) / (w + h) * 255], axis=-1)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _jpeg(w: int, h: int, seed: int = 0, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", _picture(w, h, seed), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def _touch(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _dims(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def _icc(path: Path) -> bytes | None:
    with Image.open(path) as im:
        return im.info.get("icc_profile")


def _libraw_exif(jpeg: bytes) -> bytes:
    """What LibRaw's extract_thumb() hands back: a synthetic Exif APP1 after the SOI."""
    body = b"Exif\0\0II*\0" + b"\0" * 1372
    return jpeg[:2] + b"\xff\xe1" + (len(body) + 2).to_bytes(2, "big") + body + jpeg[2:]


# ---------------------------------------------------------------------------
# 0002_three_track_sources.sql
# ---------------------------------------------------------------------------

SQL_0002 = SCHEMA_DIR / "0002_three_track_sources.sql"


def _sql_code() -> str:
    """The migration without its comments."""
    return re.sub(r"--[^\n]*", "", SQL_0002.read_text(encoding="utf-8"))


def _check_values(sql: str, column: str) -> set[str]:
    m = re.search(rf"CHECK \({column} IN \(([^)]*)\)\)", sql)
    assert m, f"no CHECK on {column}"
    return set(re.findall(r"'([a-z_]+)'", m.group(1)))


def test_migrations_discovered_in_order():
    found = discover_migrations()
    assert [v for v, _ in found][:2] == ["0001_init", "0002_three_track_sources"]
    assert found[1][1] == SQL_0002


def test_0002_is_transaction_safe_and_adds_the_columns():
    sql = _sql_code()
    assert not re.search(r"\b(BEGIN|COMMIT|ROLLBACK|CONCURRENTLY)\b", sql, re.I)
    flat = " ".join(sql.split())
    for col, decl in {
        "model_preview_key": "TEXT", "display_source_kind": "TEXT", "model_source_kind": "TEXT",
        "diagnostic_source_kind": "TEXT", "tone_family": "TEXT",
        "preview_pipeline_ver": "SMALLINT NOT NULL DEFAULT 1",
        "raw_health": "TEXT NOT NULL DEFAULT 'ok'",
    }.items():
        assert f"ADD COLUMN {col} {decl}" in flat, col
    # old rows stay pipeline 1, every row written from now on is pipeline 2
    assert "ALTER COLUMN preview_pipeline_ver SET DEFAULT 2" in flat
    assert "ADD COLUMN mode TEXT NOT NULL DEFAULT 'cull'" in flat
    assert re.search(r"CREATE TABLE IF NOT EXISTS shoot_opts \( shoot TEXT NOT NULL, "
                     r"k TEXT NOT NULL, v TEXT NOT NULL, PRIMARY KEY \(shoot, k\) \);", flat)


def test_0002_check_values_match_the_code():
    sql = " ".join(_sql_code().split())
    kinds = {k.value for k in PreviewSourceKind}
    assert _check_values(sql, "display_source_kind") == kinds
    assert _check_values(sql, "model_source_kind") == kinds
    assert _check_values(sql, "diagnostic_source_kind") == {
        DIAG_LIBRAW_HALF, DIAG_LINEAR_DNG_SCALED_HALF, "skipped_unsupported", "corrupt_raw"}
    assert _check_values(sql, "tone_family") == {TONE_CAMERA_ARW, TONE_LR_DNG, TONE_CAMERA_OTHER}
    assert _check_values(sql, "raw_health") == {"ok", "corrupt_raw", "unsupported_raw"}
    assert _check_values(sql, "mode") == {"cull", "ingest_only"}


LIVE_DB_URL = os.environ.get("RAWSELECT_TEST_DB_URL")


@pytest.mark.skipif(not LIVE_DB_URL, reason="set RAWSELECT_TEST_DB_URL to a scratch database")
def test_0002_applies_on_postgres_and_enforces_its_checks(tmp_path: Path):
    only_0001 = tmp_path / "schema"
    only_0001.mkdir()
    (only_0001 / "0001_init.sql").write_text(
        (SCHEMA_DIR / "0001_init.sql").read_text(encoding="utf-8"), encoding="utf-8")
    schema = f"rawselect_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(LIVE_DB_URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        conn.execute(f'SET search_path TO "{schema}", public')
        try:
            # a row that exists before 0002 keeps pipeline 1
            apply_migrations(conn, only_0001)
            conn.execute("INSERT INTO photos (shoot, rel_dir, stem) VALUES ('s', 'd', 'old')")
            assert "0002_three_track_sources" in apply_migrations(conn)
            conn.execute("INSERT INTO photos (shoot, rel_dir, stem) VALUES ('s', 'd', 'new')")
            rows = dict(conn.execute(
                "SELECT stem, preview_pipeline_ver FROM photos").fetchall())
            assert rows == {"old": 1, "new": 2}
            assert conn.execute("SELECT DISTINCT raw_health FROM photos").fetchall() == [("ok",)]
            with pytest.raises(psycopg.errors.CheckViolation):
                conn.execute("UPDATE photos SET tone_family = 'jpeg' WHERE stem = 'new'")
            with pytest.raises(psycopg.errors.CheckViolation):
                conn.execute("INSERT INTO jobs (id, job_type, mode) VALUES (%s, 'scan', 'x')",
                             (uuid.uuid4(),))
            conn.execute("INSERT INTO shoot_opts VALUES ('s', 'ignore_eyes', 'true')")
        finally:
            conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


# ---------------------------------------------------------------------------
# extract_embedded_preview: LibRaw locator and byte-scanner fallback
# ---------------------------------------------------------------------------

class _FakeThumb:
    def __init__(self, data: bytes, fmt=rawpy.ThumbFormat.JPEG):
        self.data, self.format = data, fmt


class _FakeRaw:
    def __init__(self, thumb):
        self._thumb = thumb

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_thumb(self):
        if isinstance(self._thumb, Exception):
            raise self._thumb
        return self._thumb


@pytest.fixture
def fake_libraw(monkeypatch: pytest.MonkeyPatch):
    """Make rawpy.imread return a raw whose extract_thumb() gives `state['thumb']`."""
    state: dict = {"thumb": None, "paths": []}

    def imread(path):
        state["paths"].append(path)
        return _FakeRaw(state["thumb"])

    monkeypatch.setattr(rawpy, "imread", imread)
    return state


def test_preview_synthetic_files_fall_back_to_the_scanner(tmp_path: Path):
    """Real LibRaw cannot open the synthetic files, so both locators agree."""
    preview = _jpeg(1616, 1080, seed=1, quality=70)
    path = _touch(tmp_path / "_NJS0001.ARW", b"II*\0" + _jpeg(160, 120) + preview + b"\0" * 99)
    got = extract_embedded_preview(path)
    assert got == extract_embedded_preview(path, prefer_libraw_thumb=False)
    assert got.jpeg_bytes == preview and got.head_bytes_read == path.stat().st_size


def test_preview_libraw_thumb_wins_and_loses_its_synthetic_exif(tmp_path: Path, fake_libraw):
    big = _jpeg(2400, 1600, seed=2, quality=60)
    path = _touch(tmp_path / "_NJS0002.dng", b"II*\0" + _jpeg(1024, 683, seed=3) + b"\0" * 64)
    fake_libraw["thumb"] = _FakeThumb(_libraw_exif(big))
    got = extract_embedded_preview(path)
    assert fake_libraw["paths"] == [str(path)]
    assert (got.width, got.height, got.head_bytes_read) == (2400, 1600, 0)
    assert got.jpeg_bytes == big                     # the file's own stream, Exif dropped
    assert got.source_kind is PreviewSourceKind.DNG_EMBEDDED


@pytest.mark.parametrize("thumb", [
    _FakeThumb(_jpeg(64, 48), rawpy.ThumbFormat.BITMAP),            # bitmap
    _FakeThumb(_jpeg(160, 120)),                                    # narrower than min_w
    _FakeThumb(_jpeg(512, 448)),                                    # LR DNG tile
    _FakeThumb(b"\xff\xd8\xff\xc0" + b"\0" * 40),                   # does not decode
    rawpy.LibRawNoThumbnailError("no thumbnail"),
])
def test_preview_unusable_libraw_thumb_falls_back(tmp_path: Path, fake_libraw, thumb):
    preview = _jpeg(1616, 1080, seed=4, quality=70)
    path = _touch(tmp_path / "_NJS0003.ARW", b"II*\0" + preview + b"\0" * 64)
    fake_libraw["thumb"] = thumb
    got = extract_embedded_preview(path)
    assert got.jpeg_bytes == preview and got.head_bytes_read == path.stat().st_size


def test_preview_small_libraw_dng_thumb_yields_to_a_wider_scanned_one(tmp_path: Path,
                                                                     fake_libraw):
    small, full = _jpeg(640, 427, seed=5), _jpeg(1024, 683, seed=6)
    fake_libraw["thumb"] = _FakeThumb(small)
    wide = _touch(tmp_path / "wide.dng", b"II*\0" + full + b"\0" * 64)
    assert extract_embedded_preview(wide).jpeg_bytes == full
    narrow = _touch(tmp_path / "narrow.dng", b"II*\0" + b"\0" * 64)
    got = extract_embedded_preview(narrow)
    assert (got.jpeg_bytes, got.head_bytes_read) == (small, 0)


@pytest.mark.parametrize(("ext", "make", "is_lr", "want"), [
    ("ARW", "SONY", None, TONE_CAMERA_ARW),
    (".arw", None, None, TONE_CAMERA_ARW),
    ("dng", "SONY", None, TONE_LR_DNG),
    (".DNG", None, None, TONE_LR_DNG),
    ("dng", "PENTAX", None, TONE_CAMERA_OTHER),
    ("dng", "RICOH IMAGING COMPANY, LTD.", None, TONE_CAMERA_OTHER),
    ("dng", "PENTAX", True, TONE_LR_DNG),
    ("dng", "SONY", False, TONE_CAMERA_OTHER),
    ("NEF", "NIKON CORPORATION", None, TONE_CAMERA_OTHER),
    ("orf", "OLYMPUS", None, TONE_CAMERA_OTHER),
])
def test_classify_tone_family(ext, make, is_lr, want):
    assert classify_tone_family(ext, make, is_lr) == want


# real files ----------------------------------------------------------------

LR_DNG_FULL = Path(r"P:\DSLR\2024\2024-01-01\_NJS5646.dng")       # 7952x5304 at ~0.4 MB
PENTAX_DNG = Path(r"P:\DSLR\2016\2016-04-06\_NJS0264.DNG")        # 4928x3264 ending ~13 MB in
LR_DNG_SMALL = Path(r"D:\Pictures\DSLRs\2025\2025-05-09\_NJS1944.dng")   # 1024x683 only
A7R3_ARW = Path(r"D:\Pictures\DSLRs\2025\2025-05-01\_NJS0436.ARW")


def _need(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"{path} is not reachable")
    return path


@pytest.mark.parametrize(("path", "dims", "kind"), [
    (LR_DNG_FULL, (7952, 5304), PreviewSourceKind.DNG_EMBEDDED),
    (PENTAX_DNG, (4928, 3264), PreviewSourceKind.DNG_EMBEDDED),
    (LR_DNG_SMALL, (1024, 683), PreviewSourceKind.DNG_EMBEDDED),
    (A7R3_ARW, (1616, 1080), PreviewSourceKind.RAW_NATIVE),
], ids=["lr_dng_7952", "pentax_tail", "lr_dng_1024", "a7r3_arw"])
def test_real_preview_located_by_libraw(path, dims, kind):
    got = extract_embedded_preview(_need(path))
    assert (got.width, got.height) == dims and got.source_kind is kind
    assert got.head_bytes_read == 0
    scanned = extract_embedded_preview(path, prefer_libraw_thumb=False)
    if (scanned.width, scanned.height) == dims:
        assert got.jpeg_bytes == scanned.jpeg_bytes      # same stream, whichever locator
    else:
        assert dims == (7952, 5304) and scanned.width == 1024   # the scanner misses it


@pytest.mark.parametrize("path", [A7R3_ARW, LR_DNG_SMALL], ids=["arw", "dng"])
def test_real_half_decode_from_bytes_matches_the_path(path):
    data = _need(path).read_bytes()
    a, b = decode_raw_half(path), decode_raw_half(data)
    assert (a.width, a.height, a.raw_flip) == (b.width, b.height, b.raw_flip)
    assert np.array_equal(a.rgb, b.rgb)
    assert b.diagnostic_source == DIAG_LIBRAW_HALF
    assert max(b.width, b.height) * 2 <= max(b.sensor_width, b.sensor_height) + 2
    with pytest.raises(RawCorruptError):
        decode_raw_half(data[: len(data) // 2])


# ---------------------------------------------------------------------------
# decode_raw_half
# ---------------------------------------------------------------------------

def _fake_decoder(monkeypatch, *, out_hw, sensor_wh=(0, 0), flip=0, error=None) -> dict:
    seen: dict = {}

    class Sizes:
        width, height = sensor_wh

    Sizes.flip = flip

    class Raw:
        sizes = Sizes

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def postprocess(self, **kw):
            if error is not None:
                raise error
            seen["kw"] = kw
            return _picture(out_hw[1], out_hw[0])

    def imread(src):
        seen["src"] = src
        return Raw()

    monkeypatch.setattr(raw_decoder_mod.rawpy, "imread", imread)
    return seen


def test_decode_raw_half_accepts_bytes(monkeypatch):
    seen = _fake_decoder(monkeypatch, out_hw=(30, 20), sensor_wh=(40, 60))
    half = decode_raw_half(b"RAWBYTES")
    assert isinstance(seen["src"], io.BytesIO) and seen["src"].getvalue() == b"RAWBYTES"
    assert seen["kw"]["half_size"] is True
    assert (half.width, half.height) == (20, 30)
    assert (half.sensor_width, half.sensor_height) == (40, 60)
    assert half.diagnostic_source == DIAG_LIBRAW_HALF
    decode_raw_half(Path("x") / "a.ARW")
    assert seen["src"] == str(Path("x") / "a.ARW")


def test_decode_raw_half_scales_a_linear_dng_that_came_back_full_size(monkeypatch):
    _fake_decoder(monkeypatch, out_hw=(600, 400), sensor_wh=(400, 600))
    half = decode_raw_half(b"linear")
    assert (half.width, half.height) == (200, 300)
    assert half.rgb.shape == (300, 200, 3) and half.rgb.flags.c_contiguous
    assert half.diagnostic_source == DIAG_LINEAR_DNG_SCALED_HALF


def test_decode_raw_half_compares_against_the_upright_sensor(monkeypatch):
    # sensor 600x400 landscape, flip 6: LibRaw returns it upright 400x600 and full size
    _fake_decoder(monkeypatch, out_hw=(600, 400), sensor_wh=(600, 400), flip=6)
    half = decode_raw_half(b"linear")
    assert (half.width, half.height, half.raw_flip) == (200, 300, 6)
    assert (half.sensor_width, half.sensor_height) == (400, 600)
    assert half.diagnostic_source == DIAG_LINEAR_DNG_SCALED_HALF
    # a Bayer file really halved (with LibRaw's odd-row rounding) is left alone
    _fake_decoder(monkeypatch, out_hw=(301, 200), sensor_wh=(600, 401), flip=5)
    half = decode_raw_half(b"bayer")
    assert (half.width, half.height) == (200, 301)
    assert half.diagnostic_source == DIAG_LIBRAW_HALF


@pytest.mark.parametrize(("error", "expected"), [
    (rawpy.LibRawFileUnsupportedError("jxl"), RawUnsupportedError),
    (rawpy.LibRawNotImplementedError("dng 1.7"), RawUnsupportedError),
    (rawpy.LibRawIOError("eof"), RawCorruptError),
    (rawpy.LibRawDataError("bad data"), RawCorruptError),
    (OSError("disk"), RawCorruptError),
    (rawpy.LibRawTooBigError("huge"), RawDecodeError),
])
def test_decode_raw_half_classifies_failures(monkeypatch, error, expected):
    _fake_decoder(monkeypatch, out_hw=(30, 20), error=error)
    with pytest.raises(expected) as info:
        decode_raw_half(Path("x") / "_NJS0009.ARW")
    assert isinstance(info.value, RuntimeError) and info.value.__cause__ is error
    assert "_NJS0009.ARW" in str(info.value)
    if expected is RawDecodeError:
        assert not isinstance(info.value, RawCorruptError | RawUnsupportedError)


def test_decoded_half_new_fields_default():
    half = DecodedHalf(np.zeros((2, 2, 3), np.uint8), 2, 2, raw_flip=0)
    assert (half.sensor_width, half.sensor_height, half.diagnostic_source) == (
        0, 0, DIAG_LIBRAW_HALF)


def test_render_preview_from_half_long_side():
    _, w, h = render_preview_from_half(_picture(3000, 2000), long_side=2048)
    assert (w, h) == (2048, 1365)
    _, w, h = render_preview_from_half(_picture(3000, 2000), long_side=1616)
    assert (w, h) == (1616, 1077)


# ---------------------------------------------------------------------------
# cache_builder: display cap and the model track
# ---------------------------------------------------------------------------

def test_display_preview_is_capped_at_2048(tmp_path: Path):
    src = _jpeg(4000, 3000, seed=7)
    art = build_three_tier_previews(src, 0, PreviewColorSpace.SRGB,
                                    PreviewSourceKind.DNG_EMBEDDED, tmp_path / "t", tmp_path / "p")
    assert DISPLAY_MAX_LONG_SIDE == 2048
    assert (art.preview_width, art.preview_height) == (2048, 1536)
    orig = tmp_path / "p" / art.preview_orig_key
    assert _dims(orig) == (2048, 1536) and _icc(orig) == srgb_icc()
    assert orig.read_bytes() != inject_jpeg_icc(src, PreviewColorSpace.SRGB)
    assert max(_dims(tmp_path / "t" / art.thumb_key)) == 360

    rot = build_three_tier_previews(src, 6, PreviewColorSpace.ADOBE_RGB,
                                    PreviewSourceKind.RAW_NATIVE, tmp_path / "t", tmp_path / "p")
    assert (rot.preview_width, rot.preview_height) == (1536, 2048)
    assert _dims(tmp_path / "p" / rot.preview_srgb_key) == (1536, 2048)

    small = build_three_tier_previews(src, 0, PreviewColorSpace.SRGB,
                                      PreviewSourceKind.DNG_EMBEDDED, tmp_path / "t",
                                      tmp_path / "p", max_display_long_side=1000)
    assert (small.preview_width, small.preview_height) == (1000, 750)


def test_display_preview_within_the_cap_keeps_its_stream(tmp_path: Path):
    src = _jpeg(1616, 1080, seed=8)
    for cs in PreviewColorSpace:
        art = build_three_tier_previews(src, 0, cs, PreviewSourceKind.RAW_NATIVE,
                                        tmp_path / "t", tmp_path / "p")
        assert (art.preview_width, art.preview_height) == (1616, 1080)
        assert (tmp_path / "p" / art.preview_orig_key).read_bytes() == inject_jpeg_icc(src, cs)


def test_model_preview_from_embedded(tmp_path: Path):
    assert MODEL_MIN_EMBEDDED_LONG_SIDE == 640
    key = build_model_preview_from_embedded(_jpeg(1024, 683, seed=9), 0, PreviewColorSpace.SRGB,
                                            tmp_path)
    assert re.match(KEY_RE % "_msrgb.jpg", key)
    assert _dims(tmp_path / key) == (1024, 683) and _icc(tmp_path / key) == srgb_icc()

    key = build_model_preview_from_embedded(_jpeg(1600, 1200, seed=10), 6,
                                            PreviewColorSpace.ADOBE_RGB, tmp_path)
    assert _dims(tmp_path / key) == (768, 1024) and _icc(tmp_path / key) == srgb_icc()

    assert build_model_preview_from_embedded(_jpeg(640, 480), 0, PreviewColorSpace.SRGB,
                                             tmp_path) is not None
    before = sorted(tmp_path.rglob("*"))
    assert build_model_preview_from_embedded(_jpeg(320, 240), 0, PreviewColorSpace.SRGB,
                                             tmp_path) is None
    assert build_model_preview_from_embedded(_jpeg(639, 400), 6, PreviewColorSpace.SRGB,
                                             tmp_path) is None
    assert sorted(tmp_path.rglob("*")) == before
    with pytest.raises(ValueError):
        build_model_preview_from_embedded(b"junk", 0, PreviewColorSpace.SRGB, tmp_path)


def test_model_preview_converts_adobe_rgb_to_srgb(tmp_path: Path):
    flat = np.full((700, 700, 3), (60, 150, 90), np.uint8)       # BGR
    ok, buf = cv2.imencode(".jpg", flat, [cv2.IMWRITE_JPEG_QUALITY, 98])
    assert ok
    src = buf.tobytes()
    a = build_model_preview_from_embedded(src, 0, PreviewColorSpace.ADOBE_RGB, tmp_path)
    s = build_model_preview_from_embedded(src, 0, PreviewColorSpace.SRGB, tmp_path)
    decoded = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
    want_a = adobergb_to_srgb_bgr(decoded)[350, 350].astype(int)
    px_a = cv2.imread(str(tmp_path / a))[350, 350].astype(int)
    px_s = cv2.imread(str(tmp_path / s))[350, 350].astype(int)
    assert np.abs(px_a - want_a).max() <= 3
    assert np.abs(px_s - decoded[350, 350].astype(int)).max() <= 3
    assert np.abs(px_a - px_s).max() > 5


def test_decoded_preview_reuse_matches_single_pass_bit_for_bit(tmp_path: Path):
    """extract_embedded_preview_decoded + decoded_bgr= produces identical cache keys to
    re-decoding from JPEG bytes, while avoiding redundant full-res cv2.imdecode calls."""
    preview = _jpeg(3000, 2000, seed=11, quality=85)
    path = _touch(tmp_path / "_NJS0099.dng", b"II*\0" + preview + b"\0" * 64)
    got = extract_embedded_preview_decoded(path)
    assert got is not None
    meta, bgr = got
    assert meta == extract_embedded_preview(path)
    assert bgr.shape == (2000, 3000, 3)

    t1, p1 = tmp_path / "t1", tmp_path / "p1"
    t2, p2 = tmp_path / "t2", tmp_path / "p2"
    for flip, cs in ((0, PreviewColorSpace.SRGB), (6, PreviewColorSpace.ADOBE_RGB)):
        a = build_three_tier_previews(meta.jpeg_bytes, flip, cs, meta.source_kind, t1, p1)
        b = build_three_tier_previews(meta.jpeg_bytes, flip, cs, meta.source_kind, t2, p2,
                                      decoded_bgr=bgr)
        assert a == b
        ma = build_model_preview_from_embedded(meta.jpeg_bytes, flip, cs, p1)
        mb = build_model_preview_from_embedded(meta.jpeg_bytes, flip, cs, p2, decoded_bgr=bgr)
        assert ma == mb
