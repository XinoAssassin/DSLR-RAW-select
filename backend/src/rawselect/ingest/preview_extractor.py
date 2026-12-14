"""Extraction of the JPEG preview embedded in a RAW/DNG. No RAW decode.

The primary locator is LibRaw's extract_thumb(), which seeks to the preview through the TIFF
IFDs: 2-8 ms wherever the preview sits, including the 7952x5304 previews of recent Lightroom
DNGs and the Pentax K-50 DNG previews that end past 16 MB (docs/benchmarks.md §1.2, §1.4).

The fallback is the header byte scanner, ported from tools/rawscreener.py (extract_preview),
whose rules were each forced by a measured failure: explicit (w, h) order (120x160 EXIF
thumbnails won on portrait frames), every SOI opens its own candidate (a stray FFD8FF inside a
table swallowed the real preview), Lightroom DNG tile sets are not previews (181 of 13,075 DNGs
returned a 512x448 tile), and a candidate only counts once it actually decodes."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rawpy

from ..common.types import PreviewSourceKind

SOI = b"\xff\xd8\xff"
EOI = b"\xff\xd9"
# A7R3 previews sit at ~0.14 MB; LR DNG previews up to ~2.5 MB in.
HEAD_BYTES = 1_500_000
DNG_HEAD_BYTES = 2_500_000
# 34 of 5,530 ARW (0.6%) keep the preview past 1 MB -- they need a second, larger read.
ESCALATED_HEADS = (4_000_000, 16_000_000)
TILE_DIMS = (512, 448)          # LR DNG tile size: never a preview
TILE_REPEATS = 3                # a size occurring this often in one header is a tile set
_DNG_FULL_PREVIEW_W = 1000      # below this a DNG frame is its 512-px thumbnail: read further

_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB,
                          0xCD, 0xCE, 0xCF})

# Tone families: exposure is only compared within one (docs/architecture.md §5.2b).
TONE_CAMERA_ARW = "camera_arw"
TONE_LR_DNG = "lr_dng"
TONE_CAMERA_OTHER = "camera_other"
_SONY_RAW_EXTS = frozenset({"arw", "srf", "sr2"})
# makers whose cameras write DNG themselves; any other DNG is taken to be a Lightroom conversion
_NATIVE_DNG_MAKES = ("pentax", "ricoh", "leica", "hasselblad", "dji", "apple", "google",
                     "samsung", "sigma")


@dataclass(frozen=True, slots=True)
class ExtractedPreview:
    jpeg_bytes: bytes
    width: int
    height: int
    head_bytes_read: int
    source_kind: PreviewSourceKind


def _jpeg_size(buf: bytes) -> tuple[int, int] | None:
    """(width, height) from the first SOF marker, or None."""
    n = len(buf)
    if n < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return None
    i = 2
    while i + 9 < n:
        if buf[i] != 0xFF:
            return None
        m = buf[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m == 0xD9:
            return None
        if m in _SOF_MARKERS:
            h, w = struct.unpack(">HH", buf[i + 5:i + 9])
            return (w, h) if w and h else None
        if m == 0xDA:            # start of scan: SOF must have come first
            return None
        seglen = struct.unpack(">H", buf[i + 2:i + 4])[0]
        if seglen < 2:
            return None
        i += 2 + seglen
    return None


def _segments(head: bytes) -> list[bytes]:
    """Every SOI..first-following-EOI span, in byte order. Each SOI starts its own candidate."""
    out: list[bytes] = []
    i = head.find(SOI)
    while i != -1:
        j = head.find(EOI, i + 3)
        if j == -1:
            break
        out.append(head[i:j + 2])
        i = head.find(SOI, i + 3)
    return out


def _decode_checked(seg: bytes, dims: tuple[int, int]) -> np.ndarray | None:
    """Decoded BGR image when cv2 decodes the segment to exactly the size its SOF announces,
    else None. The preview carries no orientation of its own; the flag keeps cv2 from applying
    a stray EXIF one."""
    w, h = dims
    if w < 16 or h < 16 or w > 12000 or h > 12000:
        return None
    try:
        img = cv2.imdecode(np.frombuffer(seg, np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error:
        return None
    return img if img is not None and img.shape[1] == w and img.shape[0] == h else None


def _decodes(seg: bytes, dims: tuple[int, int]) -> bool:
    return _decode_checked(seg, dims) is not None


def _best_candidate(buf: bytes, min_w: int) -> tuple[bytes, tuple[int, int], np.ndarray] | None:
    """Largest decodable embedded JPEG at least min_w wide that is not a tile."""
    segs = _segments(buf)
    sizes = [_jpeg_size(s) for s in segs]
    tiles = {d for d in sizes if d and sizes.count(d) >= TILE_REPEATS}
    tiles.add(TILE_DIMS)
    for seg, d in sorted(zip(segs, sizes, strict=True), key=lambda t: len(t[0]), reverse=True):
        if not d or d[0] < min_w or d in tiles:
            continue
        img = _decode_checked(seg, d)
        if img is not None:
            return seg, d, img
    return None


def _strip_leading_exif(data: bytes) -> bytes:
    """LibRaw prepends a synthetic 1,384-byte Exif APP1 to a thumbnail that carries none.
    Dropping a leading Exif segment gives back the stream as it sits in the file -- the bytes
    the head scanner returns, so content-addressed cache keys do not depend on the locator --
    and leaves no EXIF orientation for a browser to apply on top of the RAW's own flip."""
    if len(data) > 10 and data[:4] == b"\xff\xd8\xff\xe1" and data[6:10] == b"Exif":
        end = 4 + struct.unpack(">H", data[4:6])[0]
        if data[end:end + 1] == b"\xff":
            return b"\xff\xd8" + data[end:]
    return data


def _libraw_thumb(path: Path, min_w: int) -> tuple[bytes, tuple[int, int], np.ndarray] | None:
    """The JPEG thumbnail LibRaw locates through the IFDs, when it is usable."""
    try:
        with rawpy.imread(str(path)) as raw:
            thumb = raw.extract_thumb()
    except Exception:       # not a RAW LibRaw knows, no thumbnail, unreadable: the scanner decides
        return None
    if thumb.format != rawpy.ThumbFormat.JPEG:
        return None
    data = _strip_leading_exif(bytes(thumb.data))
    dims = _jpeg_size(data)
    if not dims or dims[0] < min_w or dims == TILE_DIMS:
        return None
    img = _decode_checked(data, dims)
    if img is None:
        return None
    return data, dims, img


def _scan_head(path: Path, min_w: int, is_dng: bool,
               kind: PreviewSourceKind) -> tuple[ExtractedPreview, np.ndarray] | None:
    first = DNG_HEAD_BYTES if is_dng else HEAD_BYTES
    heads = (first, *[h for h in ESCALATED_HEADS if h > first])
    fallback: tuple[ExtractedPreview, np.ndarray] | None = None
    buf = b""
    with open(path, "rb") as fh:
        for hi, head in enumerate(heads):
            buf += fh.read(head - len(buf))
            best = _best_candidate(buf, min_w)
            if best is not None:
                seg, (w, h), img = best
                got = (ExtractedPreview(seg, w, h, len(buf), kind), img)
                if w >= _DNG_FULL_PREVIEW_W or hi == len(heads) - 1 or not is_dng:
                    return got
                fallback = fallback or got
            if len(buf) < head:      # whole file read
                break
    return fallback


def extract_embedded_preview_decoded(
    path: Path, min_w: int = 320, *, prefer_libraw_thumb: bool = True,
) -> tuple[ExtractedPreview, np.ndarray] | None:
    """Like extract_embedded_preview(), but also returns the BGR image already decoded during
    validation so ingest does not re-decode a 42 MP Lightroom DNG preview multiple times."""
    path = Path(path)
    is_dng = path.suffix.lower() == ".dng"
    kind = PreviewSourceKind.DNG_EMBEDDED if is_dng else PreviewSourceKind.RAW_NATIVE
    if prefer_libraw_thumb:
        located = _libraw_thumb(path, min_w)
        if located is not None:
            data, (w, h), img = located
            found = (ExtractedPreview(data, w, h, 0, kind), img)
            if not is_dng or w >= _DNG_FULL_PREVIEW_W:
                return found
            scanned = _scan_head(path, min_w, is_dng, kind)
            return scanned if scanned is not None and scanned[0].width > w else found
    return _scan_head(path, min_w, is_dng, kind)


def extract_embedded_preview(path: Path, min_w: int = 320, *,
                             prefer_libraw_thumb: bool = True) -> ExtractedPreview | None:
    """Largest decodable embedded JPEG at least `min_w` wide.

    With `prefer_libraw_thumb` LibRaw's extract_thumb() is asked first (head_bytes_read is then
    0). When LibRaw cannot open the file or its thumbnail is a bitmap, a tile, too narrow or
    does not decode, the file head is scanned instead: 1.5 MB (2.5 MB for .dng), then 4 MB and
    16 MB for the few files that keep it deeper.

    Returns None when neither finds a usable preview; the caller then renders one from the
    half-size decode. For a DNG a frame under 1000 px wide is only returned when nothing wider
    was found, so check `width` before treating it as a full preview."""
    got = extract_embedded_preview_decoded(path, min_w=min_w,
                                           prefer_libraw_thumb=prefer_libraw_thumb)
    return got[0] if got is not None else None


def classify_tone_family(ext: str, camera_make: str | None = None,
                         is_lr_dng: bool | None = None) -> str:
    """'camera_arw', 'lr_dng' or 'camera_other': whose tone curve rendered the embedded preview.

    `ext` is the extension of the file the preview came from, with or without the dot. A DNG
    is a Lightroom conversion unless `is_lr_dng` says otherwise or, when that is unknown, its
    camera make is one that writes DNG natively (Pentax, Leica, ...)."""
    ext = ext.lower().lstrip(".")
    if ext == "dng":
        if is_lr_dng is None:
            make = (camera_make or "").strip().lower()
            is_lr_dng = not make.startswith(_NATIVE_DNG_MAKES)
        return TONE_LR_DNG if is_lr_dng else TONE_CAMERA_OTHER
    return TONE_CAMERA_ARW if ext in _SONY_RAW_EXTS else TONE_CAMERA_OTHER
