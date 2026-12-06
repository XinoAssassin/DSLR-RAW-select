"""Header-only extraction of the JPEG preview embedded in a RAW/DNG. No RAW decode.

Ported from tools/rawscreener.py (extract_preview), whose rules were each forced by a measured
failure: explicit (w, h) order (120x160 EXIF thumbnails won on portrait frames), every SOI opens
its own candidate (a stray FFD8FF inside a table swallowed the real preview), Lightroom DNG tile
sets are not previews (181 of 13,075 DNGs returned a 512x448 tile), and a candidate only counts
once it actually decodes."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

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


def _decodes(seg: bytes, dims: tuple[int, int]) -> bool:
    """True when cv2 decodes the segment to exactly the size its SOF announces. The preview
    carries no orientation of its own; the flag keeps cv2 from applying a stray EXIF one."""
    w, h = dims
    if w < 16 or h < 16 or w > 12000 or h > 12000:
        return False
    try:
        img = cv2.imdecode(np.frombuffer(seg, np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error:
        return False
    return img is not None and img.shape[1] == w and img.shape[0] == h


def _best_candidate(buf: bytes, min_w: int) -> tuple[bytes, tuple[int, int]] | None:
    """Largest decodable embedded JPEG at least min_w wide that is not a tile."""
    segs = _segments(buf)
    sizes = [_jpeg_size(s) for s in segs]
    tiles = {d for d in sizes if d and sizes.count(d) >= TILE_REPEATS}
    tiles.add(TILE_DIMS)
    for seg, d in sorted(zip(segs, sizes, strict=True), key=lambda t: len(t[0]), reverse=True):
        if not d or d[0] < min_w or d in tiles:
            continue
        if _decodes(seg, d):
            return seg, d
    return None


def extract_embedded_preview(path: Path, min_w: int = 320) -> ExtractedPreview | None:
    """Largest decodable embedded JPEG at least `min_w` wide, read from the file head only:
    1.5 MB (2.5 MB for .dng), then 4 MB and 16 MB for the few files that keep it deeper.

    Returns None when the head holds no usable preview; the caller then renders one from the
    half-size decode. For a DNG a frame under 1000 px wide is only returned after the largest
    read found nothing better, so check `width` before treating it as a full preview."""
    path = Path(path)
    is_dng = path.suffix.lower() == ".dng"
    kind = PreviewSourceKind.DNG_EMBEDDED if is_dng else PreviewSourceKind.RAW_NATIVE
    first = DNG_HEAD_BYTES if is_dng else HEAD_BYTES
    heads = (first, *[h for h in ESCALATED_HEADS if h > first])
    fallback: ExtractedPreview | None = None
    buf = b""
    with open(path, "rb") as fh:
        for hi, head in enumerate(heads):
            buf += fh.read(head - len(buf))
            best = _best_candidate(buf, min_w)
            if best is not None:
                seg, (w, h) = best
                got = ExtractedPreview(seg, w, h, len(buf), kind)
                if w >= _DNG_FULL_PREVIEW_W or hi == len(heads) - 1 or not is_dng:
                    return got
                fallback = fallback or got
            if len(buf) < head:      # whole file read
                break
    return fallback
