"""Embedded-preview colour space detection and Adobe RGB -> sRGB conversion.

The embedded JPEGs carry NO ICC profile and no EXIF colour-space tag; the RAW's own TIFF header
says what they are. Measured on this library: Lightroom DNG previews are sRGB
(DNG PreviewColorSpace = 2, 28 shoots); the A7R3 ARWs of 2025 are Adobe RGB (EXIF ColorSpace =
uncalibrated + Interop "R03", 9 of 10 shoots). Shown or scored as if sRGB, Adobe RGB previews
look desaturated and do not match rawpy's sRGB decodes. Ported from tools/rawscreener.py."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .types import PreviewColorSpace

_TAG_INTEROP_INDEX = 0x0001
_TAG_EXIF_COLORSPACE = 0xA001
_TAG_DNG_PREVIEW_CS = 0xC71A


def _tiff_tags(buf: bytes) -> dict[int, int | str]:
    """First occurrence of every tag in IFD0, its chain, EXIF, Interop and DNG SubIFDs."""
    if buf[:2] == b"II":
        e = "<"
    elif buf[:2] == b"MM":
        e = ">"
    else:
        return {}
    if len(buf) < 8:
        return {}
    out: dict[int, int | str] = {}
    seen: set[int] = set()

    def ifd(off: int, depth: int = 0) -> None:
        if off in seen or off <= 0 or off + 2 > len(buf) or depth > 6:
            return
        seen.add(off)
        n = struct.unpack(e + "H", buf[off:off + 2])[0]
        for k in range(n):
            q = off + 2 + 12 * k
            if q + 12 > len(buf):
                return
            tag, typ, cnt = struct.unpack(e + "HHI", buf[q:q + 8])
            raw = buf[q + 8:q + 12]
            if typ == 3:
                val: int | str = struct.unpack(e + "H", raw[:2])[0]
            elif typ in (2, 7) and cnt <= 4:
                val = raw[:cnt].rstrip(b"\0").decode("latin1", "replace")
            else:
                val = struct.unpack(e + "I", raw)[0]
            out.setdefault(tag, val)
            if tag in (0x8769, 0xA005) and typ in (4, 13):            # EXIF, Interop
                ifd(int(val), depth + 1)
            elif tag == 0x14A and typ in (4, 13):                      # DNG SubIFDs
                if cnt == 1:
                    ifd(int(val), depth + 1)
                else:
                    for j in range(cnt):
                        p = int(val) + 4 * j
                        if p + 4 <= len(buf):
                            ifd(struct.unpack(e + "I", buf[p:p + 4])[0], depth + 1)
        nx = off + 2 + 12 * n
        if nx + 4 <= len(buf):
            ifd(struct.unpack(e + "I", buf[nx:nx + 4])[0], depth + 1)

    ifd(struct.unpack(e + "I", buf[4:8])[0])
    return out


def detect_raw_colorspace(path: Path, head_bytes: int = 262_144) -> PreviewColorSpace:
    """Colour space of the RAW's embedded preview, from the header only (the tag tables sit
    early: 0 diffs between 256 KB and 2.5 MB reads on 120 files). Only Adobe RGB is reported as
    such; sRGB, ProPhoto, unknown and unreadable files all map to SRGB, i.e. 'leave as is',
    which is what tools/rawscreener.py does with them."""
    path = Path(path)
    try:
        with open(path, "rb") as fh:
            t = _tiff_tags(fh.read(head_bytes))
    except OSError:
        return PreviewColorSpace.SRGB
    if path.suffix.lower() == ".dng":
        return PreviewColorSpace.ADOBE_RGB if t.get(_TAG_DNG_PREVIEW_CS) == 3 \
            else PreviewColorSpace.SRGB
    inter = t.get(_TAG_INTEROP_INDEX)
    if t.get(_TAG_EXIF_COLORSPACE) == 0xFFFF and isinstance(inter, str) and inter.startswith("R03"):
        return PreviewColorSpace.ADOBE_RGB
    return PreviewColorSpace.SRGB


# Adobe RGB (1998) -> sRGB, both D65: decode (gamma 563/256) -> linear -> XYZ -> linear sRGB
_A2X = np.array([[0.5767309, 0.1855540, 0.1881852],
                 [0.2973769, 0.6273491, 0.0752741],
                 [0.0270343, 0.0706872, 0.9911085]])
_X2S = np.array([[3.2404542, -1.5371385, -0.4985314],
                 [-0.9692660, 1.8760108, 0.0415560],
                 [0.0556434, -0.2040259, 1.0572252]])
_LUT = ((np.arange(256) / 255.0) ** (563.0 / 256.0)).astype(np.float32)
_M = (_X2S @ _A2X).astype(np.float32)


def adobergb_to_srgb_rgb(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB Adobe RGB -> uint8 RGB sRGB (out-of-gamut colours clipped)."""
    lin = np.clip(_LUT[rgb] @ _M.T, 0.0, 1.0)
    enc = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return (enc * 255.0 + 0.5).astype(np.uint8)


def adobergb_to_srgb_bgr(bgr: np.ndarray) -> np.ndarray:
    """uint8 BGR Adobe RGB -> uint8 BGR sRGB (cv2 channel order)."""
    return adobergb_to_srgb_rgb(bgr[..., ::-1])[..., ::-1].copy()
