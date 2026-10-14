# -*- coding: utf-8 -*-
"""Minimal ICC v2 matrix/TRC display profiles, built from published primaries.

Windows ships no usable Adobe RGB profile on this machine (spool\\drivers\\color\\AdobeRGB is a
0-byte placeholder), and Pillow's ImageCms can only create sRGB/LAB/XYZ profiles. An RGB working
space profile is just three colorant XYZs (adapted to the D50 PCS), a white point and a tone
curve, so it is written here directly.

adobe_rgb_icc()  Adobe RGB (1998): D65 white, gamma 563/256
srgb_icc()       sRGB IEC61966-2.1 via Pillow/LittleCMS (for tagging JPEGs)
"""
from __future__ import annotations

import struct

# Bradford-adapted (D65 -> D50) colorant XYZ, as used in ICC matrix/TRC profiles
# (Lindbloom, "RGB Working Space Information", Adobe RGB (1998), Bradford D50)
_ADOBE_D50 = ((0.6097559, 0.3111242, 0.0194811),   # red   X, Y, Z
              (0.2052401, 0.6256560, 0.0608902),   # green
              (0.1492240, 0.0632197, 0.7448387))   # blue
_D50 = (0.9642, 1.0, 0.8249)


def _s15f16(v):
    return struct.pack(">i", int(round(v * 65536)))


def _xyz_tag(x, y, z):
    return b"XYZ " + b"\0" * 4 + _s15f16(x) + _s15f16(y) + _s15f16(z)


def _curv_gamma(g):
    return b"curv" + b"\0" * 4 + struct.pack(">I", 1) + struct.pack(">H", int(round(g * 256)))


def _desc(text):
    a = text.encode("ascii") + b"\0"
    body = b"desc" + b"\0" * 4 + struct.pack(">I", len(a)) + a
    body += struct.pack(">II", 0, 0) + struct.pack(">HB", 0, 0) + b"\0" * 67     # unicode + scriptcode
    return body


def _text(t):
    return b"text" + b"\0" * 4 + t.encode("ascii") + b"\0"


def _pad4(b):
    return b + b"\0" * ((4 - len(b) % 4) % 4)


def _profile(name, colorants, gamma):
    tags = [(b"desc", _desc(name)), (b"cprt", _text("No copyright, use freely")),
            (b"wtpt", _xyz_tag(*_D50)),
            (b"rXYZ", _xyz_tag(*colorants[0])), (b"gXYZ", _xyz_tag(*colorants[1])),
            (b"bXYZ", _xyz_tag(*colorants[2]))]
    trc = _curv_gamma(gamma)
    tags += [(b"rTRC", trc), (b"gTRC", trc), (b"bTRC", trc)]
    n = len(tags)
    off = 128 + 4 + 12 * n
    table, data, placed = b"", b"", {}
    for sig, body in tags:
        if body in placed:                        # rTRC/gTRC/bTRC share one curve
            o, ln = placed[body]
        else:
            o, ln = off + len(data), len(body)
            placed[body] = (o, ln)
            data += _pad4(body)
        table += sig + struct.pack(">II", o, ln)
    size = off + len(data)
    hdr = struct.pack(">I", size) + b"lcms" + bytes([2, 0x10, 0, 0]) + b"mntr" + b"RGB " + b"XYZ "
    hdr += b"\0" * 12 + b"acsp" + b"MSFT" + b"\0" * 4 + b"\0" * 4 + b"\0" * 4 + b"\0" * 8
    hdr += struct.pack(">I", 0) + _s15f16(_D50[0]) + _s15f16(_D50[1]) + _s15f16(_D50[2])
    hdr += b"\0" * 4 + b"\0" * 16 + b"\0" * 28
    assert len(hdr) == 128, len(hdr)
    return hdr + struct.pack(">I", n) + table + data


_CACHE = {}


def adobe_rgb_icc() -> bytes:
    if "adobe" not in _CACHE:
        _CACHE["adobe"] = _profile("Adobe RGB (1998) compatible", _ADOBE_D50, 563 / 256)
    return _CACHE["adobe"]


def srgb_icc() -> bytes:
    if "srgb" not in _CACHE:
        from PIL import ImageCms
        _CACHE["srgb"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    return _CACHE["srgb"]
