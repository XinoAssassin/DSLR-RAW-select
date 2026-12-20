"""ICC profiles for display tagging and lossless injection into JPEG bytes.

Ported from tools/iccprofiles.py. Windows ships no usable Adobe RGB profile (the system one is a
0-byte placeholder) and Pillow's ImageCms can only create sRGB/LAB/XYZ, so the Adobe RGB (1998)
matrix/TRC profile is written here from published primaries, and so is Display P3 (the colour
space of the Ultra HDR export, imaging/hdr.py). The embedded RAW previews carry no ICC profile at
all; the server tags them on the way out without re-encoding pixels."""
from __future__ import annotations

import struct

from .types import PreviewColorSpace

# Bradford-adapted (D65 -> D50) colorant XYZ, as used in ICC matrix/TRC profiles
# (Lindbloom, "RGB Working Space Information", Adobe RGB (1998), Bradford D50)
_ADOBE_D50 = ((0.6097559, 0.3111242, 0.0194811),   # red   X, Y, Z
              (0.2052401, 0.6256560, 0.0608902),   # green
              (0.1492240, 0.0632197, 0.7448387))   # blue
# Display P3 (P3 primaries, D65 white, sRGB transfer), Bradford D50
_P3_D50 = ((0.515121, 0.241196, -0.001053),
           (0.291977, 0.692245, 0.041885),
           (0.157104, 0.066574, 0.784073))
_D50 = (0.9642, 1.0, 0.8249)


def _s15f16(v: float) -> bytes:
    return struct.pack(">i", int(round(v * 65536)))


def _xyz_tag(x: float, y: float, z: float) -> bytes:
    return b"XYZ " + b"\0" * 4 + _s15f16(x) + _s15f16(y) + _s15f16(z)


def _curv_gamma(g: float) -> bytes:
    return b"curv" + b"\0" * 4 + struct.pack(">I", 1) + struct.pack(">H", int(round(g * 256)))


def _curv_table(values: list[float]) -> bytes:
    """A sampled TRC: `values` in 0..1 at evenly spaced inputs 0..1."""
    lut = [min(max(int(round(v * 65535)), 0), 65535) for v in values]
    return (b"curv" + b"\0" * 4 + struct.pack(">I", len(lut))
            + struct.pack(f">{len(lut)}H", *lut))


def _srgb_eotf(x: float) -> float:
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def _desc(text: str) -> bytes:
    a = text.encode("ascii") + b"\0"
    body = b"desc" + b"\0" * 4 + struct.pack(">I", len(a)) + a
    body += struct.pack(">II", 0, 0) + struct.pack(">HB", 0, 0) + b"\0" * 67   # unicode, script
    return body


def _text(t: str) -> bytes:
    return b"text" + b"\0" * 4 + t.encode("ascii") + b"\0"


def _pad4(b: bytes) -> bytes:
    return b + b"\0" * ((4 - len(b) % 4) % 4)


def _profile(name: str, colorants, trc: bytes) -> bytes:
    tags = [(b"desc", _desc(name)), (b"cprt", _text("No copyright, use freely")),
            (b"wtpt", _xyz_tag(*_D50)),
            (b"rXYZ", _xyz_tag(*colorants[0])), (b"gXYZ", _xyz_tag(*colorants[1])),
            (b"bXYZ", _xyz_tag(*colorants[2]))]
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


_CACHE: dict[str, bytes] = {}


def adobe_rgb_icc() -> bytes:
    """Adobe RGB (1998): D65 white, gamma 563/256."""
    if "adobe" not in _CACHE:
        _CACHE["adobe"] = _profile("Adobe RGB (1998) compatible", _ADOBE_D50,
                                   _curv_gamma(563 / 256))
    return _CACHE["adobe"]


def display_p3_icc() -> bytes:
    """Display P3: P3 primaries, D65 white and the exact sRGB transfer curve as a 1024-entry
    table. ICC v2.1 like the Adobe RGB one, so every colour-managed reader accepts it."""
    if "display_p3" not in _CACHE:
        trc = _curv_table([_srgb_eotf(i / 1023) for i in range(1024)])
        _CACHE["display_p3"] = _profile("Display P3 compatible", _P3_D50, trc)
    return _CACHE["display_p3"]


def srgb_icc() -> bytes:
    """sRGB IEC61966-2.1 via Pillow/LittleCMS."""
    if "srgb" not in _CACHE:
        from PIL import ImageCms
        _CACHE["srgb"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    return _CACHE["srgb"]


def icc_for(colorspace: PreviewColorSpace) -> bytes:
    return adobe_rgb_icc() if PreviewColorSpace(colorspace) is PreviewColorSpace.ADOBE_RGB \
        else srgb_icc()


# ---------------------------------------------------------------------------
# JPEG APP2 ICC_PROFILE injection
# ---------------------------------------------------------------------------

_ICC_SIG = b"ICC_PROFILE\0"
_ICC_CHUNK = 65535 - 2 - len(_ICC_SIG) - 2      # segment length field, signature, seq/count


def _app2_icc_segments(icc: bytes) -> bytes:
    chunks = [icc[i:i + _ICC_CHUNK] for i in range(0, len(icc), _ICC_CHUNK)] or [b""]
    if len(chunks) > 255:
        raise ValueError(f"ICC profile too large for JPEG APP2: {len(icc)} bytes")
    out = []
    for i, c in enumerate(chunks, 1):
        body = _ICC_SIG + bytes([i, len(chunks)]) + c
        out.append(b"\xff\xe2" + struct.pack(">H", len(body) + 2) + body)
    return b"".join(out)


def _split_header(jpeg: bytes) -> tuple[list[tuple[int, bytes]], bytes]:
    """Marker segments between SOI and SOS as [(marker, full_segment_bytes)], plus the rest
    (from SOS on, entropy-coded data included) untouched."""
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG (no SOI marker)")
    segs: list[tuple[int, bytes]] = []
    i, n = 2, len(jpeg)
    while i < n:
        if jpeg[i] != 0xFF:
            raise ValueError(f"corrupt JPEG: expected marker at byte {i}")
        j = i
        while j < n and jpeg[j] == 0xFF:                 # fill bytes
            j += 1
        if j >= n:
            break
        marker = jpeg[j]
        if marker == 0xDA or marker == 0xD9:             # SOS / EOI: rest copied verbatim
            return segs, jpeg[i:]
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:     # standalone markers, no length
            segs.append((marker, jpeg[i:j + 1]))
            i = j + 1
            continue
        if j + 3 > n:
            raise ValueError("corrupt JPEG: truncated segment length")
        ln = struct.unpack(">H", jpeg[j + 1:j + 3])[0]
        end = j + 1 + ln
        if ln < 2 or end > n:
            raise ValueError("corrupt JPEG: bad segment length")
        segs.append((marker, jpeg[i:end]))
        i = end
    return segs, b""


def inject_jpeg_icc(jpeg_bytes: bytes, colorspace: PreviewColorSpace) -> bytes:
    """Tag a JPEG with the profile for `colorspace` without touching the compressed pixels;
    see inject_jpeg_icc_bytes."""
    return inject_jpeg_icc_bytes(jpeg_bytes, icc_for(colorspace))


def inject_jpeg_icc_bytes(jpeg_bytes: bytes, icc: bytes) -> bytes:
    """Tag a JPEG with the ICC profile `icc` without touching the compressed pixels.
    Any existing APP2 ICC_PROFILE segment is dropped first, so the call is idempotent. The new
    segment goes after the leading APP0 (JFIF) / APP1 (EXIF) segments, i.e. directly after SOI
    when there are none, keeping JFIF's 'APP0 first' rule intact."""
    segs, rest = _split_header(jpeg_bytes)
    segs = [(m, s) for m, s in segs if not (m == 0xE2 and s[4:4 + len(_ICC_SIG)] == _ICC_SIG)]
    k = 0
    while k < len(segs) and segs[k][0] in (0xE0, 0xE1):
        k += 1
    app2 = _app2_icc_segments(icc)
    return (b"\xff\xd8" + b"".join(s for _, s in segs[:k]) + app2
            + b"".join(s for _, s in segs[k:]) + rest)
