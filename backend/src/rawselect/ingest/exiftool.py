"""EXIF read straight from the RAW/DNG files (never from the Lightroom catalog).

ExifToolProcess keeps one `exiftool -stay_open True -@ -` child alive and talks to it over
pipes; ExifToolPool hands several of them to worker threads. Everything is requested with
`-json -n -a -G1`, so values arrive as machine-readable numbers/strings under group-qualified
keys ('ExifIFD:ExposureTime'), and duplicate tag names (three ImageWidths in an ARW) stay apart.

Dev machines without ExifTool fall back to extract_exif_fallback(): Pillow's TIFF/EXIF header
parser plus rawpy's container parse. It fills the same fields, minus maker-note extras."""
from __future__ import annotations

import collections
import contextlib
import json
import logging
import os
import queue
import re
import shutil
import struct
import subprocess
import threading
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..common.colorspace import detect_raw_colorspace
from ..common.orientation import exif_to_flip
from ..common.types import PreviewColorSpace

log = logging.getLogger(__name__)

# Tags requested from ExifTool; with -a -G1 each comes back once per group that holds it.
EXIFTOOL_TAGS = (
    "SubSecDateTimeOriginal", "DateTimeOriginal", "SubSecTimeOriginal", "OffsetTimeOriginal",
    "CreateDate",
    "Orientation", "ColorSpace", "InteropIndex", "PreviewColorSpace",
    "Make", "Model", "LensModel", "LensInfo",
    "FocalLength", "FocalLengthIn35mmFormat", "ExposureTime", "ShutterSpeedValue",
    "FNumber", "ApertureValue", "ISO", "ExposureCompensation",
    "ExposureProgram", "MeteringMode", "Flash", "WhiteBalance",
    "GPSLatitude", "GPSLatitudeRef", "GPSLongitude", "GPSLongitudeRef",
    "GPSAltitude", "GPSAltitudeRef",
    "ImageWidth", "ImageHeight", "ExifImageWidth", "ExifImageHeight",
    "FileType", "Software", "DNGVersion", "OriginalRawFileName",
    "FocusMode", "AFAreaMode", "FocusLocation",
    "AFImageWidth", "AFImageHeight", "AFAreaXPosition", "AFAreaYPosition",
    "AFAreaXPositions", "AFAreaYPositions", "AFPointsInFocus",
    "FocusPixel", "AFPointPosition", "AFPoint",
)
_BASE_ARGS = ("-json", "-n", "-a", "-G1", "-q", "-charset", "filename=utf8")


class ExifToolError(RuntimeError):
    """ExifTool could not be run, died twice in a row, timed out, or rejected a file."""


class ExifToolNotFound(ExifToolError):
    """No exiftool executable on this machine."""


@dataclass(slots=True)
class ExtractedExif:
    capture_time_iso: str | None = None
    capture_epoch: float | None = None
    orient_flip: int = 0                       # LibRaw convention: 0 / 3 / 5 / 6
    colorspace: PreviewColorSpace = PreviewColorSpace.SRGB   # of the embedded preview
    camera_make: str | None = None
    camera_model: str | None = None
    lens_model: str | None = None
    focal_length_mm: float | None = None
    focal_35mm: float | None = None
    shutter_s: float | None = None
    f_number: float | None = None
    iso: int | None = None
    exposure_bias: float | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None
    gps_alt: float | None = None
    raw_width: int | None = None
    raw_height: int | None = None
    raw_tags: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# tag parsing
# ---------------------------------------------------------------------------

def _index(tags: Mapping[str, Any]) -> dict[str, list[tuple[str, Any]]]:
    """'ExifIFD:ISO' -> {'ISO': [('ExifIFD', value)]}; bare keys get group ''."""
    out: dict[str, list[tuple[str, Any]]] = {}
    for key, val in tags.items():
        group, _, name = str(key).rpartition(":")
        out.setdefault(name, []).append((group, val))
    return out


def _pick(idx: dict[str, list[tuple[str, Any]]], name: str, *groups: str) -> Any:
    """Value of `name` from the first listed group that has it, else its first occurrence."""
    cands = idx.get(name, [])
    for g in groups:
        for grp, val in cands:
            if grp == g:
                return val
    return cands[0][1] if cands else None


def _to_float(v: Any) -> float | None:
    """Numbers, numeric strings and 'a/b' fractions ('1/250'); None for anything else."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int | float):
        out = float(v)
    else:
        s = str(v).strip()
        num, slash, den = s.partition("/")
        try:
            out = float(num) / float(den) if slash else float(num)
        except (ValueError, ZeroDivisionError):
            return None
    return out if out == out and abs(out) != float("inf") else None


def _to_int(v: Any) -> int | None:
    if isinstance(v, str):                     # 'ISO': "100 200" on some bodies
        v = v.split()[0] if v.split() else None
    f = _to_float(v)
    return int(round(f)) if f is not None else None


def _to_str(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _positive(v: float | None) -> float | None:
    return v if v is not None and v > 0 else None


_DT_RE = re.compile(r"^(\d{4})[:-](\d{2})[:-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})"
                    r"(?:\.(\d+))?\s*(Z|[+-]\d{2}:?\d{2})?$")


def _tz(offset: str | None) -> timezone | None:
    if not offset:
        return None
    s = offset.strip()
    if s == "Z":
        return UTC
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", s)
    if not m:
        return None
    delta = timedelta(hours=int(m[2]), minutes=int(m[3]))
    return timezone(-delta if m[1] == "-" else delta)


def parse_exif_datetime(value: Any, subsec: Any = None,
                        offset: Any = None) -> tuple[str | None, float | None]:
    """EXIF 'YYYY:MM:DD HH:MM:SS[.fff][+HH:MM]' -> (ISO 8601, epoch seconds).

    A value without a UTC offset stays naive in the ISO string and its epoch is computed as if
    it were UTC, so the number does not depend on the timezone of the machine doing the scan.
    Epochs of one camera are then mutually consistent, which is what burst grouping needs."""
    m = _DT_RE.match(str(value).strip()) if value is not None else None
    if not m:
        return None, None
    frac = m[7] if m[7] else (str(subsec).strip() if subsec is not None else "")
    micro = int((frac + "000000")[:6]) if frac.isdigit() else 0
    try:
        dt = datetime(int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]), int(m[6]), micro)
    except ValueError:                          # '0000:00:00 00:00:00' from a reset clock
        return None, None
    tz = _tz(m[8]) or _tz(_to_str(offset))
    if tz is not None:
        dt = dt.replace(tzinfo=tz)
        return dt.isoformat(), dt.timestamp()
    return dt.isoformat(), dt.replace(tzinfo=UTC).timestamp()


def _capture_time(idx: dict[str, list[tuple[str, Any]]]) -> tuple[str | None, float | None]:
    offset = _pick(idx, "OffsetTimeOriginal")
    for name, sub in (("SubSecDateTimeOriginal", None),
                      ("DateTimeOriginal", _pick(idx, "SubSecTimeOriginal")),
                      ("CreateDate", None)):
        iso, epoch = parse_exif_datetime(_pick(idx, name), sub, offset)
        if iso is not None:
            return iso, epoch
    return None, None


def capture_time_from_raw_tags(raw_tags: Mapping[str, Any] | None) -> str | None:
    """Recover the camera wall-clock ISO 8601 capture time from stored ExifTool raw_tags."""
    if not raw_tags or not isinstance(raw_tags, Mapping):
        return None
    return _capture_time(_index(raw_tags))[0]


def _gps(idx: dict[str, list[tuple[str, Any]]]) -> tuple[float | None, float | None,
                                                         float | None]:
    """Signed decimal degrees and metres. Composite:GPS* is already signed under -n; the raw
    GPS-group values are unsigned and take their sign from the Ref tags."""
    def signed(name: str, negative_refs: tuple[str, ...]) -> float | None:
        v = _to_float(_pick(idx, name, "Composite", "GPS"))
        ref = _to_str(_pick(idx, name + "Ref", "GPS"))
        if v is not None and v > 0 and ref and ref.upper().startswith(negative_refs):
            v = -v
        return v

    lat, lon = signed("GPSLatitude", ("S",)), signed("GPSLongitude", ("W",))
    if lat is None or lon is None or abs(lat) > 90 or abs(lon) > 180 or (lat == 0 and lon == 0):
        return None, None, None                 # 0,0 is what a receiver without a fix writes
    alt = _to_float(_pick(idx, "GPSAltitude", "Composite", "GPS"))
    if alt is not None and alt > 0 and _to_int(_pick(idx, "GPSAltitudeRef", "GPS")) == 1:
        alt = -alt
    return lat, lon, alt


def _raw_dims(idx: dict[str, list[tuple[str, Any]]]) -> tuple[int | None, int | None]:
    """The RAW IFD is the largest ImageWidth x ImageHeight pair in the file (the others are the
    preview and thumbnail IFDs); ExifImageWidth/Height is the fallback."""
    heights = {g: _to_int(v) for g, v in idx.get("ImageHeight", [])}
    best: tuple[int, int] | None = None
    for group, v in idx.get("ImageWidth", []):
        w, h = _to_int(v), heights.get(group)
        if w and h and (best is None or w * h > best[0] * best[1]):
            best = (w, h)
    if best is None:
        w, h = _to_int(_pick(idx, "ExifImageWidth")), _to_int(_pick(idx, "ExifImageHeight"))
        if w and h:
            best = (w, h)
    return best if best else (None, None)


def _colorspace(idx: dict[str, list[tuple[str, Any]]], is_dng: bool) -> PreviewColorSpace:
    """Same rule as common.colorspace.detect_raw_colorspace, on ExifTool's numeric values."""
    if is_dng:
        adobe = _to_int(_pick(idx, "PreviewColorSpace")) == 3
    else:
        inter = _to_str(_pick(idx, "InteropIndex", "InteropIFD")) or ""
        adobe = _to_int(_pick(idx, "ColorSpace", "ExifIFD")) == 0xFFFF and inter.startswith("R03")
    return PreviewColorSpace.ADOBE_RGB if adobe else PreviewColorSpace.SRGB


def parse_exiftool_json(tags: Mapping[str, Any], path: Path | None = None) -> ExtractedExif:
    """One object of `exiftool -json -n [-G1]` output -> ExtractedExif. Keys may be bare
    ('Orientation') or group-qualified ('IFD0:Orientation')."""
    idx = _index(tags)
    source = path if path is not None else _to_str(tags.get("SourceFile"))
    ext = Path(source).suffix.lower() if source else ""
    is_dng = ext == ".dng" or (_to_str(_pick(idx, "FileType", "File")) or "").upper() == "DNG"
    iso_time, epoch = _capture_time(idx)
    lat, lon, alt = _gps(idx)
    width, height = _raw_dims(idx)
    return ExtractedExif(
        capture_time_iso=iso_time,
        capture_epoch=epoch,
        orient_flip=exif_to_flip(_to_int(_pick(idx, "Orientation", "IFD0"))),
        colorspace=_colorspace(idx, is_dng),
        camera_make=_to_str(_pick(idx, "Make", "IFD0")),
        camera_model=_to_str(_pick(idx, "Model", "IFD0")),
        lens_model=_to_str(_pick(idx, "LensModel", "ExifIFD")),
        focal_length_mm=_positive(_to_float(_pick(idx, "FocalLength", "ExifIFD"))),
        focal_35mm=_positive(_to_float(_pick(idx, "FocalLengthIn35mmFormat", "ExifIFD"))),
        shutter_s=_positive(_to_float(_pick(idx, "ExposureTime", "ExifIFD"))
                            or _to_float(_pick(idx, "ShutterSpeedValue", "ExifIFD"))),
        f_number=_positive(_to_float(_pick(idx, "FNumber", "ExifIFD"))
                           or _to_float(_pick(idx, "ApertureValue", "ExifIFD"))),
        iso=_to_int(_pick(idx, "ISO", "ExifIFD")),
        exposure_bias=_to_float(_pick(idx, "ExposureCompensation", "ExifIFD")),
        gps_lat=lat, gps_lon=lon, gps_alt=alt,
        raw_width=width, raw_height=height,
        raw_tags={k: v for k, v in tags.items() if k != "SourceFile"},
    )


# ---------------------------------------------------------------------------
# fallback without ExifTool
# ---------------------------------------------------------------------------

_IFD0_TAGS = {0x010F: "Make", 0x0110: "Model", 0x0112: "Orientation", 0x0131: "Software"}
_EXIF_TAGS = {0x9003: "DateTimeOriginal", 0x9291: "SubSecTimeOriginal",
              0x9011: "OffsetTimeOriginal", 0x9004: "CreateDate",
              0x829A: "ExposureTime", 0x829D: "FNumber", 0x8827: "ISO",
              0x9204: "ExposureCompensation", 0x920A: "FocalLength",
              0xA405: "FocalLengthIn35mmFormat", 0xA434: "LensModel", 0xA001: "ColorSpace",
              0xA002: "ExifImageWidth", 0xA003: "ExifImageHeight"}


def _plain(v: Any) -> Any:
    """Pillow tag value -> something json.dumps accepts."""
    if isinstance(v, bytes):
        return v.decode("latin1", "replace").rstrip("\0").strip()
    if isinstance(v, str):
        return v.rstrip("\0").strip()
    if isinstance(v, int):
        return v
    if isinstance(v, tuple | list):
        return [_plain(x) for x in v]
    try:
        f = float(v)                            # IFDRational; 0/0 comes out as nan
    except (TypeError, ValueError, ZeroDivisionError):
        return str(v)
    return f if f == f and abs(f) != float("inf") else None


def _dms(v: Any) -> float | None:
    """GPS (deg, min, sec) rationals -> unsigned decimal degrees."""
    try:
        d, m, s = (float(x) for x in v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    out = d + m / 60.0 + s / 3600.0
    return out if out == out else None


def _pillow_tags(path: Path) -> dict[str, Any]:
    """The TIFF header's IFD0 / EXIF / GPS tags under ExifTool-style keys; {} when the file is
    not TIFF-based (CR3, RAF) or the header is damaged."""
    from PIL import Image

    out: dict[str, Any] = {}
    try:
        exif = Image.Exif()
        with open(path, "rb") as fp:
            exif.load_from_fp(fp)
            ifd0 = dict(exif)
            sub = dict(exif.get_ifd(0x8769))
            gps = dict(exif.get_ifd(0x8825))
    except Exception as e:                      # Pillow raises a zoo of types on odd headers
        log.debug("header EXIF parse failed for %s: %s", path, e)
        return out
    for tag, name in _IFD0_TAGS.items():
        if ifd0.get(tag) is not None:
            out[f"IFD0:{name}"] = _plain(ifd0[tag])
    for tag, name in _EXIF_TAGS.items():
        if sub.get(tag) is not None:
            out[f"ExifIFD:{name}"] = _plain(sub[tag])
    for ref_tag, val_tag, name in ((1, 2, "GPSLatitude"), (3, 4, "GPSLongitude")):
        deg = _dms(gps.get(val_tag))
        if deg is not None:
            out[f"GPS:{name}"] = deg
            out[f"GPS:{name}Ref"] = _plain(gps.get(ref_tag, ""))
    if gps.get(6) is not None:
        out["GPS:GPSAltitude"] = _plain(gps[6])
        ref = gps.get(5, 0)
        out["GPS:GPSAltitudeRef"] = ref[0] if isinstance(ref, bytes) and ref else _plain(ref)
    sony_fl = _read_sony_focus_location(path)
    if sony_fl is not None:
        out["MakerNotes:FocusLocation"] = sony_fl
    return out


def _read_sony_focus_location(path: Path) -> str | None:
    """Read Sony MakerNote tag 0x2027 (FocusLocation: 'W H X Y') from a TIFF-based ARW without
    ExifTool. Safe on non-Sony / non-TIFF / truncated files (returns None)."""
    try:
        with open(path, "rb") as fp:
            data = fp.read(524288)
    except OSError:
        return None
    if len(data) < 16 or data[:2] not in (b"II", b"MM"):
        return None
    endian = "<" if data[:2] == b"II" else ">"
    if struct.unpack_from(endian + "H", data, 2)[0] != 42:
        return None

    def parse_ifd(off: int) -> dict[int, tuple[int, int, int, int]]:
        if off <= 0 or off + 2 > len(data):
            return {}
        n = struct.unpack_from(endian + "H", data, off)[0]
        if n > 512:
            return {}
        entries: dict[int, tuple[int, int, int, int]] = {}
        for i in range(n):
            e = off + 2 + i * 12
            if e + 12 > len(data):
                break
            tag, typ, cnt, val = struct.unpack_from(endian + "HHII", data, e)
            entries[tag] = (typ, cnt, val, e + 8)
        return entries

    ifd0 = parse_ifd(struct.unpack_from(endian + "I", data, 4)[0])
    exif_entry = ifd0.get(0x8769)
    if exif_entry is None:
        return None
    exif_ifd = parse_ifd(exif_entry[2])
    mn_entry = exif_ifd.get(0x927C)
    if mn_entry is None:
        return None
    mn_off = mn_entry[2]
    if mn_off <= 0 or mn_off + 12 > len(data):
        return None
    if data[mn_off:mn_off + 12] == b"SONY DSC \x00\x00\x00":
        mn_ifd = parse_ifd(mn_off + 12)
    else:
        mn_ifd = parse_ifd(mn_off)
    fl = mn_ifd.get(0x2027)
    if fl is None:
        return None
    _typ, cnt, val, inline = fl
    if cnt < 4 or cnt > 16:
        return None
    off = val if cnt * 2 > 4 else inline
    if off <= 0 or off + cnt * 2 > len(data):
        return None
    vals = struct.unpack_from(endian + f"{cnt}H", data, off)
    w, h, x, y = vals[0], vals[1], vals[2], vals[3]
    if w <= 0 or h <= 0 or (x == 0 and y == 0) or x > w or y > h:
        return None
    return f"{w} {h} {x} {y}"


def _nums(v: Any) -> list[float]:
    if v is None:
        return []
    if isinstance(v, list | tuple):
        out = [_to_float(x) for x in v]
        return [x for x in out if x is not None]
    if isinstance(v, int | float):
        return [float(v)]
    parts = re.split(r"[\s,]+", str(v).strip())
    out = [_to_float(p) for p in parts if p]
    return [x for x in out if x is not None]


def _rotate_norm_point(fx: float, fy: float, orient_flip: int) -> tuple[float, float]:
    """Rotate a normalised sensor point (0..1, 0..1) into upright display coordinates using the
    same LibRaw flip convention as common.orientation.rotate_ndarray (0 / 3 / 5 / 6)."""
    if orient_flip == 3:
        return 1.0 - fx, 1.0 - fy
    if orient_flip == 5:
        return fy, 1.0 - fx
    if orient_flip == 6:
        return 1.0 - fy, fx
    return fx, fy


def extract_af_point_norm(raw_tags: Mapping[str, Any] | None, orient_flip: int = 0,
                          raw_width: int | None = None, raw_height: int | None = None,
                          ) -> tuple[float, float] | None:
    """Camera autofocus lock point in upright normalised coordinates (x, y) in [0, 1], or None.

    Supports Sony (FocusLocation), Nikon (AFAreaX/YPosition), Canon (AFAreaX/YPositions +
    AFPointsInFocus), Fujifilm (FocusPixel) and Panasonic / Olympus (AFPointPosition). Skips
    explicit manual-focus frames and invalid (0, 0) sentinels."""
    if not raw_tags:
        return None
    idx = _index(raw_tags)
    fm = (_to_str(_pick(idx, "FocusMode")) or "").lower()
    if fm in ("mf", "manual", "manual focus"):
        return None

    pt: tuple[float, float] | None = None

    # 1. Sony FocusLocation: "W H X Y" (sensor pixels, top-left origin)
    fl = _nums(_pick(idx, "FocusLocation"))
    if len(fl) >= 4 and fl[0] > 0 and fl[1] > 0:
        fx, fy = fl[2] / fl[0], fl[3] / fl[1]
        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0 and (fl[2] > 0 or fl[3] > 0):
            pt = (fx, fy)

    # 2. Nikon: AFImageWidth, AFImageHeight, AFAreaXPosition, AFAreaYPosition
    if pt is None:
        aw = _to_float(_pick(idx, "AFImageWidth"))
        ah = _to_float(_pick(idx, "AFImageHeight"))
        ax = _to_float(_pick(idx, "AFAreaXPosition"))
        ay = _to_float(_pick(idx, "AFAreaYPosition"))
        if aw and ah and aw > 0 and ah > 0 and ax is not None and ay is not None:
            fx, fy = ax / aw, ay / ah
            if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0 and (ax > 0 or ay > 0):
                pt = (fx, fy)

    # 3. Canon: AFImageWidth/Height + AFAreaX/YPositions (centre-origin, y-up) + AFPointsInFocus
    if pt is None:
        aw = _to_float(_pick(idx, "AFImageWidth"))
        ah = _to_float(_pick(idx, "AFImageHeight"))
        xs = _nums(_pick(idx, "AFAreaXPositions"))
        ys = _nums(_pick(idx, "AFAreaYPositions"))
        active = [int(round(i)) for i in _nums(_pick(idx, "AFPointsInFocus"))]
        if aw and ah and aw > 0 and ah > 0 and xs and len(xs) == len(ys) and active:
            pts = [(0.5 + xs[i] / aw, 0.5 - ys[i] / ah)
                   for i in active if 0 <= i < len(xs)]
            if pts:
                fx = sum(p[0] for p in pts) / len(pts)
                fy = sum(p[1] for p in pts) / len(pts)
                if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                    pt = (fx, fy)

    # 4. Fujifilm: FocusPixel "X Y" (sensor pixels)
    if pt is None:
        fp = _nums(_pick(idx, "FocusPixel"))
        w = (raw_width or _to_int(_pick(idx, "ExifImageWidth"))
             or _to_int(_pick(idx, "ImageWidth")))
        h = (raw_height or _to_int(_pick(idx, "ExifImageHeight"))
             or _to_int(_pick(idx, "ImageHeight")))
        if len(fp) >= 2 and w and h and w > 0 and h > 0:
            fx, fy = fp[0] / w, fp[1] / h
            if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0 and (fp[0] > 0 or fp[1] > 0):
                pt = (fx, fy)

    # 5. Panasonic / Olympus: AFPointPosition "0.52 0.41" (already normalised 0..1)
    if pt is None:
        ap = _nums(_pick(idx, "AFPointPosition"))
        if (len(ap) >= 2 and 0.0 <= ap[0] <= 1.0 and 0.0 <= ap[1] <= 1.0
                and (ap[0] > 0 or ap[1] > 0)):
            pt = (ap[0], ap[1])

    if pt is None:
        return None
    rx, ry = _rotate_norm_point(pt[0], pt[1], int(orient_flip or 0))
    return (min(max(rx, 0.0), 1.0), min(max(ry, 0.0), 1.0))


def extract_exif_fallback(path: Path) -> ExtractedExif:
    """ExtractedExif without ExifTool. Orientation and RAW size come from rawpy's container
    parse (a few ms, no unpack), the colour space from the TIFF header, the rest from Pillow's
    EXIF reader. Unparseable files still return a record, with None fields.
    raw_tags['Fallback:Source'] marks the record as coming from here."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    tags = _pillow_tags(path)
    out = parse_exiftool_json(tags, path)
    out.colorspace = detect_raw_colorspace(path)
    try:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            sizes = raw.sizes
            out.orient_flip = int(sizes.flip) if int(sizes.flip) in (0, 3, 5, 6) else 0
            out.raw_width, out.raw_height = int(sizes.width), int(sizes.height)
    except Exception as e:                      # LibRawError subclasses, or a non-RAW file
        log.debug("rawpy header parse failed for %s: %s", path, e)
    out.raw_tags = {**tags, "Fallback:Source": "pillow+rawpy"}
    return out


# ---------------------------------------------------------------------------
# stay_open process
# ---------------------------------------------------------------------------

def find_exiftool() -> str | None:
    """Path of the exiftool executable, or None when it is not installed."""
    return shutil.which("exiftool")


class _WorkerGone(Exception):
    """The child closed its pipes mid-command."""


class ExifToolProcess:
    """One persistent `exiftool -stay_open True -@ -` child. Thread-safe (one command at a
    time). A child that died is restarted transparently and the command retried once; a child
    that exceeds the timeout is killed and the command fails, since the same file would hang it
    again. Use as a context manager, or call close()."""

    def __init__(self, executable: str | Sequence[str] | None = None,
                 timeout_s: float = 30.0) -> None:
        if executable is None:
            executable = find_exiftool()
        self._cmd: list[str] | None = (
            None if executable is None
            else [executable] if isinstance(executable, str) else list(executable))
        self.timeout_s = timeout_s
        self.restarts = 0                       # children spawned after the first one
        self._spawned = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._out: queue.Queue[bytes | None] = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self._seq = 0
        self._lock = threading.RLock()

    # -- lifecycle ----------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        with self._lock:
            if not self.running:
                self._spawn()

    def _spawn(self) -> None:
        if self._cmd is None:
            raise ExifToolNotFound("exiftool executable not found on PATH")
        self._reap()
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                [*self._cmd, "-stay_open", "True", "-@", "-"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=flags)
        except OSError as e:
            raise ExifToolNotFound(f"cannot start {self._cmd[0]}: {e}") from e
        out: queue.Queue[bytes | None] = queue.Queue()
        tail: collections.deque[str] = collections.deque(maxlen=20)

        # The pump threads own the read pipes and close them at EOF. Closing a pipe from here
        # while a pump is blocked reading it would hang if a grandchild still held it open.
        def pump_stdout() -> None:
            try:
                with proc.stdout as pipe:       # type: ignore[union-attr]
                    for line in pipe:
                        out.put(line)
            except (OSError, ValueError):
                pass
            finally:
                out.put(None)

        def pump_stderr() -> None:              # must be drained or the child blocks on it
            try:
                with proc.stderr as pipe:       # type: ignore[union-attr]
                    for line in pipe:
                        tail.append(line.decode("utf-8", "replace").rstrip())
            except (OSError, ValueError):
                pass

        threading.Thread(target=pump_stdout, name="exiftool-stdout", daemon=True).start()
        threading.Thread(target=pump_stderr, name="exiftool-stderr", daemon=True).start()
        self._proc, self._out, self._stderr_tail = proc, out, tail
        self._spawned += 1
        self.restarts = self._spawned - 1

    def _reap(self, graceful: bool = False) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if graceful and proc.poll() is None:
            try:
                proc.stdin.write(b"-stay_open\nFalse\n")    # type: ignore[union-attr]
                proc.stdin.flush()                          # type: ignore[union-attr]
                proc.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
        with contextlib.suppress(OSError, ValueError):
            proc.stdin.close()                              # type: ignore[union-attr]
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            proc.wait(timeout=5)

    def close(self) -> None:
        """Ask the child to exit (`-stay_open False`), kill it if it does not."""
        with self._lock:
            self._reap(graceful=True)

    def __enter__(self) -> ExifToolProcess:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- commands -----------------------------------------------------------

    def _roundtrip(self, args: Sequence[str], timeout: float) -> bytes:
        proc = self._proc
        assert proc is not None and proc.stdin is not None
        self._seq += 1
        ready = f"{{ready{self._seq}}}".encode("ascii")
        payload = "".join(a + "\n" for a in args) + f"-execute{self._seq}\n"
        try:
            proc.stdin.write(payload.encode("utf-8"))
            proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise _WorkerGone(str(e)) from e
        chunks: list[bytes] = []
        while True:
            try:
                line = self._out.get(timeout=timeout)
            except queue.Empty:
                self._reap()
                raise ExifToolError(
                    f"exiftool gave no answer within {timeout:.0f} s; worker killed") from None
            if line is None:
                raise _WorkerGone("stdout closed")
            if line.strip() == ready:
                return b"".join(chunks)
            chunks.append(line)

    def execute(self, args: Sequence[str], timeout: float | None = None) -> bytes:
        """Send one command (one argument per element) and return its raw stdout."""
        for a in args:
            if "\n" in a or "\r" in a:
                raise ValueError(f"exiftool argument contains a line break: {a!r}")
        timeout = self.timeout_s if timeout is None else timeout
        with self._lock:
            gone: _WorkerGone | None = None
            for _attempt in range(2):
                if not self.running:
                    self._spawn()
                try:
                    return self._roundtrip(args, timeout)
                except _WorkerGone as e:
                    gone = e
                    self._reap()
            tail = " | ".join(self._stderr_tail)
            raise ExifToolError(f"exiftool died twice on the same command ({gone}); "
                                f"stderr: {tail or '<empty>'}")

    def read_tags(self, paths: Sequence[Path]) -> list[dict[str, Any] | None]:
        """Raw tag dicts in the order of `paths`; None where ExifTool printed nothing for a
        file (missing or unreadable)."""
        if not paths:
            return []
        files = [os.path.abspath(p) for p in paths]
        args = [*_BASE_ARGS, *(f"-{t}" for t in EXIFTOOL_TAGS), *files]
        raw = self.execute(args, self.timeout_s + 2.0 * len(files))
        text = raw.decode("utf-8", "replace").strip()
        try:
            items = json.loads(text) if text else []
        except json.JSONDecodeError as e:
            raise ExifToolError(f"unparseable exiftool output: {text[:200]!r}") from e

        def key(p: str) -> str:
            return os.path.normcase(os.path.normpath(p))

        items = [it for it in items if isinstance(it, dict)]
        by_source = {key(str(it.get("SourceFile", ""))): it for it in items}
        found = [by_source.get(key(f)) for f in files]
        if None in found and len(items) == len(files):
            return items                        # SourceFile spelled differently: trust the order
        return found

    def extract(self, path: Path) -> ExtractedExif:
        tags = self.read_tags([path])[0]
        return _checked(tags, Path(path))


def _checked(tags: dict[str, Any] | None, path: Path) -> ExtractedExif:
    if tags is None:
        raise ExifToolError(f"exiftool returned nothing for {path}")
    err = _pick(_index(tags), "Error", "ExifTool")
    if err:
        raise ExifToolError(f"exiftool: {err} - {path}")
    return parse_exiftool_json(tags, path)


# ---------------------------------------------------------------------------
# pool
# ---------------------------------------------------------------------------

class ExifToolPool:
    """`size` ExifToolProcess workers shared between threads. Workers start lazily, restart
    themselves when they die and are shut down by close() / the context manager.

    Without an exiftool executable the pool still works: every call is served by
    extract_exif_fallback(). A single file ExifTool cannot read takes the same route, so the
    extract methods only raise for files that are missing altogether."""

    def __init__(self, size: int = 2, executable: str | Sequence[str] | None = None,
                 timeout_s: float = 30.0, batch_size: int = 32) -> None:
        if size < 1:
            raise ValueError("pool size must be >= 1")
        if executable is None:
            executable = find_exiftool()
        self.size = size
        self.batch_size = max(1, batch_size)
        self.available = executable is not None
        self._closed = False
        self._workers: list[ExifToolProcess] = []
        self._idle: queue.LifoQueue[ExifToolProcess] = queue.LifoQueue()
        if self.available:
            self._workers = [ExifToolProcess(executable, timeout_s) for _ in range(size)]
            for w in self._workers:
                self._idle.put(w)
        else:
            log.warning("exiftool not found on PATH: using the Pillow/rawpy header fallback")

    @contextlib.contextmanager
    def _worker(self) -> Iterator[ExifToolProcess]:
        if self._closed:
            raise RuntimeError("ExifToolPool is closed")
        w = self._idle.get()
        try:
            yield w
        finally:
            self._idle.put(w)

    def _batch(self, paths: Sequence[Path]) -> list[ExtractedExif]:
        if not self.available:
            return [extract_exif_fallback(Path(p)) for p in paths]
        tags: list[dict[str, Any] | None] = [None] * len(paths)
        try:
            with self._worker() as w:
                tags = w.read_tags(paths)
        except ExifToolError as e:
            log.warning("exiftool failed on a batch of %d: %s", len(paths), e)
        out: list[ExtractedExif] = []
        for p, t in zip(paths, tags, strict=True):
            try:
                out.append(_checked(t, Path(p)))
            except ExifToolError as e:
                log.warning("%s; using the header fallback", e)
                out.append(extract_exif_fallback(Path(p)))
        return out

    def extract(self, path: Path) -> ExtractedExif:
        return self._batch([path])[0]

    def extract_many(self, paths: Sequence[Path]) -> list[ExtractedExif]:
        """EXIF for many files, in input order, batched across the workers."""
        paths = list(paths)
        batches = [paths[i:i + self.batch_size] for i in range(0, len(paths), self.batch_size)]
        if len(batches) <= 1:
            return self._batch(paths) if paths else []
        with ThreadPoolExecutor(max_workers=self.size, thread_name_prefix="exif") as ex:
            return [e for batch in ex.map(self._batch, batches) for e in batch]

    def close(self) -> None:
        self._closed = True
        for w in self._workers:
            w.close()

    def __enter__(self) -> ExifToolPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = [
    "EXIFTOOL_TAGS",
    "ExifToolError",
    "ExifToolNotFound",
    "ExifToolPool",
    "ExifToolProcess",
    "ExtractedExif",
    "capture_time_from_raw_tags",
    "extract_af_point_norm",
    "extract_exif_fallback",
    "find_exiftool",
    "parse_exif_datetime",
    "parse_exiftool_json",
]
