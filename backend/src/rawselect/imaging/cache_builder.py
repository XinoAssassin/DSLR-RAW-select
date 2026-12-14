"""Three-tier derived cache on the NVMe pool (docs/architecture.md §3, §6.1):

    previews/ab/cd/<sha256>_orig.jpg    upright preview in its original colour space, ICC-tagged
    previews/ab/cd/<sha256>_srgb.jpg    sRGB copy every model reads (only for Adobe RGB sources)
    previews/ab/cd/<sha256>_crop.jpg    768x768 1:1 focus crop
    previews/ab/cd/<sha256>_msrgb.jpg   1024 px sRGB model input, from the embedded preview only
    thumbs/ab/cd/<sha256>_thumb.webp    360 px grid thumbnail

Keys are relative POSIX paths and content-addressed: the sha256 is that of the file's own bytes,
so a key never changes meaning and the server can hand it out with an immutable ETag. Files are
written to a temp name and os.replace()d, so readers never see a partial file."""
from __future__ import annotations

import contextlib
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..common.colorspace import adobergb_to_srgb_bgr
from ..common.icc import inject_jpeg_icc
from ..common.orientation import rotate_ndarray
from ..common.paths import sha256_bytes, sharded_cache_relpath
from ..common.types import PreviewColorSpace, PreviewSourceKind

PREVIEW_JPEG_QUALITY = 92
THUMB_WEBP_QUALITY = 80

# The three pixel tracks (docs/architecture.md §5.2b). Display: an embedded preview of at least
# DISPLAY_MIN_EMBEDDED_LONG_SIDE is used, capped at DISPLAY_MAX_LONG_SIDE; below it the caller
# renders one from the half decode. Model: an embedded preview of at least
# MODEL_MIN_EMBEDDED_LONG_SIDE always feeds the embedding models, even when the display track
# fell back to the half render, whose tone differs and would split bursts.
DISPLAY_MIN_EMBEDDED_LONG_SIDE = 1400
DISPLAY_MAX_LONG_SIDE = 2048
MODEL_MIN_EMBEDDED_LONG_SIDE = 640
MODEL_MAX_LONG_SIDE = 1024


@dataclass(frozen=True, slots=True)
class BuiltPreviewArtifacts:
    thumb_key: str              # relative to thumbs_dir
    preview_orig_key: str       # relative to previews_dir
    preview_srgb_key: str       # relative to previews_dir; == preview_orig_key for sRGB sources
    preview_width: int          # upright, i.e. after the flip
    preview_height: int
    colorspace: PreviewColorSpace
    source_kind: PreviewSourceKind


def _atomic_write(root: Path, rel_key: str, data: bytes) -> None:
    dest = Path(root) / rel_key
    try:
        if dest.stat().st_size == len(data):    # content-addressed: same key, same bytes
            return
    except OSError:
        pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        try:
            os.replace(tmp, dest)
        except PermissionError:
            # Windows raises WinError 5 when two threads race os.replace() onto the same
            # content-addressed key; if the winner already landed the bytes, drop our temp file.
            try:
                if dest.stat().st_size == len(data):
                    with contextlib.suppress(OSError):
                        tmp.unlink()
                    return
            except OSError:
                pass
            raise
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _store(root: Path, data: bytes, suffix: str, ext: str) -> str:
    key = sharded_cache_relpath(sha256_bytes(data), suffix=suffix, ext=ext)
    _atomic_write(root, key, data)
    return key


def _encode(ext: str, bgr: np.ndarray, params: list[int]) -> bytes:
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise RuntimeError(f"{ext} encode failed")
    return buf.tobytes()


def _decode_jpeg(jpeg: bytes, what: str) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"{what} does not decode")
    return bgr


def _cap_long_side(img: np.ndarray, long_side: int) -> np.ndarray:
    """`img` scaled down so its long side is at most `long_side`; the same object if it fits."""
    h, w = img.shape[:2]
    scale = long_side / max(w, h)
    if scale >= 1.0:
        return img
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def build_three_tier_previews(preview_jpeg: bytes, orient_flip: int,
                              colorspace: PreviewColorSpace, source_kind: PreviewSourceKind,
                              thumbs_dir: Path, previews_dir: Path,
                              thumb_long_side: int = 360,
                              max_display_long_side: int = DISPLAY_MAX_LONG_SIDE,
                              *, decoded_bgr: np.ndarray | None = None,
                              ) -> BuiltPreviewArtifacts:
    """Write the upright original-colour preview, its sRGB copy and the grid thumbnail.

    `orient_flip` is the LibRaw flip of the RAW the preview came out of: embedded previews are
    stored in sensor orientation. Pass 0 for a preview rendered from the half decode, which is
    upright already. A preview longer than `max_display_long_side` (the 7952x5304 one of a
    Lightroom DNG) is scaled down to it. With flip 0 and no scaling the original JPEG stream is
    kept bit for bit and only gains the ICC segment; otherwise it is re-encoded.

    Pass `decoded_bgr` when the caller already decoded `preview_jpeg` (with IMREAD_COLOR |
    IMREAD_IGNORE_ORIENTATION) to avoid re-decoding large embedded JPEGs.

    For an sRGB source the sRGB copy *is* the original: both keys name the same file. The
    thumbnail is always sRGB and untagged."""
    colorspace = PreviewColorSpace(colorspace)
    bgr = decoded_bgr if decoded_bgr is not None else _decode_jpeg(preview_jpeg, "preview_jpeg")
    upright = rotate_ndarray(_cap_long_side(bgr, max_display_long_side), orient_flip)
    jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY]

    orig_jpeg = preview_jpeg if upright is bgr else _encode(".jpg", upright, jpeg_params)
    orig_key = _store(previews_dir, inject_jpeg_icc(orig_jpeg, colorspace), "_orig", "jpg")

    if colorspace is PreviewColorSpace.ADOBE_RGB:
        srgb = adobergb_to_srgb_bgr(upright)
        srgb_jpeg = inject_jpeg_icc(_encode(".jpg", srgb, jpeg_params), PreviewColorSpace.SRGB)
        srgb_key = _store(previews_dir, srgb_jpeg, "_srgb", "jpg")
    else:
        srgb, srgb_key = upright, orig_key

    height, width = upright.shape[:2]
    srgb = _cap_long_side(srgb, thumb_long_side)
    thumb = _encode(".webp", srgb, [cv2.IMWRITE_WEBP_QUALITY, THUMB_WEBP_QUALITY])
    thumb_key = _store(thumbs_dir, thumb, "_thumb", "webp")

    return BuiltPreviewArtifacts(
        thumb_key=thumb_key, preview_orig_key=orig_key, preview_srgb_key=srgb_key,
        preview_width=width, preview_height=height, colorspace=colorspace,
        source_kind=source_kind)


def prepare_model_srgb_bgr(bgr: np.ndarray, orient_flip: int, colorspace: PreviewColorSpace,
                           max_long_side: int = MODEL_MAX_LONG_SIDE) -> np.ndarray:
    """Upright sRGB BGR copy of a decoded embedded preview, capped at `max_long_side`.

    Shared by the model-track JPEG writer and the preview exposure analyser so ingest scales,
    rotates and colour-converts an embedded preview once instead of twice."""
    upright = rotate_ndarray(_cap_long_side(bgr, max_long_side), orient_flip)
    if PreviewColorSpace(colorspace) is PreviewColorSpace.ADOBE_RGB:
        upright = adobergb_to_srgb_bgr(upright)
    return upright


def store_model_preview_bgr(upright_srgb_bgr: np.ndarray, previews_dir: Path) -> str:
    """Encode an upright sRGB BGR model-track image and write it to `previews_dir`."""
    jpeg = _encode(".jpg", upright_srgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY])
    return _store(previews_dir, inject_jpeg_icc(jpeg, PreviewColorSpace.SRGB), "_msrgb", "jpg")


def build_model_preview_from_embedded(preview_jpeg: bytes, orient_flip: int,
                                      colorspace: PreviewColorSpace, previews_dir: Path,
                                      max_long_side: int = MODEL_MAX_LONG_SIDE,
                                      *, decoded_bgr: np.ndarray | None = None) -> str | None:
    """Write the model-track input, an upright sRGB copy of the embedded preview capped at
    `max_long_side`, and return its key; None when the preview's long side is under
    MODEL_MIN_EMBEDDED_LONG_SIDE. Never pass a half render here: the embedding models must see
    the camera / Lightroom tone of the embedded preview on every photo."""
    colorspace = PreviewColorSpace(colorspace)
    bgr = decoded_bgr if decoded_bgr is not None else _decode_jpeg(preview_jpeg, "preview_jpeg")
    if max(bgr.shape[:2]) < MODEL_MIN_EMBEDDED_LONG_SIDE:
        return None
    upright = prepare_model_srgb_bgr(bgr, orient_flip, colorspace, max_long_side=max_long_side)
    return store_model_preview_bgr(upright, previews_dir)


def store_focus_crop(crop_jpeg: bytes, previews_dir: Path) -> str:
    """Write a 1:1 focus crop (raw_decoder.crop_focus_patch_1to1) and return its key."""
    if crop_jpeg[:2] != b"\xff\xd8":
        raise ValueError("crop_jpeg is not a JPEG")
    return _store(previews_dir, crop_jpeg, "_crop", "jpg")
