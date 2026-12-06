"""LibRaw half-size decode and what is cut from it while it is in memory: a clean 1616 px
preview for DNG-only photos and the 768x768 1:1 focus crop (docs/architecture.md §5.1, §6.2).

The half decode is the only place slight misfocus is visible: the embedded preview does not
respond below ~2 full-res px of blur, and half_size ranks focus like the full decode at a quarter
of the cost (HANDOVER §8). Decode parameters match tools/ S6 so scores stay comparable.

Orientation: LibRaw rotates the decode itself, so everything here is upright already. Never
apply the flip to these arrays again, and pass orient_flip=0 when handing a rendered preview to
cache_builder.build_three_tier_previews."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rawpy

_GRID = 4       # the auto focus point is the sharpest tile of a _GRID x _GRID grid


@dataclass(slots=True)
class DecodedHalf:
    rgb: np.ndarray      # HxWx3 uint8 sRGB, upright
    width: int
    height: int
    raw_flip: int        # LibRaw sizes.flip that was applied to rgb (0 / 3 / 5 / 6)


def decode_raw_half(path: Path) -> DecodedHalf:
    """Half-size sRGB decode (~0.3 s for an A7R3 ARW, ~1.2 s for its Lightroom DNG)."""
    with rawpy.imread(str(path)) as raw:
        flip = int(raw.sizes.flip)
        rgb = raw.postprocess(half_size=True, use_camera_wb=True, no_auto_bright=False,
                              output_bps=8)
    rgb = np.ascontiguousarray(rgb)
    return DecodedHalf(rgb=rgb, width=rgb.shape[1], height=rgb.shape[0], raw_flip=flip)


def _check_rgb(half_rgb: np.ndarray) -> None:
    if half_rgb.ndim != 3 or half_rgb.shape[2] != 3 or half_rgb.dtype != np.uint8:
        raise ValueError(f"expected an HxWx3 uint8 RGB array, got {half_rgb.shape} "
                         f"{half_rgb.dtype}")
    if half_rgb.shape[0] == 0 or half_rgb.shape[1] == 0:
        raise ValueError("empty image")


def _encode_jpeg(rgb: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def render_preview_from_half(half_rgb: np.ndarray, long_side: int = 1616,
                             quality: int = 92) -> tuple[bytes, int, int]:
    """(jpeg_bytes, width, height): the half decode scaled down to `long_side`, for photos
    whose only file is a DNG without a usable high-res embedded preview. sRGB, upright, never
    upscaled."""
    _check_rgb(half_rgb)
    h, w = half_rgb.shape[:2]
    scale = long_side / max(w, h)
    if scale < 1.0:
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
        half_rgb = cv2.resize(half_rgb, (w, h), interpolation=cv2.INTER_AREA)
    return _encode_jpeg(half_rgb, quality), w, h


def _sharpest_point(half_rgb: np.ndarray) -> tuple[int, int]:
    """Where the detail is: the grid tile with the highest mean squared Laplacian, and inside
    it the energy centroid, so a subject in a corner of the tile is not cropped half away.
    A featureless frame gives the image centre."""
    h, w = half_rgb.shape[:2]
    lap = cv2.Laplacian(cv2.cvtColor(half_rgb, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
    energy = lap * lap
    ys = np.linspace(0, h, _GRID + 1).astype(int)
    xs = np.linspace(0, w, _GRID + 1).astype(int)
    best, best_rc = 0.0, None
    for r in range(_GRID):
        for c in range(_GRID):
            tile = energy[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            if tile.size and float(tile.mean()) > best:
                best, best_rc = float(tile.mean()), (r, c)
    if best_rc is None:
        return w // 2, h // 2
    r, c = best_rc
    tile = energy[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
    col, row = tile.sum(axis=0, dtype=np.float64), tile.sum(axis=1, dtype=np.float64)
    total = float(col.sum())
    cx = xs[c] + float(col @ np.arange(col.size)) / total
    cy = ys[r] + float(row @ np.arange(row.size)) / total
    return round(cx), round(cy)


def crop_focus_patch_1to1(half_rgb: np.ndarray,
                          center_xy_norm: tuple[float, float] | None = None,
                          crop_size: int = 768, quality: int = 92) -> tuple[bytes, dict]:
    """(jpeg_bytes, box): an unscaled crop_size x crop_size cut of the half decode.

    `center_xy_norm` is (x, y) in 0..1 of the upright half image, e.g. the eye centre of the
    main face. With None the crop goes to the detail in the sharpest tile of a 4x4 grid, i.e.
    where the focus most likely landed. The window is shifted to stay inside the image and
    shrinks to the image when that is smaller than crop_size.

    box = {"cx", "cy", "w", "h", "src_w", "src_h"} in half-decode pixels; (cx, cy) is the
    centre of the crop actually cut, whose top-left corner is (cx - w // 2, cy - h // 2)."""
    _check_rgb(half_rgb)
    if crop_size < 1:
        raise ValueError("crop_size must be >= 1")
    src_h, src_w = half_rgb.shape[:2]
    cw, ch = min(crop_size, src_w), min(crop_size, src_h)
    if center_xy_norm is None:
        cx, cy = _sharpest_point(half_rgb)
    else:
        cx = round(min(max(float(center_xy_norm[0]), 0.0), 1.0) * src_w)
        cy = round(min(max(float(center_xy_norm[1]), 0.0), 1.0) * src_h)
    x0 = min(max(cx - cw // 2, 0), src_w - cw)
    y0 = min(max(cy - ch // 2, 0), src_h - ch)
    crop = np.ascontiguousarray(half_rgb[y0:y0 + ch, x0:x0 + cw])
    box = {"cx": x0 + cw // 2, "cy": y0 + ch // 2, "w": cw, "h": ch,
           "src_w": src_w, "src_h": src_h}
    return _encode_jpeg(crop, quality), box
