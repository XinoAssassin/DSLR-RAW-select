"""One orientation convention for CPU and GPU paths.

Orientation is stored as LibRaw `sizes.flip`, which only ever reports 0/3/5/6
(3 = 180, 5 = 90 CCW, 6 = 90 CW). Embedded previews carry NO orientation of their own, so the
flip must be applied to them. Both rotate_* helpers use the same rot90 k over the (H, W) axes,
which makes the numpy (cv2) and torch (nvJPEG) paths pixel-identical."""
from __future__ import annotations

from typing import Any

import numpy as np

# flip -> rot90 k over (H, W); positive k is counter-clockwise (numpy and torch agree)
_FLIP_TO_K = {0: 0, 3: 2, 5: 1, 6: -1}

# EXIF Orientation -> LibRaw flip. Mirrored orientations (2, 4, 5, 7) never come out of the
# cameras in this library and LibRaw does not report them either; they fall back to 0.
_EXIF_TO_FLIP = {1: 0, 3: 3, 6: 6, 8: 5}


def exif_to_flip(exif_orientation: int | None) -> int:
    if exif_orientation is None:
        return 0
    return _EXIF_TO_FLIP.get(int(exif_orientation), 0)


def _k(flip: int | None) -> int:
    return _FLIP_TO_K.get(int(flip or 0), 0)


def rotate_ndarray(img: np.ndarray, flip: int) -> np.ndarray:
    """Rotate an HW or HWC array for display. Returns a C-contiguous array (cv2-safe)."""
    k = _k(flip)
    if k == 0:
        return img
    return np.ascontiguousarray(np.rot90(img, k, axes=(0, 1)))


def rotate_chw_tensor(tensor: Any, flip: int) -> Any:
    """Rotate a CHW (or NCHW) torch tensor over its last two dims, same result as
    rotate_ndarray on the HWC equivalent."""
    k = _k(flip)
    if k == 0:
        return tensor
    return tensor.rot90(k, dims=(-2, -1))
