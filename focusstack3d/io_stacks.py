"""Loading focal stacks.

Two layouts are supported out of the box:

* a directory tree, one sub-directory per view, each containing the focus
  slices as numbered image files::

      dataset/
        dorsal/   slice_000.tif ... slice_039.tif
        ventral/  ...
        ...

* a Leica ``.lif`` file, where each "image" in the file is treated as one view
  and its Z dimension as the focal stack. ``.lif`` support is optional and only
  imported on demand (``pip install readlif``).

Every view is returned as a :class:`ViewStack` with the raw (Z, H, W[, C]) array
and the physical voxel sizes so depth comes out metric.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import tifffile


@dataclass
class ViewStack:
    name: str
    stack: np.ndarray            # (Z, H, W) or (Z, H, W, C)
    px_x: float = 1.0            # lateral pixel size (physical units)
    px_y: float = 1.0
    z_step: float = 1.0          # axial spacing between slices


def _read_image(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        return tifffile.imread(path)
    import cv2
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"could not read {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def load_view_dir(
    view_dir: str, px_x: float = 1.0, px_y: float = 1.0, z_step: float = 1.0
) -> ViewStack:
    files = sorted(
        f
        for ext in ("tif", "tiff", "png", "jpg", "jpeg")
        for f in glob.glob(os.path.join(view_dir, f"*.{ext}"))
    )
    if not files:
        raise FileNotFoundError(f"no image slices in {view_dir}")
    slices = [_read_image(f) for f in files]
    return ViewStack(
        name=os.path.basename(view_dir.rstrip("/")),
        stack=np.stack(slices, axis=0),
        px_x=px_x, px_y=px_y, z_step=z_step,
    )


def load_dataset_dir(
    root: str, px_x: float = 1.0, px_y: float = 1.0, z_step: float = 1.0
) -> list[ViewStack]:
    subdirs = sorted(
        d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)
    )
    if not subdirs:
        raise FileNotFoundError(f"no view sub-directories under {root}")
    return [load_view_dir(d, px_x, px_y, z_step) for d in subdirs]


def load_lif(path: str) -> list[ViewStack]:
    """Load every image in a Leica ``.lif`` as one view, using the embedded
    voxel scale for metric depth."""
    from readlif.reader import LifFile  # optional dependency

    lif = LifFile(path)
    views: list[ViewStack] = []
    for img in lif.get_iter_image():
        nz = img.dims.z or 1
        frames = [np.asarray(img.get_frame(z=z, t=0, c=0)) for z in range(nz)]
        stack = np.stack(frames, axis=0)
        # readlif scale is in px per physical unit; invert to get size per px
        scale = getattr(img, "scale", (None, None, None))
        px_x = 1.0 / scale[0] if scale and scale[0] else 1.0
        px_y = 1.0 / scale[1] if scale and len(scale) > 1 and scale[1] else 1.0
        z_step = 1.0 / scale[2] if scale and len(scale) > 2 and scale[2] else 1.0
        views.append(
            ViewStack(name=img.name, stack=stack, px_x=px_x, px_y=px_y, z_step=z_step)
        )
    return views
