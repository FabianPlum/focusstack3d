"""Shape-from-focus: turn a focal stack into a depth map, an all-in-focus
image and a per-pixel confidence map.

The classical pipeline (Nayar & Nakagawa, 1994) is:
  1. compute a focus measure (FM) for every pixel of every slice,
     producing a focus volume FV of shape (Z, H, W);
  2. for every pixel take the slice index of maximum FM as a coarse depth;
  3. refine that index to sub-slice precision by fitting a Gaussian to the
     three FM samples around the peak;
  4. read the all-in-focus colour/intensity at the in-focus slice.

Sum-Modified-Laplacian (SML) is the default FM. It is the standard choice in
optical microscopy because it is a second-derivative operator that does not let
opposing gradients cancel. Tenengrad and Brenner are provided as alternatives.

All operators are noise sensitive, so an optional small Gaussian pre-blur and a
window-sum aggregation are applied, exactly as in the original SML formulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# focus measures
# --------------------------------------------------------------------------- #
def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img.astype(np.float32)


def modified_laplacian(gray: np.ndarray, step: int = 1) -> np.ndarray:
    """ML(x,y) = |2 I - I(x-s) - I(x+s)| + |2 I - I(y-s) - I(y+s)|."""
    kx = np.array([[-1, 2, -1]], dtype=np.float32)
    lap_x = np.abs(cv2.filter2D(gray, cv2.CV_32F, kx))
    lap_y = np.abs(cv2.filter2D(gray, cv2.CV_32F, kx.T))
    return lap_x + lap_y


def focus_measure(img: np.ndarray, method: str = "sml", window: int = 5) -> np.ndarray:
    """Return a per-pixel focus response for a single slice.

    ``window`` is the side length of the box filter that aggregates the raw
    response over a local neighbourhood (the "sum" in Sum-Modified-Laplacian).
    """
    gray = _to_gray(img)
    if method == "sml":
        resp = modified_laplacian(gray)
    elif method == "tenengrad":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        resp = gx * gx + gy * gy
    elif method == "brenner":
        shifted = np.zeros_like(gray)
        shifted[:, :-2] = gray[:, 2:]
        resp = (shifted - gray) ** 2
    elif method == "variance":
        mean = cv2.boxFilter(gray, cv2.CV_32F, (window, window))
        mean_sq = cv2.boxFilter(gray * gray, cv2.CV_32F, (window, window))
        return np.maximum(mean_sq - mean * mean, 0.0)
    else:
        raise ValueError(f"unknown focus measure '{method}'")

    if window > 1:
        resp = cv2.boxFilter(resp, cv2.CV_32F, (window, window), normalize=False)
    return resp


# --------------------------------------------------------------------------- #
# shape from focus
# --------------------------------------------------------------------------- #
@dataclass
class DepthResult:
    """Output of :func:`shape_from_focus`.

    Attributes
    ----------
    depth_index : float depth in *slice units* (0 .. Z-1), sub-slice refined.
    depth_metric : depth in physical units (depth_index * z_step), sign applied.
    aif : all-in-focus image (same dtype family as input).
    confidence : peak focus response per pixel, normalised to [0, 1].
    mask : bool foreground mask after thresholding confidence.
    """

    depth_index: np.ndarray
    depth_metric: np.ndarray
    aif: np.ndarray
    confidence: np.ndarray
    mask: np.ndarray


def shape_from_focus(
    stack: np.ndarray,
    z_step: float = 1.0,
    method: str = "sml",
    window: int = 5,
    z_sign: float = 1.0,
    confidence_percentile: float = 60.0,
    smooth_focus_sigma: float = 1.0,
) -> DepthResult:
    """Recover a depth map from a focal ``stack`` of shape (Z, H, W[, C]).

    Parameters
    ----------
    z_step
        Physical spacing between consecutive slices (e.g. micrometres).
    z_sign
        +1 if increasing slice index moves *away* from the objective, -1 if it
        moves *toward* it. Flips the sign of the recovered depth so that the
        per-view point clouds share a consistent handedness before assembly.
    confidence_percentile
        Pixels whose peak focus response is below this percentile (computed over
        pixels that have any response) are dropped as background / unreliable.
    smooth_focus_sigma
        Gaussian sigma applied slice-wise to the focus volume before the argmax.
        Stabilises the peak location on noisy microscopy data.
    """
    if stack.ndim not in (3, 4):
        raise ValueError("stack must be (Z, H, W) or (Z, H, W, C)")
    z, h, w = stack.shape[:3]

    fv = np.empty((z, h, w), dtype=np.float32)
    for i in range(z):
        fv[i] = focus_measure(stack[i], method=method, window=window)
    if smooth_focus_sigma > 0:
        for i in range(z):
            fv[i] = cv2.GaussianBlur(fv[i], (0, 0), smooth_focus_sigma)

    peak = np.argmax(fv, axis=0)  # (H, W) integer slice index of best focus
    peak_val = np.take_along_axis(fv, peak[None], axis=0)[0]

    # Gaussian sub-slice refinement around the peak (Nayar & Nakagawa).
    # For three samples f(-1), f(0), f(+1) the log-parabola vertex offset is
    #   d = 0.5 * (ln f(-1) - ln f(+1)) / (ln f(-1) - 2 ln f(0) + ln f(+1)).
    eps = 1e-6
    k = np.clip(peak, 1, z - 2)
    f0 = np.take_along_axis(fv, k[None], axis=0)[0]
    fm = np.take_along_axis(fv, (k - 1)[None], axis=0)[0]
    fp = np.take_along_axis(fv, (k + 1)[None], axis=0)[0]
    lf0, lfm, lfp = np.log(f0 + eps), np.log(fm + eps), np.log(fp + eps)
    denom = lfm - 2.0 * lf0 + lfp
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(denom) > eps, 0.5 * (lfm - lfp) / denom, 0.0)
    offset = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)
    offset = np.clip(offset, -1.0, 1.0)
    # only trust the refinement where the integer peak was interior
    interior = (peak >= 1) & (peak <= z - 2)
    depth_index = np.where(interior, k + offset, peak).astype(np.float32)

    # all-in-focus: gather the in-focus pixel from the (integer) peak slice
    flat_peak = peak.reshape(-1)
    if stack.ndim == 4:
        aif = stack.reshape(z, -1, stack.shape[3])[flat_peak, np.arange(h * w)]
        aif = aif.reshape(h, w, stack.shape[3])
    else:
        aif = stack.reshape(z, -1)[flat_peak, np.arange(h * w)].reshape(h, w)

    # confidence + foreground mask
    pv = peak_val.copy()
    nz = pv[pv > 0]
    if nz.size:
        hi = np.percentile(nz, 99.0)
        conf = np.clip(pv / (hi + eps), 0.0, 1.0)
        thr = np.percentile(nz, confidence_percentile)
        mask = pv >= thr
    else:
        conf = np.zeros_like(pv)
        mask = np.zeros(pv.shape, dtype=bool)

    depth_metric = (z_sign * depth_index * z_step).astype(np.float32)
    return DepthResult(depth_index, depth_metric, aif, conf, mask)
