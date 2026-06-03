"""Unit tests for the shape-from-focus stage (fast, no rendering)."""

import numpy as np

from focusstack3d import focus_measure, shape_from_focus


def _synthetic_stack(z=15, h=48, w=48, sigma_per_slice=1.2, seed=0):
    """A focal stack of a slanted plane: each pixel is in focus at the slice
    matching its (row-dependent) true depth, blurred elsewhere."""
    import cv2

    rng = np.random.default_rng(seed)
    texture = rng.random((h, w)).astype(np.float32)
    true_slice = np.linspace(2, z - 3, h)[:, None] * np.ones((1, w))  # depth varies with row
    stack = np.empty((z, h, w), np.float32)
    for k in range(z):
        blur = np.abs(k - true_slice).astype(np.float32) * sigma_per_slice
        # approximate per-pixel defocus with a few discrete blur levels
        out = texture.copy()
        for lvl in np.unique(np.clip(np.rint(blur), 0, 8)):
            if lvl == 0:
                continue
            mask = np.rint(np.clip(blur, 0, 8)) == lvl
            blurred = cv2.GaussianBlur(texture, (0, 0), float(lvl))
            out = np.where(mask, blurred, out)
        stack[k] = out
    return stack, true_slice


def test_focus_measure_peaks_where_sharpest():
    """A sharp slice must score higher than a blurred copy of it."""
    import cv2

    rng = np.random.default_rng(1)
    sharp = rng.random((40, 40)).astype(np.float32)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3.0)
    assert focus_measure(sharp).mean() > focus_measure(blurred).mean()


def test_shape_from_focus_recovers_slanted_depth():
    stack, true_slice = _synthetic_stack()
    res = shape_from_focus(stack, confidence_percentile=10.0)
    assert res.depth_index.shape == stack.shape[1:]
    m = res.mask
    err = res.depth_index[m] - true_slice[m]
    rmse = float(np.sqrt(np.mean(err**2)))
    # sub-slice machinery should land within ~2 slices on this clean ramp
    assert rmse < 2.0, f"depth RMSE too high: {rmse:.2f} slices"


def test_focus_measure_methods_run():
    img = np.random.default_rng(2).random((32, 32)).astype(np.float32)
    for method in ("sml", "tenengrad", "brenner", "variance"):
        out = focus_measure(img, method=method)
        assert out.shape == img.shape
        assert np.isfinite(out).all()
