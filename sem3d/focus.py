"""Focus measures and depth from focus (DFF). Pure numpy/scipy: no microscope here, so it is easy to unit-test
and to swap for a learned model (same signatures).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, laplace, uniform_filter, median_filter


# ------------------------------------------------------------------ focus measures
def focus_measure(img: np.ndarray, window: int = 15, pre_sigma: float = 1.0) -> np.ndarray:
    """Local sharpness map: windowed energy of the Laplacian of a lightly smoothed image, normalised by the local
    brightness (so that bright edges do not dominate). Same shape as ``img``."""
    g = gaussian_filter(img.astype(np.float32), pre_sigma)
    e = uniform_filter(laplace(g) ** 2, window)
    return e / (uniform_filter(g, window) + 1.0)


def global_sharpness(img: np.ndarray) -> float:
    """One number per frame (autofocus)."""
    g = uniform_filter(img.astype(np.float32), 2)
    return float(np.mean(laplace(g) ** 2) / (g.mean() + 1.0))


def focus_volume(stack: np.ndarray, window: int = 15, pre_sigma: float = 1.0) -> np.ndarray:
    """(N, H, W) focus measures of an (N, H, W) stack."""
    return np.stack([focus_measure(f, window, pre_sigma) for f in stack]).astype(np.float32)


# ------------------------------------------------------------------ peak finding
def peak_1d(values, xs) -> float:
    """Best x of a 1-D focus curve: argmax refined by a parabola through the peak and its neighbours."""
    v = np.asarray(values, float)
    xs = np.asarray(xs, float)
    k = int(np.argmax(v))
    if k == 0 or k == len(v) - 1:
        return float(xs[k])
    a, b, c = v[k - 1], v[k], v[k + 1]
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den < 0 else 0.0
    return float(np.interp(k + np.clip(off, -1, 1), np.arange(len(xs)), xs))


def depth_from_focus(fv: np.ndarray, wds: np.ndarray, smooth_px: int = 0):
    """Per-pixel best focus from a focus volume.

    Returns ``(k, wd_cont, confidence)``:
      * ``k``          (H, W) int: index of the sharpest frame (the frame the pixel is taken from);
      * ``wd_cont``    (H, W) float: sub-frame WD of best focus (Gaussian 3-point interpolation), same unit as wds;
      * ``confidence`` (H, W) in [0, 1]: 1 - median / peak of the pixel's focus curve (weak texture -> low).
    """
    n = fv.shape[0]
    k = np.argmax(fv, axis=0)
    if smooth_px:
        k = median_filter(k, smooth_px)
    kc = np.clip(k, 1, n - 2) if n >= 3 else k
    take = lambda i: np.take_along_axis(fv, i[None], 0)[0]
    eps = 1e-12
    b = take(kc)
    off = np.zeros(k.shape, np.float32)
    if n >= 3:
        la, lb, lc = np.log(take(kc - 1) + eps), np.log(b + eps), np.log(take(kc + 1) + eps)
        den = la - 2 * lb + lc
        with np.errstate(divide="ignore", invalid="ignore"):
            off = np.where(den < 0, 0.5 * (la - lc) / den, 0.0)
        off = np.clip(np.nan_to_num(off), -1.0, 1.0)
        off = np.where((k == 0) | (k == n - 1), 0.0, off)            # edges: no extrapolation
    zi = k + off
    wd_cont = np.interp(zi.ravel(), np.arange(n), np.asarray(wds, float)).reshape(k.shape)
    peak = take(k)
    conf = 1.0 - np.median(fv, axis=0) / (peak + eps)
    return k, wd_cont, np.clip(conf, 0, 1).astype(np.float32)


def all_in_focus(stack: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Each pixel from its sharpest frame."""
    return np.take_along_axis(stack, k[None], 0)[0]


def fill_low_confidence(values: np.ndarray, conf: np.ndarray, threshold: float = 0.3, sigma_px: float = 20.0):
    """Replace values whose DFF confidence is below ``threshold`` by a confidence-weighted Gaussian average of their
    neighbourhood (normalised convolution). Weakly textured pixels pick a wrong frame; their neighbours know better."""
    w = np.where(conf >= threshold, conf, 0.0).astype(np.float32)
    num = gaussian_filter(values * w, sigma_px)
    den = gaussian_filter(w, sigma_px)
    smooth = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nanmedian(values))
    return np.where(conf >= threshold, values, smooth)


# ------------------------------------------------------------------ coarse search
def tile_best_focus(stack: np.ndarray, wds, tiles=(6, 8), window: int = 7):
    """Best WD per tile of a coarse stack: (tiles_y, tiles_x) arrays of best WD and of contrast
    (peak / median of the tile's focus curve). Used to find the WD range a fine stack must cover."""
    n, H, W = stack.shape
    ty, tx = tiles
    fv = focus_volume(stack, window)
    best = np.zeros(tiles)
    contrast = np.zeros(tiles)
    for i in range(ty):
        for j in range(tx):
            curve = fv[:, i * H // ty:(i + 1) * H // ty, j * W // tx:(j + 1) * W // tx].mean(axis=(1, 2))
            best[i, j] = peak_1d(curve, wds)
            contrast[i, j] = curve.max() / (np.median(curve) + 1e-12)
    return best, contrast


# ------------------------------------------------------------------ S2 stage 3
def focus_stage(acq, cfg):
    """S2 stage 3 (``cfg.dff.method``): focus volume, best frame, DFF height and confidence of an Acquisition.

    "window_argmax": windowed Laplacian energy (``cfg.focus_window_px`` at the task store, scaled to the stack's),
    argmax + Gaussian 3-point peak, median 5, low-confidence pixels filled from their neighbours.
    Returns a FocusData on the stack grid."""
    from .geometry import height_from_wd
    from .s2_types import FocusData
    if cfg.dff.method != "window_argmax":
        raise ValueError("unknown DFF method %r" % cfg.dff.method)
    store = acq.store
    win = max(3, int(round(cfg.focus_window_px * store / 2048)) | 1)
    fv = focus_volume(acq.stack, win)
    k, wd_cont, conf = depth_from_focus(fv, acq.wds_m)
    height = median_filter(height_from_wd(wd_cont, acq.wd_start_m), 5)
    height = fill_low_confidence(height, conf, cfg.fill_threshold, cfg.fill_sigma_px * store / 2048)
    return FocusData(fv=fv, k=k, height_um=height, conf=conf, window_px=win)
