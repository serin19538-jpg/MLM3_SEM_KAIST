"""Tin-ball scene model for S2-a / S2-b: the field is a flat carbon floor carrying full tin spheres (README: "round
particles are full spheres (the tin balls of S2 too)"). A sphere resting on the floor projects (SEM at this
magnification ~ orthographic) to a disc of its own radius R, its top is floor + 2R, and the surface seen from above is
floor + R + sqrt(R^2 - d^2) inside the disc. So the height map follows from one image: find the discs.

Pure functions: no microscope, no truth. The image is any one 2048 x 1536 frame of the field (the delivered all-in-focus
image, one stack frame, or an upsampled survey frame).

Pipeline
  segment_tin   smoothed image -> Otsu threshold -> clean bool mask (tin is brighter than carbon in both InLens setups)
  fit_balls     primitives.detect_circles (gradient votes on a pyramid + robust sub-pixel rims: touching, partly hidden
                and border-cut balls need no splitting); small mask blobs left over -> equivalent disc
  sphere_heights union of caps over the floor
  floor_level   constant (the scorer removes the mean height error) or a plane through floor samples
  top_height_um 2 R_max of one image, for planning the focus range
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from .primitives import detect_circles

R_BIAS_UM = 0.0025         # rim radius minus ball radius; fitted on the delivered images of practice seed 3 (S2-a and S2-b)


@dataclass
class Ball:
    cx_px: float          # centre, full-resolution pixel coordinates (x = column, y = row)
    cy_px: float
    r_px: float           # projected radius = sphere radius, pixels
    score: float          # 0..1, quality of the visible rim (0.3: equivalent disc of a small blob)
    partial: bool         # the disc reaches outside the field


# ------------------------------------------------------------------ helpers
def _work_factor(pixel_um: float, work_px_um: float) -> int:
    return max(1, int(round(work_px_um / pixel_um)))


def _downsample(img: np.ndarray, f: int) -> np.ndarray:
    img = np.asarray(img, np.float32)
    if f == 1:
        return img
    H, W = img.shape
    h, w = H // f, W // f
    return cv2.resize(img[:h * f, :w * f], (w, h), interpolation=cv2.INTER_AREA)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    return cv2.GaussianBlur(img, (0, 0), sigma)


def _otsu(values: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(values, bins=bins)
    mids = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
    m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(mids[int(np.argmax(between))])


# ------------------------------------------------------------------ segmentation
def segment_tin(image: np.ndarray, pixel_um: float, work_px_um: float = 0.024, smooth_px: float = 1.0,
                min_r_px: float = 3.0, threshold: float | None = None) -> np.ndarray:
    """Bool tin mask at full resolution. The image is reduced to about ``work_px_um`` per pixel (area average, which is
    the noise filter), lightly blurred, thresholded with Otsu (tin is the bright phase), opened, hole-filled, and
    cleared of blobs smaller than a disc of ``min_r_px`` full-resolution pixels."""
    f = _work_factor(pixel_um, work_px_um)
    small = _blur(_downsample(image, f), smooth_px)
    thr = _otsu(small) if threshold is None else threshold
    m = small > thr
    m = ndi.binary_opening(m, structure=np.ones((3, 3), bool))
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n:
        area = ndi.sum(m, lab, np.arange(1, n + 1))
        keep = np.r_[False, area * f * f >= math.pi * min_r_px ** 2]
        m = keep[lab]
    H, W = np.asarray(image).shape
    full = np.repeat(np.repeat(m, f, axis=0), f, axis=1)
    out = np.zeros((H, W), bool)
    out[:full.shape[0], :full.shape[1]] = full[:H, :W]
    return out


# ------------------------------------------------------------------ balls
def fit_balls(image: np.ndarray, mask: np.ndarray, pixel_um: float, r_range_um: tuple = (0.0, 30.0),
              min_r_px: float = 3.0, blob_r_px: float = 6.0, min_support: float = 0.5) -> list:
    """Balls (full-resolution pixels) in one image given its tin mask: circles from primitives.detect_circles, then the
    small mask blobs no circle explains become their equivalent disc. No circle at all: no balls."""
    H, W = np.asarray(image).shape
    circles = detect_circles(image, pixel_um, r_range_um, min_support=min_support)
    balls = [Ball(x, y, r, q, x - r < 0 or y - r < 0 or x + r > W - 1 or y + r > H - 1) for x, y, r, q in circles]
    if not balls:
        return []
    rest = mask.astype(np.uint8)
    for b in balls:
        cv2.circle(rest, (int(round(b.cx_px * 16)), int(round(b.cy_px * 16))), int(round((1.1 * b.r_px + 2) * 16)), 0, -1,
                   cv2.LINE_8, 4)
    n, _, st, com = cv2.connectedComponentsWithStats(rest, connectivity=4)
    for i in range(1, n):
        x0, y0, w, h, area = st[i]
        r = math.sqrt(area / math.pi)
        if not min_r_px <= r <= 2 * blob_r_px or min(w, h) < 1.2 * r:
            continue
        balls.append(Ball(float(com[i][0]), float(com[i][1]), r, 0.3, x0 == 0 or y0 == 0 or x0 + w == W or y0 + h == H))
    return balls


# ------------------------------------------------------------------ heights
def floor_level(mask: np.ndarray, mode: str = "constant", floor_heights_um: np.ndarray | None = None):
    """Floor height (um). ``constant``: 0 (the scorer removes the mean height error, so any constant is exact).
    ``plane``: least-squares plane through ``floor_heights_um`` on the non-tin pixels (e.g. carbon DFF heights), as a
    full map."""
    if mode == "constant" or floor_heights_um is None:
        return 0.0
    if mode != "plane":
        raise ValueError(mode)
    H, W = mask.shape
    yy, xx = np.mgrid[0:H:8, 0:W:8]
    sel = ~mask[::8, ::8] & np.isfinite(floor_heights_um[::8, ::8])
    A = np.column_stack([xx[sel], yy[sel], np.ones(sel.sum())])
    a, b, c = np.linalg.lstsq(A, floor_heights_um[::8, ::8][sel], rcond=None)[0]
    Y, X = np.mgrid[0:H, 0:W]
    return (a * X + b * Y + c).astype(np.float32)


def sphere_heights(balls, floor, shape, pixel_um: float, r_bias_um: float = 0.0, min_r_px: float = 3.0) -> np.ndarray:
    """Height map (um): the floor, and over each ball's disc the upper sphere surface floor + R + sqrt(R^2 - d^2)
    (union = maximum over overlapping balls). R = r_px * pixel_um - r_bias_um; balls below ``min_r_px`` stay floor."""
    H, W = shape
    fl = np.broadcast_to(np.asarray(floor, np.float32), (H, W))
    h = np.array(fl, np.float32, copy=True)
    for b in balls:
        R = b.r_px * pixel_um - r_bias_um
        rp = R / pixel_um
        if rp < min_r_px:
            continue
        y0, y1 = max(0, int(math.floor(b.cy_px - rp))), min(H, int(math.ceil(b.cy_px + rp)) + 1)
        x0, x1 = max(0, int(math.floor(b.cx_px - rp))), min(W, int(math.ceil(b.cx_px + rp)) + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = ((yy - b.cy_px) ** 2 + (xx - b.cx_px) ** 2) * pixel_um ** 2
        inside = d2 <= R * R
        cap = fl[y0:y1, x0:x1] + R + np.sqrt(np.clip(R * R - d2, 0, None))
        blk = h[y0:y1, x0:x1]
        np.copyto(blk, np.maximum(blk, cap), where=inside)
    return h


def tin_heights(image: np.ndarray, pixel_um: float, r_bias_um: float = R_BIAS_UM, floor=0.0, mask=None, **kw):
    """One image -> (height map in um, balls): segment_tin + fit_balls + sphere_heights."""
    seg_kw = {k: kw.pop(k) for k in ("work_px_um", "smooth_px", "threshold") if k in kw}
    m = mask if mask is not None else segment_tin(image, pixel_um, min_r_px=kw.get("min_r_px", 3.0), **seg_kw)
    balls = fit_balls(image, m, pixel_um, **kw)
    return sphere_heights(balls, floor, np.asarray(image).shape, pixel_um, r_bias_um, kw.get("min_r_px", 3.0)), balls


def top_height_um(image: np.ndarray, pixel_um: float, r_bias_um: float = R_BIAS_UM, **kw) -> float:
    """Highest point above the floor (um) seen in one image: 2 R_max (for planning the focus range)."""
    m = segment_tin(image, pixel_um)
    balls = fit_balls(image, m, pixel_um, **kw)
    return 2.0 * max((b.r_px * pixel_um - r_bias_um for b in balls), default=0.0)
