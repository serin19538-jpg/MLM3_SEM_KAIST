"""Geometric primitives: the organisers' specimen models are solids (README: "round particles are full spheres
(the tin balls of S2 too), the paper's fibres are cylinders, the cubes are cubes, and the pollen-like particles are
nearly perfect spheres carrying nearly perfect smaller spheres").

Plan (workstream "primitive fitting"):
  1. detect circles in each view (SEM at high magnification ~ orthographic: a sphere is a circle of its radius,
     centred on the projection of its centre);
  2. triangulate sphere centres from >= 2 views with known tilt / rotation (or z_c = r for spheres on the stub);
  3. sample the fitted surfaces, keep what the scored views can see (``visible_points``), write PLY;
  4. S2: render the fitted surfaces into a height map for the task field.

``fit_sphere``, ``sample_sphere`` and ``detect_circles`` are implemented; the rest are the interfaces to fill in.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Sphere:
    centre: np.ndarray     # (3,) um, region frame (S3) or image/stage frame (S2)
    radius: float          # um


def fit_sphere(points: np.ndarray) -> Sphere:
    """Least-squares sphere through (N, 3) points (algebraic fit; refine with a geometric fit if needed)."""
    p = np.asarray(points, float)
    A = np.column_stack([2 * p, np.ones(len(p))])
    b = (p ** 2).sum(axis=1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]
    r = float(np.sqrt(max(x[3] + c @ c, 0.0)))
    return Sphere(c, r)


def sample_sphere(s: Sphere, spacing_um: float, z_min: float = None) -> np.ndarray:
    """Points on a sphere about ``spacing_um`` apart (Fibonacci lattice), optionally only above z_min."""
    n = max(16, int(4 * np.pi * s.radius ** 2 / spacing_um ** 2))
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    p = s.centre + s.radius * np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])
    return p if z_min is None else p[p[:, 2] >= z_min]


# ------------------------------------------------------------------ circles
# A bright ball on a darker ground: along its rim the intensity falls outwards. Every edge pixel therefore votes for a
# centre at distance r against its gradient; a pyramid keeps r between 6 and 13 pixels of its level, so all sizes cost
# the same and a rim that is partly hidden or cut by the field border still votes.
_R_LEVEL = np.arange(6.0, 13.5, 1.0)


def _pyramid(image, n):
    out = [cv2.GaussianBlur(np.asarray(image, np.float32), (0, 0), 1.0)]
    raw = np.asarray(image, np.float32)
    for _ in range(n - 1):
        h, w = raw.shape
        raw = cv2.resize(raw[:h // 2 * 2, :w // 2 * 2], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        out.append(cv2.GaussianBlur(raw, (0, 0), 0.8))
    return out


def _contrast(img):
    """Grey-level step between the two phases (Otsu classes)."""
    a = img[::2, ::2].ravel()
    lo, hi = np.percentile(a, (0.5, 99.5))
    u8 = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    up = u8 > t
    if up.all() or not up.any():
        return 0.0, float(a.mean())
    return float(a[up].mean() - a[~up].mean()), float(lo + t / 255.0 * (hi - lo))


def _noise(img):
    """Robust noise of a level (median absolute high-pass)."""
    return float(1.4826 * np.median(np.abs(img - cv2.GaussianBlur(img, (0, 0), 2.0))[::2, ::2]))


def _vote(img, contrast, min_vote):
    """Candidate circles (x, y, r) in the pixels of this level."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    mag = np.hypot(gx, gy)
    strong = mag > 0.12 * contrast
    ys, xs = np.nonzero(strong)
    if len(xs) == 0:
        return np.zeros((0, 3))
    xs, ys = xs.astype(np.float32), ys.astype(np.float32)
    m = mag[strong]
    ux, uy = gx[strong] / m, gy[strong] / m                 # towards the bright side = towards the centre
    w = np.minimum(m / (0.3 * contrast), 1.0)
    h, wd = img.shape
    pad = int(_R_LEVEL[-1]) + 2
    H, W = h + 2 * pad, wd + 2 * pad
    acc = np.empty((len(_R_LEVEL), H, W), np.float32)
    for i, r in enumerate(_R_LEVEL):
        cx = (xs + np.float32(r) * ux + 0.5 + pad).astype(np.int32)
        cy = (ys + np.float32(r) * uy + 0.5 + pad).astype(np.int32)
        a = np.bincount(cy * W + cx, weights=w, minlength=H * W).reshape(H, W).astype(np.float32)
        acc[i] = cv2.GaussianBlur(a, (0, 0), 1.0) / r
    top = acc.max(axis=0)
    peak = (top >= cv2.dilate(top, np.ones((5, 5), np.uint8))) & (top > min_vote)
    py, px = np.nonzero(peak)
    k = acc[:, py, px].argmax(axis=0)
    return np.column_stack([px - pad, py - pad, _R_LEVEL[k]]).astype(float)


def _rim(img, c, half, contrast, n_ang, n_s=17, shrink=(1.0, 0.6, 0.35)):
    """Move circles ``c`` (N, 3) to the rim of ``img``: along each ray the edge is the steepest outward fall within
    r -+ ``half``; a robust least-squares circle (dr + dx cos + dy sin) through the edges. Returns the circles, the
    quality of every ray (N, n_ang; 0..1, edge strength x closeness to the circle) and the rays inside the field."""
    h, w = img.shape
    th = 2 * np.pi * np.arange(n_ang) / n_ang
    ct, st = np.cos(th), np.sin(th)
    ct, st = ct.astype(np.float32), st.astype(np.float32)
    B = np.column_stack([np.ones(n_ang, np.float32), ct, st])
    c = c.astype(np.float32)
    for sh in shrink:
        hw = np.maximum(half * sh, 1.5).astype(np.float32)
        s = c[:, 2, None] + hw[:, None] * np.linspace(-1, 1, n_s, dtype=np.float32)                     # (N, S)
        X = (c[:, 0, None, None] + s[:, None, :] * ct[None, :, None]).astype(np.float32)
        Y = (c[:, 1, None, None] + s[:, None, :] * st[None, :, None]).astype(np.float32)
        P = cv2.remap(img, X.reshape(len(c), -1), Y.reshape(len(c), -1), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).reshape(X.shape)
        step = (2 * hw / (n_s - 1))[:, None]
        D = -(P[:, :, 2:] - P[:, :, :-2]) / (2 * step[:, :, None])                    # outward fall per pixel
        k = np.clip(D.argmax(axis=2), 1, D.shape[2] - 2)
        I, J = np.ogrid[:len(c), :n_ang]
        d0, dm, dp = D[I, J, k], D[I, J, k - 1], D[I, J, k + 1]
        den = dm - 2 * d0 + dp
        off = np.clip(np.where(den < -1e-9, 0.5 * (dm - dp) / np.where(den < -1e-9, den, 1), 0), -0.5, 0.5)
        e = (k + 1 + off) * step - hw[:, None]                                         # edge - r
        re = c[:, 2, None] + e
        xe, ye = c[:, 0, None] + re * ct, c[:, 1, None] + re * st
        infield = (xe >= 0) & (xe <= w - 1) & (ye >= 0) & (ye <= h - 1)
        good = infield & (d0 > 0.1 * contrast)
        wt = good.astype(np.float32)
        p = np.zeros((len(c), 3))
        for _ in range(5):
            A = np.einsum("nj,ja,jb->nab", wt, B, B) + np.diag([1e-3, 0.01, 0.01])   # weak prior: the last circle
            p = np.linalg.solve(A, np.einsum("nj,ja,nj->na", wt, B, e)[..., None])[..., 0]
            res = e - p @ B.T
            q = np.sort(np.where(good, np.abs(res), np.inf), axis=1)                  # median over the good rays
            q = np.take_along_axis(q, (good.sum(1) // 2).clip(0, n_ang - 1)[:, None], 1)
            scale = np.maximum(1.4826 * np.where(np.isfinite(q), q, 0), 0.15)
            wt = good * np.clip(1 - (res / (3 * scale)) ** 2, 0, None) ** 2
        lim = hw
        c[:, 0] += np.clip(p[:, 1], -lim, lim)
        c[:, 1] += np.clip(p[:, 2], -lim, lim)
        c[:, 2] = np.maximum(c[:, 2] + np.clip(p[:, 0], -lim, lim), 1.0)
    tol = np.maximum(0.06 * c[:, 2], 1.0)[:, None]
    ray = good * np.clip(1 - (res / tol) ** 2, 0, None) * np.clip(d0 / (0.3 * contrast), 0, 1)
    return c, ray, infield


def _best_of_duplicates(c, quality):
    """Indices of the best circle of every group with about the same centre and radius."""
    keep = []
    kc = np.zeros((0, 3))
    for i in np.argsort(-quality):
        if len(kc):
            d = np.hypot(kc[:, 0] - c[i, 0], kc[:, 1] - c[i, 1])
            big, small = np.maximum(kc[:, 2], c[i, 2]), np.minimum(kc[:, 2], c[i, 2])
            if np.any((d < 0.5 * big) & (small > 0.6 * big)):
                continue
        keep.append(i)
        kc = np.vstack([kc, c[i]])
    return np.array(keep, int)


def _select(c, ray, inf, min_support, sure=0.75, min_visible=0.1, gap=0.8):
    """Choose a consistent set of circles: first the sure ones (rim quality >= ``sure``), largest first, then the others
    by quality. Only the visible rim counts (inside the field, not behind a chosen larger circle). Full spheres on one
    floor do not intersect, so two centres are at least 2 sqrt(r1 r2) apart in projection (``gap``: tolerance factor);
    this also drops texture inside a ball and circles drawn through several balls. Returns (index, score) pairs."""
    n_ang = ray.shape[1]
    th = 2 * np.pi * np.arange(n_ang) / n_ang
    ct, st = np.cos(th), np.sin(th)
    q0 = (ray * inf).sum(1) / np.maximum(inf.sum(1), 1)
    order = np.lexsort((np.where(q0 >= sure, -c[:, 2], -q0), q0 < sure))
    kept, kc = [], np.zeros((len(c), 3))
    for i in order:
        x, y, r = c[i]
        vis = inf[i]
        k = kc[:len(kept)]
        if len(k):
            d = np.hypot(k[:, 0] - x, k[:, 1] - y)
            if np.any(d < gap * 2 * np.sqrt(k[:, 2] * r)):
                continue
            for q in k[(d < k[:, 2] + r) & (k[:, 2] > r)]:
                vis = vis & (np.hypot(x + r * ct - q[0], y + r * st - q[1]) > 1.03 * q[2] + 1)
        nv = vis.sum()
        if nv < min_visible * n_ang:
            continue
        score = ray[i][vis].sum() / nv
        if score >= (min_support if nv >= 0.2 * n_ang else sure):      # a short arc must be a clean one
            kc[len(kept)] = c[i]
            kept.append((i, float(score)))
    return kept


def detect_circles(image: np.ndarray, pixel_um: float, r_range_um: tuple, min_support: float = 0.5,
                   min_vote: float = 0.2, min_fill: float = 0.5):
    """Circles (x_px, y_px, r_px, score) of round bright particles in one view, largest first.

    Gradient votes on an image pyramid propose circles, robust sub-pixel rim fits refine them (first on their own
    level, then on finer ones), and a greedy choice keeps those whose visible rim is supported. ``score``: mean
    quality of the visible rim. Centres may lie outside the image. ``min_fill``: least fraction of the outer disc brighter
    than the Otsu threshold. Radii below about 5 px are not found here."""
    image = np.asarray(image, np.float32)
    r_lo, r_hi = max(r_range_um[0] / pixel_um, 5.0), r_range_um[1] / pixel_um
    n = 1
    while 13.0 * 2 ** (n - 1) < r_hi and min(image.shape) / 2 ** n >= 12:
        n += 1
    pyr = _pyramid(image, n)
    base = pyr[min(2, n - 1)]
    contrast, thr = _contrast(base)
    if contrast <= 3.0 * _noise(base):                       # one phase only: nothing but noise
        return []
    cs, qs, fs = [], [], []
    for lv in range(n):
        c = _vote(pyr[lv], contrast, min_vote * (3.0, 2.0, 1.0)[min(lv, 2)])     # few, large balls: easy entry
        if len(c) == 0:
            continue
        half = np.maximum(0.3 * c[:, 2], 2.0)
        c, ray, inf = _rim(pyr[lv], c, half, contrast, 32, shrink=(1.0,))      # cheap first look
        ok = (ray.sum(1) >= 0.25 * inf.sum(1)) & (inf.sum(1) >= 4)
        if not ok.any():
            continue
        c, ray, inf = _rim(pyr[lv], c[ok], half[ok], contrast, 64, shrink=(0.6, 0.35))
        ok = (ray.sum(1) >= 0.3 * inf.sum(1)) & (inf.sum(1) >= 8)
        f = 2 ** lv
        c = np.column_stack([(c[:, 0] + 0.5) * f - 0.5, (c[:, 1] + 0.5) * f - 0.5, c[:, 2] * f])
        cs.append(c[ok]); qs.append(ray[ok]); fs.append(inf[ok])
    if not cs:
        return []
    c, ray, inf = np.vstack(cs), np.vstack(qs), np.vstack(fs)
    k = (c[:, 2] >= r_lo) & (c[:, 2] <= r_hi)
    c, ray, inf = c[k], ray[k], inf[k]
    # bright inside the rim (a large ball may be dim in the middle): outer part of the disc, on the binary image
    f = 2 if n > 1 else 1
    b = (pyr[1 if n > 1 else 0] > thr).astype(np.float32)
    fill = np.ones(len(c))
    rr, aa = np.meshgrid((0.7, 0.8, 0.9), 2 * np.pi * np.arange(24) / 24)
    dx, dy = (rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel()
    if len(c):
        X, Y = c[:, 0, None] + c[:, 2, None] * dx, c[:, 1, None] + c[:, 2, None] * dy
        v = cv2.remap(b, ((X + 0.5) / f - 0.5).astype(np.float32), ((Y + 0.5) / f - 0.5).astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = (X >= 0) & (Y >= 0) & (X < image.shape[1]) & (Y < image.shape[0])
        fill = (v * inside).sum(1) / np.maximum(inside.sum(1), 1)
    k = fill >= min_fill
    c, ray, inf = c[k], ray[k], inf[k]
    k = _best_of_duplicates(c, (ray * inf).sum(1) / np.maximum(inf.sum(1), 1))
    c, ray, inf = c[k], ray[k], inf[k]
    sel = _select(c, ray, inf, min_support)
    if not sel:
        return []
    idx = np.array([i for i, _ in sel])
    score = np.array([q for _, q in sel])
    c = c[idx]
    # final rim on finer levels: r between 50 and 100 px of the level, or full resolution
    lv = np.clip(np.floor(np.log2(np.maximum(c[:, 2], 1) / 50.0)), 0, n - 1).astype(int)
    for up in (1, 0):
        l2 = np.minimum(lv + up, n - 1)
        for q in np.unique(l2):
            j = np.flatnonzero(l2 == q)
            f = 2 ** q
            d = np.column_stack([(c[j, 0] + 0.5) / f - 0.5, (c[j, 1] + 0.5) / f - 0.5, c[j, 2] / f])
            half = np.maximum((0.12 if up else 0.06) * d[:, 2], 2.0)
            d, _, _ = _rim(pyr[q], d, half, contrast, 64 if q == 0 else 180, shrink=(1.0, 1.0, 0.6) if up else (1.0, 0.6))
            c[j] = np.column_stack([(d[:, 0] + 0.5) * f - 0.5, (d[:, 1] + 0.5) * f - 0.5, d[:, 2] * f])
    return [(float(x), float(y), float(r), float(q)) for (x, y, r), q in zip(c, score)]


def triangulate_spheres(views):
    """3-D sphere centres from circles matched across views of known tilt / rotation. TODO."""
    raise NotImplementedError


def visible_points(points: np.ndarray, tilts=(0, 30, 60), rotations: int = 8, resolution_um: float = 0.01):
    """Keep the points seen from the scored view directions (z-buffer per direction). TODO.
    The truth is the surface seen from tilts 0, 30, 60 deg and 8 rotations: anything else only costs precision."""
    raise NotImplementedError
