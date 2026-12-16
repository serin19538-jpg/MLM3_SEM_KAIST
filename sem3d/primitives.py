"""Geometric primitives: the organisers' specimen models are solids (README: "round particles are full spheres
(the tin balls of S2 too), the paper's fibres are cylinders, the cubes are cubes, and the pollen-like particles are
nearly perfect spheres carrying nearly perfect smaller spheres").

Plan (workstream "primitive fitting"):
  1. detect circles in each view (SEM at high magnification ~ orthographic: a sphere is a circle of its radius,
     centred on the projection of its centre);
  2. triangulate sphere centres from >= 2 views with known tilt / rotation (or z_c = r for spheres on the stub);
  3. sample the fitted surfaces, keep what the scored views can see (``visible_points``), write PLY;
  4. S2: render the fitted surfaces into a height map for the task field.

Only ``fit_sphere`` and ``sample_sphere`` are implemented; the rest are the interfaces to fill in.
"""
from __future__ import annotations

from dataclasses import dataclass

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


def detect_circles(image: np.ndarray, pixel_um: float, r_range_um: tuple):
    """Circles (x_px, y_px, r_px, score) of round particles in one view. TODO (Hough / blob + edge refinement)."""
    raise NotImplementedError


def triangulate_spheres(views):
    """3-D sphere centres from circles matched across views of known tilt / rotation. TODO."""
    raise NotImplementedError


def visible_points(points: np.ndarray, tilts=(0, 30, 60), rotations: int = 8, resolution_um: float = 0.01):
    """Keep the points seen from the scored view directions (z-buffer per direction). TODO.
    The truth is the surface seen from tilts 0, 30, 60 deg and 8 rotations: anything else only costs precision."""
    raise NotImplementedError
