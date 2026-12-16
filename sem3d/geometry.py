"""Heights, point clouds and model files (S2 height maps, S3 fusion). No microscope here.

Conventions (the organisers'):
  * S2 height map: um, one value per pixel of the task frame; an overall offset is not scored.
  * S3 model: um, region frame (x, y along the stage axes at zero tilt and rotation, from the region's centre;
    z up from the stub surface). PLY / OBJ / STL; a point cloud (PLY without faces) is accepted.
"""
from __future__ import annotations

import numpy as np

from . import env  # noqa: F401
from mlm3.sem import view_to_region  # noqa: E402


def height_from_wd(wd_m: np.ndarray, wd_ref_m: float) -> np.ndarray:
    """Height (um) towards the gun from the WD of best focus: a higher surface focuses at a shorter WD."""
    return (wd_ref_m - np.asarray(wd_m, float)) * 1e6


def view_points(h_um, pixel_um, stage_mm, tilt_deg, rot_deg, pivot_mm, roi_um, angle_deg) -> np.ndarray:
    """(H, W, 3) region-frame points (um) of a view's height map (h towards the gun, relative to the pivot)."""
    return view_to_region(h_um, pixel_um, stage_mm, tilt_deg, rot_deg, pivot_mm, roi_um, angle_deg)


def crop_roi(points: np.ndarray, roi_width_um: float, margin: float = 1.0) -> np.ndarray:
    """Keep points inside the scored square (|x|, |y| <= half width x margin)."""
    half = roi_width_um / 2 * margin
    p = points.reshape(-1, 3)
    return p[(np.abs(p[:, 0]) <= half) & (np.abs(p[:, 1]) <= half) & np.all(np.isfinite(p), axis=1)]


def voxel_downsample(points: np.ndarray, voxel_um: float) -> np.ndarray:
    """One point (the mean) per occupied voxel."""
    if voxel_um <= 0 or len(points) == 0:
        return points
    keys = np.floor(points / voxel_um).astype(np.int64)
    _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(cnt), 3))
    np.add.at(out, inv, points)
    return out / cnt[:, None]


def remove_outliers(points: np.ndarray, k: int = 8, std_ratio: float = 2.0) -> np.ndarray:
    """Statistical outlier removal: drop points whose mean distance to k neighbours is unusually large."""
    from scipy.spatial import cKDTree
    if len(points) <= k:
        return points
    d, _ = cKDTree(points).query(points, k + 1)
    m = d[:, 1:].mean(axis=1)
    return points[m <= m.mean() + std_ratio * m.std()]


def save_ply(path, points: np.ndarray, faces: np.ndarray = None) -> str:
    """ASCII PLY in um (opens in MeshLab, Blender, CloudCompare, ParaView)."""
    points = np.asarray(points, float)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(points))
        f.write("property float x\nproperty float y\nproperty float z\n")
        if faces is not None:
            f.write("element face %d\nproperty list uchar int vertex_indices\n" % len(faces))
        f.write("end_header\n")
        np.savetxt(f, points, fmt="%.5f")
        if faces is not None:
            np.savetxt(f, np.column_stack([np.full(len(faces), 3), faces]), fmt="%d")
    return str(path)


def heightmap_mesh(h_um, pixel_um, angle_deg=0.0, max_jump_um=None):
    """Triangle mesh (V, F) of a height map in the stage frame, centred on the field. Triangles that span a height
    jump larger than ``max_jump_um`` are dropped: they would be vertical walls that do not exist (they cost
    precision in S3, see the example notebook: F 0.835 for the *true* height map)."""
    h = np.asarray(h_um, float)
    H, W = h.shape
    xx = (np.arange(W) - W / 2 + 0.5) * pixel_um
    yy = (H / 2 - np.arange(H) - 0.5) * pixel_um
    X, Y = np.meshgrid(xx, yy)
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    X, Y = c * X - s * Y, s * X + c * Y
    V = np.column_stack([X.ravel(), Y.ravel(), h.ravel()])
    idx = np.arange(H * W).reshape(H, W)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    F = np.concatenate([np.column_stack([a, cc, b]), np.column_stack([b, cc, d])])
    if max_jump_um is not None:
        z = V[:, 2][F]
        F = F[(z.max(axis=1) - z.min(axis=1)) <= max_jump_um]
    return V, F
