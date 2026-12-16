"""S3 baseline: per view (tilt, rotation) a focus stack -> depth from focus -> points in the region frame -> fused
point cloud (PLY, um) -> score.

The one subtle part: a view's height is known from its WD only up to one constant ``c`` (the hidden WD read-back
offset and the start-focus error), the same for every view. A wrong ``c`` shifts each view along its own beam
direction, so the views disagree; ``solve_offset`` picks the ``c`` that makes them agree.

Upgrades planned on other branches: stereo between views, primitive fitting (``sem3d.primitives``), visibility
filtering, learned DFF.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import env  # noqa: F401
from mlm3.sem.score import S3_TASKS, score_s3  # noqa: E402

from .config import s3_config, S3Config
from .focus import focus_volume, depth_from_focus, global_sharpness, peak_1d
from .geometry import view_points, crop_roi, voxel_downsample, remove_outliers, save_ply
from .instrument import Microscope, frames_to_array
from .results import run_dir, record


@dataclass
class View:
    tilt: float
    rot: float
    h_um: np.ndarray          # height towards the gun relative to the pivot, up to the common constant c
    conf: np.ndarray
    pixel_um: float
    stage_mm: tuple
    angle_deg: float
    image: np.ndarray


def focus_correction(m: Microscope, cfg: S3Config) -> float:
    """WD correction (m) at 0 deg from a quick low-resolution sweep (as in the organisers' example)."""
    m.goto_view(0, 0)
    store = cfg.store
    m.set_scan(store=512, scan_rate=2)
    wd0 = m.wd_m
    d_um = np.linspace(-cfg.focus_sweep_um, cfg.focus_sweep_um, 9)
    sh = [global_sharpness(f.image) for f in m.stack(wd0 + d_um * 1e-6)]
    corr = peak_1d(sh, d_um) * 1e-6
    m.set_scan(store=store, scan_rate=cfg.scan_rate)
    m.log("focus correction %.2f um" % (corr * 1e6))
    return corr


def acquire_view(m: Microscope, cfg: S3Config, tilt: float, rot: float, corr: float, field_um: float) -> View:
    m.goto_view(tilt, rot, wd_correction_m=corr)
    wd_c = m.wd_m
    half = (cfg.relief_um + field_um * math.sin(math.radians(tilt))) / 2 + cfg.step_um
    n = min(cfg.max_frames_per_view, int(np.ceil(2 * half / cfg.step_um)) + 1)
    wds = wd_c + np.linspace(half, -half, n) * 1e-6
    frames = m.stack(wds)
    fv = focus_volume(frames_to_array(frames), cfg.focus_window_px)
    k, wd_cont, conf = depth_from_focus(fv, wds)
    h = (m.wd0_m - wd_cont) * 1e6
    f = frames[-1]
    m.log("view tilt %g rot %g: %d frames over %.1f um" % (tilt, rot, n, 2 * half))
    return View(tilt, rot, h, conf, f.pixel_um, f.stage_mm, m.image_angle_deg, frames[int(np.median(k))].image)


def view_cloud(v: View, m: Microscope, c_um: float, cfg: S3Config, roi_um: float, sub: int = 1,
               margin: float = 1.05) -> np.ndarray:
    """Confident pixels of a view as region-frame points (um), with the common height constant c, every sub-th pixel."""
    P = view_points(v.h_um + c_um, v.pixel_um, v.stage_mm, v.tilt, v.rot, m.pivot_mm(), m.roi_um, v.angle_deg)
    P = P[::sub, ::sub].reshape(-1, 3)
    mask = (v.conf[::sub, ::sub] >= cfg.min_confidence).ravel()
    return crop_roi(P[mask], roi_um, margin=margin)


def solve_offset(views, m: Microscope, cfg: S3Config, roi_um: float, search_um: float) -> float:
    """The common height constant c (um) that makes the views agree: minimise the median nearest-neighbour distance
    of every other view to the 0-deg view (coarse grid, then a finer one)."""
    if len(views) < 2:
        return 0.0
    sub = 4

    def cost(c):
        # a wider crop than the ROI: with a wrong c the tilted views slide sideways, they must not drop out
        ref = view_cloud(views[0], m, c, cfg, roi_um, sub, margin=2.0)
        if len(ref) < 50:
            return np.inf
        tree = cKDTree(ref)
        ds = []
        for v in views[1:]:
            q = view_cloud(v, m, c, cfg, roi_um, sub, margin=2.0)
            if len(q) < 50:
                return np.inf           # a view without points is no agreement (np.median([]) is nan)
            ds.append(np.median(tree.query(q)[0]))
        return float(np.mean(ds))

    best, span = 0.0, search_um
    for _ in range(3):
        cs = best + np.linspace(-span, span, 21)
        costs = np.array([cost(c) for c in cs])
        if not np.isfinite(costs).any():
            break                       # no overlap anywhere: keep the current best
        best = float(cs[int(np.argmin(costs))])     # costs are finite or inf, never nan
        span = span / 8
    return best


def run_s3(task: str, seed: int = 3, backend: str = "edmore", cfg: S3Config = None, tag: str = "",
           score: bool = True, save_views: bool = False, verbose: bool = True) -> dict:
    T = S3_TASKS[task]
    cfg = cfg or s3_config(task)
    wall0 = time.time()
    m = Microscope(task, seed, backend, verbose=verbose)
    m.set_kv(cfg.kv)
    m.set_aperture(cfg.aperture_um)
    m.set_detector("InLens")
    field_um = cfg.field_factor * T["roi_um"]
    m.set_scan(store=cfg.store, field_um=field_um, scan_rate=cfg.scan_rate)

    corr = focus_correction(m, cfg)
    views = [acquire_view(m, cfg, t, r, corr, field_um) for t, r in cfg.views]
    t_instr = m.clock_s

    c = solve_offset(views, m, cfg, T["roi_um"], search_um=cfg.focus_sweep_um + cfg.relief_um)
    m.log("common height offset c = %.3f um" % c)
    pts = np.concatenate([view_cloud(v, m, c, cfg, T["roi_um"]) for v in views])
    pts = pts - np.array([0.0, 0.0, np.percentile(pts[:, 2], 1)])           # z from the lowest surface (cosmetic)
    voxel = (cfg.voxel_nm or T["tau_nm"] / 2) * 1e-3
    pts = remove_outliers(voxel_downsample(pts, voxel))

    out = run_dir(task, seed, tag)
    model = save_ply(out / "model.ply", pts)
    if save_views:
        np.savez_compressed(out / "views.npz", **{"view%d_%s" % (i, k): getattr(v, k) for i, v in enumerate(views)
                                                  for k in ("h_um", "conf", "image")})
    res = dict(task=task, seed=seed, backend=m.session.backend, method="dff-views" + (":" + tag if tag else ""),
               frames=m.n_frames, acq_time_s=t_instr, time_s=t_instr, wall_s=time.time() - wall0, n_points=len(pts), offset_c_um=c)
    if score and seed < 1000:
        sc = score_s3(m.session, model)
        res.update({k: sc[k] for k in ("score", "f_score", "precision", "recall", "chamfer_nm", "time_s")})
    m.log("done: %s" % {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    res = record(out, res)
    res["outputs"] = dict(points=pts, model=str(model), views=views, dir=str(out), microscope=m)
    return res
