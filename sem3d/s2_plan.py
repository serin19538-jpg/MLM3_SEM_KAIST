"""S2 stage 1: where is the surface, and which WDs should the stack take?

``plan`` returns a RangePlan and the survey frames it grabbed (a dict, kept for diagnosis and replay).
Method "coarse_tiles" (PlanCfg.method): a fast low-resolution WD scan over the expected heights, the best focus per
tile, and an evenly spaced stack over the tiles' range.
Method "sphere_scout": one top-view backscatter frame at z=0 bounds the visible height of tin balls.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation

from .config import S2Config
from .focus import tile_best_focus
from .instrument import Microscope, frames_to_array
from .primitives import detect_circles
from .s2_types import RangePlan
from .tin_model import segment_tin


def coarse_range(m: Microscope, cfg: S2Config, mag: float, wd_start_m: float, keep: dict = None):
    """WD range (m) the stack must cover, from a fast low-resolution scan over the expected heights.
    ``keep``: a dict that receives the coarse stack and its tile results (for diagnostics)."""
    m.set_scan(store=cfg.coarse_store, mag=mag, scan_rate=cfg.coarse_scan_rate)
    h = np.arange(cfg.height_range_um[0], cfg.height_range_um[1] + 1e-9, cfg.dof_um)
    wds = wd_start_m - h * 1e-6
    st = frames_to_array(m.stack(wds))
    best, contrast = tile_best_focus(st, wds)
    if keep is not None:
        keep.update(coarse_stack=st.astype(np.uint8), coarse_wds_m=wds, coarse_best_m=best, coarse_contrast=contrast)
    ok = contrast > 1.15
    sel = best[ok] if ok.any() else best.ravel()
    pad = (cfg.margin_um + cfg.dof_um / 2) * 1e-6
    lo, hi = float(sel.min()) - pad, float(sel.max()) + pad
    m.log("coarse: %d frames, WD range %.2f ... %.2f um around the start (%d / %d tiles with texture)"
          % (len(wds), (lo - wd_start_m) * 1e6, (hi - wd_start_m) * 1e6, ok.sum(), ok.size))
    return lo, hi


def stack_wds(lo_m: float, hi_m: float, cfg: S2Config) -> np.ndarray:
    step = cfg.dof_um * cfg.step_frac * 1e-6
    n = min(cfg.max_frames, int(np.ceil((hi_m - lo_m) / step)) + 1)
    return np.linspace(hi_m, lo_m, max(n, 2))           # high WD (low surface) first


def _sphere_range(m: Microscope, cfg: S2Config, mag: float, keep: dict | None):
    wd_zero = getattr(m, "nominal_stub_wd_m", None)
    if wd_zero is None:
        m.log("sphere scout: no calibrated z=0 reference; using the coarse focus scan")
        return None
    m.set_scan(store=cfg.coarse_store, mag=mag, scan_rate=cfg.coarse_scan_rate)
    m.set_wd(wd_zero)
    m.set_detector("aBSD", "A+B+C+D")
    try:
        scout = m.grab()
    finally:
        m.set_detector("InLens")

    r_limits = (0.0, min(cfg.tin.r_max_um, min(scout.image.shape) * scout.pixel_um))
    detected = detect_circles(scout.image, scout.pixel_um, r_limits, min_support=cfg.tin.min_support)
    circles = np.asarray(detected, dtype=float).reshape(-1, 4)
    if keep is not None:
        keep.update(sphere_scout_image=scout.image.astype(np.uint8), sphere_scout_wd_m=scout.wd_m,
                    sphere_scout_pixel_um=scout.pixel_um, sphere_circles_px=circles)
    if not len(circles):
        m.log("sphere scout: no reliable radius bound; using the coarse focus scan")
        return None

    mask = segment_tin(scout.image, scout.pixel_um)
    radii_um = circles[:, 2] * scout.pixel_um
    z_min_um, z_max_um = float(radii_um.min()), float(2 * radii_um.max())
    m.log("sphere scout: %d circles, visible particle heights %.2f ... %.2f um above z=0"
          % (len(circles), z_min_um, z_max_um))
    # Keep ambiguous silhouette edges eligible for focus stacking.
    return wd_zero, wd_zero - z_max_um * 1e-6, wd_zero - z_min_um * 1e-6, binary_dilation(mask)


def plan(m: Microscope, cfg: S2Config, mag: float, wd_start_m: float, keep_survey: bool = True):
    """Stage 1. Returns ``(RangePlan, survey)``; ``survey`` holds the scouting measurements when
    ``keep_survey`` (else it is empty)."""
    method = cfg.plan.method
    if method not in ("coarse_tiles", "sphere_scout"):
        raise ValueError("unknown plan method %r" % method)
    survey = {}
    keep = survey if keep_survey else None
    spheres = _sphere_range(m, cfg, mag, keep) if method == "sphere_scout" else None
    hints = {}
    if spheres is None:
        lo, hi = coarse_range(m, cfg, mag, wd_start_m, keep=keep)
    else:
        wd_start_m, lo, hi, hints["sphere_mask"] = spheres
    rp = RangePlan(wd_start_m=wd_start_m, lo_m=lo, hi_m=hi, wds_m=stack_wds(lo, hi, cfg), store=cfg.stack_store,
                   scan_rate=cfg.scan_rate, window_half_um=cfg.dof_um / 2, hints=hints)
    return rp, survey
