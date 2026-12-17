"""S2 stage 1: where is the surface, and which WDs should the stack take?

``plan`` returns a RangePlan and the survey frames it grabbed (a dict, kept for diagnosis and replay).
Method "coarse_tiles" (PlanCfg.method): a fast low-resolution WD scan over the expected heights, the best focus per
tile, and an evenly spaced stack over the tiles' range.
"""
from __future__ import annotations

import numpy as np

from .config import S2Config
from .focus import tile_best_focus
from .instrument import Microscope, frames_to_array
from .s2_types import RangePlan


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


def plan(m: Microscope, cfg: S2Config, mag: float, wd_start_m: float, keep_survey: bool = True):
    """Stage 1. Returns ``(RangePlan, survey)``; ``survey`` holds the coarse frames and tile results when
    ``keep_survey`` (else it is empty)."""
    if cfg.plan.method != "coarse_tiles":
        raise ValueError("unknown plan method %r" % cfg.plan.method)
    survey = {}
    lo, hi = coarse_range(m, cfg, mag, wd_start_m, keep=survey if keep_survey else None)
    rp = RangePlan(wd_start_m=wd_start_m, lo_m=lo, hi_m=hi, wds_m=stack_wds(lo, hi, cfg), store=cfg.stack_store,
                   scan_rate=cfg.scan_rate, window_half_um=cfg.dof_um / 2)
    return rp, survey
