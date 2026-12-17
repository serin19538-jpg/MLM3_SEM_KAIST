"""S2 stage 5: the deliverable. For every pixel, the frame its image value comes from (never a blend) and that
frame's WD, plus the height map, on the task grid (2048 x 1536, the last grabbed frame).

Rule "argmax" (AifCfg.rule): each pixel from its sharpest frame (FocusData.k).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom

from .focus import all_in_focus
from .s2_types import Deliverable, TASK_SHAPE


def to_task_grid(a: np.ndarray, nearest: bool = False) -> np.ndarray:
    """Upsample a map of the stack store to the task frame (2048 x 1536)."""
    if a.shape == TASK_SHAPE:
        return a
    f = (TASK_SHAPE[0] / a.shape[0], TASK_SHAPE[1] / a.shape[1])
    return zoom(a, f, order=0 if nearest else 1)


def compose(acq, fd, he, rp, cfg) -> Deliverable:
    """Stage 5. ``fd`` gives the per-pixel frame choice of the "argmax" rule; ``rp`` is there for rules that
    choose frames by height (the planned window)."""
    if cfg.aif.rule != "argmax":
        raise ValueError("unknown all-in-focus rule %r" % cfg.aif.rule)
    k = fd.k
    image = all_in_focus(acq.stack, k)
    height_um, k2, conf2 = to_task_grid(he.height_um), to_task_grid(k, nearest=True), to_task_grid(fd.conf)
    image2 = to_task_grid(image)
    focus_wd_mm = np.asarray(acq.wds_m)[k2] * 1e3
    return Deliverable(image=image2, focus_wd_mm=focus_wd_mm, height_um=height_um, confidence=conf2)
