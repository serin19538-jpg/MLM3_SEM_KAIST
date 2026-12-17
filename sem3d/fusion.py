"""S2 stage 4: one height map from the estimators that ran (DFF now; sphere, fibre and shading models later).

``estimate_height(acq, fd, cfg, task)`` -> HeightEstimate on the stack grid. The DFF height, or with
``cfg.tin.enabled`` the sphere model of the tin balls (S2-a, S2-b); a model branch adds its estimator as one more step
here (behind its own setting) and marks the pixels it owns in ``source``.
"""
from __future__ import annotations

import numpy as np
from mlm3.sem.score import S2_TASKS

from .focus import all_in_focus
from .s2_types import HeightEstimate, SOURCE_DFF, SOURCE_FILL, SOURCE_TIN
from .tin_model import segment_tin, tin_heights


def estimate_height(acq, fd, cfg, task: str) -> HeightEstimate:
    """Stage 4: the DFF height as it is (pixels the DFF filled are marked as filled), or the tin model."""
    if cfg.tin.enabled:
        he = tin_height(acq, fd, cfg, task)
        if he is not None:
            return he
    source = np.where(fd.conf >= cfg.fill_threshold, SOURCE_DFF, SOURCE_FILL).astype(np.uint8)
    return HeightEstimate(height_um=fd.height_um, source=source)


def tin_height(acq, fd, cfg, task: str):
    """Floor + full spheres from the all-in-focus image (sem3d/tin_model.py); None if it shows no ball. The floor is
    flat: its level is the median DFF height of the sharp carbon pixels (a constant, which the scorer removes)."""
    image = all_in_focus(acq.stack, fd.k)
    pixel_um = acq.extra.get("pixel_um") or cfg.tin.field_um_x_mag / S2_TASKS[task]["mag"] / image.shape[1]
    mask = segment_tin(image, pixel_um)
    sharp = ~mask & (fd.conf >= cfg.fill_threshold)
    floor = float(np.median(fd.height_um[sharp][::16])) if sharp.any() else float(np.median(fd.height_um))
    height, balls = tin_heights(image, pixel_um, r_bias_um=cfg.tin.r_bias_um, floor=floor, mask=mask,
                                r_range_um=(0.0, cfg.tin.r_max_um), min_support=cfg.tin.min_support)
    if not balls:
        return None
    return HeightEstimate(height_um=height, source=np.full(height.shape, SOURCE_TIN, np.uint8), objects=balls)
