"""S2 stage 4: one height map from the estimators that ran (DFF now; sphere, fibre and shading models later).

``estimate_height(acq, fd, cfg, task)`` -> HeightEstimate on the stack grid. Today only the DFF height is used;
a model branch adds its estimator as one more step here (behind its own setting, e.g. ``cfg.tin.enabled``) and
marks the pixels it owns in ``source``.
"""
from __future__ import annotations

import numpy as np

from .s2_types import HeightEstimate, SOURCE_DFF, SOURCE_FILL


def estimate_height(acq, fd, cfg, task: str) -> HeightEstimate:
    """Stage 4, "dff only": the DFF height as it is; pixels the DFF filled are marked as filled."""
    source = np.where(fd.conf >= cfg.fill_threshold, SOURCE_DFF, SOURCE_FILL).astype(np.uint8)
    return HeightEstimate(height_um=fd.height_um, source=source)
