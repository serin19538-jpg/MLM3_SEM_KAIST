"""What the S2 stages hand to each other (sem3d/s2.py runs them in order).

    1. s2_plan.plan          -> RangePlan       (+ the survey frames, a dict)
    2. s2_acquire.acquire    -> Acquisition
    3. focus.focus_stage     -> FocusData
    4. fusion.estimate_height -> HeightEstimate
    5. aif.compose           -> Deliverable

Only stages 1-2 talk to the microscope; 3-5 are pure functions of the acquisition, so they can be replayed offline
on a saved stack (sem3d/replay.py). Branches that need more add fields at the END of a class, with a default.
WDs are in m as SmartSEM reports them (AP_WD); heights are in um towards the gun from ``wd_start_m``
(geometry.height_from_wd).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TASK_SHAPE = (1536, 2048)          # the scored field: the task store, the last grabbed frame


@dataclass
class RangePlan:                   # stage 1
    wd_start_m: float              # WD at the start of the run (height reference)
    lo_m: float                    # WD range the stack must cover (m)
    hi_m: float
    wds_m: np.ndarray              # the planned stack WDs, in acquisition order (high WD = low surface first)
    store: int = 2048              # store of the stack
    scan_rate: int = 3
    window_half_um: float = 0.0    # half width of the in-focus window (estimate; 0 = unknown)
    astig_A_um: float = 0.0        # astigmatic half separation (estimate; 0 = ignored)
    hints: dict = field(default_factory=dict)   # scene hints for later stages, e.g. {"R_max_um": 3.2}

    @property
    def lo_um(self) -> float:      # lowest height covered (at the highest WD)
        return (self.wd_start_m - self.hi_m) * 1e6

    @property
    def hi_um(self) -> float:
        return (self.wd_start_m - self.lo_m) * 1e6

    @property
    def frame_heights_um(self) -> np.ndarray:
        return (self.wd_start_m - np.asarray(self.wds_m, float)) * 1e6


@dataclass
class GroundReference:
    image: np.ndarray              # in-lens z=0 frame at the focus stack's store
    wd_m: float                    # reported WD of that frame
    particle_mask: np.ndarray      # mask on the smaller sphere scout grid


@dataclass
class Acquisition:                 # stage 2
    stack: np.ndarray              # (N, H, W) float32, as grabbed
    wds_m: np.ndarray              # (N,) AP_WD of every frame
    wd_start_m: float
    store: int = 2048
    survey: np.ndarray = None      # survey frames (e.g. the coarse scan), if kept
    survey_wds_m: np.ndarray = None
    extra: dict = field(default_factory=dict)   # e.g. {"absd": {...}, "stig": {...}}
    ground: GroundReference | None = None      # independent of the evenly spaced particle stack


@dataclass
class FocusData:                   # stage 3, on the stack grid
    fv: np.ndarray                 # (N, H, W) float32 focus volume
    k: np.ndarray                  # (H, W) index of the sharpest frame
    height_um: np.ndarray          # (H, W) DFF height
    conf: np.ndarray               # (H, W) in [0, 1]
    fv_dir: np.ndarray = None      # directional focus volumes, or None
    astig_A_um: float = 0.0
    window_px: int = 0             # focus-measure window used (pixels of the stack store)


@dataclass
class HeightEstimate:              # stage 4, on the stack grid
    height_um: np.ndarray          # (H, W), no NaN
    sigma_um: np.ndarray = None    # per-pixel uncertainty, or None (unknown)
    source: np.ndarray = None      # uint8 per pixel: 0 dff, 1 tin, 2 paper, 3 shading, 255 filled
    objects: list = field(default_factory=list)   # fitted spheres / fibres (diagnostics)


SOURCE_DFF, SOURCE_TIN, SOURCE_PAPER, SOURCE_SHADING, SOURCE_FILL = 0, 1, 2, 3, 255


@dataclass
class Deliverable:                 # stage 5, on the task grid (TASK_SHAPE); scored as it is, saved by ``save``
    image: np.ndarray              # every pixel from one frame (no blending); grey levels 0..255
    focus_wd_mm: np.ndarray        # AP_WD (mm) of that frame
    height_um: np.ndarray          # um
    confidence: np.ndarray         # [0, 1]

    def save(self, path):
        """The deliverable file (s2_deliverable.npz): image uint8, focus_wd_mm, height_um float32, confidence."""
        np.savez_compressed(path, image=self.image.astype(np.uint8), focus_wd_mm=self.focus_wd_mm,
                            height_um=self.height_um.astype(np.float32), confidence=self.confidence)
