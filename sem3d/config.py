"""Per-task acquisition settings: our choices, not the organisers'. Tune here, not in the pipeline code.

Task definitions (kV, magnification, target resolution, tau, ...) come from ``mlm3.sem.score`` (S2_TASKS, S3_TASKS);
this file only adds how we acquire. Numbers marked "README" are from sem_3d_surface/README.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

STORES = {512: "512 * 384", 1024: "1024 * 768", 2048: "2048 * 1536"}


@dataclass
class S2Config:
    dof_um: float                 # depth of field at the target, 20 um aperture (README table)
    height_range_um: tuple        # heights the coarse scan searches, relative to the start WD (stub surface ~ 0)
    step_frac: float = 0.5        # fine-stack WD step as a fraction of the depth of field
    margin_um: float = 1.0        # extra range beyond the coarse estimate, each side
    scan_rate: int = 3            # 0-15; 3 = ~1.5 s instrument time per 2048 x 1536 frame
    stack_store: int = 1024       # 1024: fast (twin ~4 s / frame, maps upsampled x2); 2048: full (~13 s / frame)
    coarse_store: int = 512       # store of the coarse scan that finds the height range
    coarse_scan_rate: int = 2
    focus_window_px: int = 15     # local window of the focus measure (pixels of the task store)
    fill_threshold: float = 0.3   # heights of pixels with lower DFF confidence are filled from their neighbours
    fill_sigma_px: float = 20.0   # (S2-a seed 3: height RMS 1.99 -> 1.03 um)
    max_frames: int = 25          # cap on the stack (the step grows if the range needs more)


S2_CONFIG = {
    "S2-a": S2Config(dof_um=4.0, height_range_um=(-6.0, 16.0)),
    "S2-b": S2Config(dof_um=2.0, height_range_um=(-6.0, 16.0)),
    "S2-c": S2Config(dof_um=33.0, height_range_um=(-20.0, 80.0), margin_um=5.0, focus_window_px=11),
    "S2-d": S2Config(dof_um=7.0, height_range_um=(-20.0, 80.0), margin_um=3.0),
}


@dataclass
class S3Config:
    kv: float = 5.0
    aperture_um: float = 20.0     # the twin starts at 60 um (smaller depth of field); no aperture rule in S3
    store: int = 512              # 512: fast (twin ~1-3 s per 3-D frame); 1024 / 2048 for small tau (S3-a, S3-d)
    field_factor: float = 1.3     # field width / ROI width
    scan_rate: int = 3
    views: list = field(default_factory=lambda: [(0, 0), (30, 0), (60, 0)])   # (tilt, rotation) deg; add (45, 90) ...
    relief_um: float = 1.0        # expected height range of the specimen in the ROI (guess)
    step_um: float = 0.25         # WD step of each view's focus stack
    focus_sweep_um: float = 8.0   # half range of the initial focus-correction sweep
    focus_window_px: int = 9
    min_confidence: float = 0.15  # drop pixels whose focus peak is weak (0..1, relative)
    voxel_nm: float = 0.0         # downsample the fused cloud (0: tau / 2)
    max_frames_per_view: int = 12  # the step grows if a view's depth range needs more


S3_CONFIG = {
    "S3-a": S3Config(relief_um=0.6, step_um=0.15),
    "S3-b": S3Config(relief_um=10.0, step_um=1.5, kv=15.0),
    "S3-c": S3Config(relief_um=5.0, step_um=0.75),
    "S3-d": S3Config(relief_um=1.2, step_um=0.2),
}


def s2_config(task: str, **overrides) -> S2Config:
    return replace(S2_CONFIG[task], **overrides)


def s3_config(task: str, **overrides) -> S3Config:
    return replace(S3_CONFIG[task], **overrides)
