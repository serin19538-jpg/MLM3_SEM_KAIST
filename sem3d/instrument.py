"""A thin layer over the organisers' session: the only module that talks to the microscope.

Everything goes through the SmartSEM calls (``twin.Get/Set/Execute/MoveStage/Grab``), so code built on this runs on
option A (EDMORE twin), option B (harness) and, except for ``truth``, on the real GeminiSEM 500.
Truth (``last_truth``) is for practice seeds (< 1000) only: never use it inside a pipeline that is scored.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import env  # noqa: F401  (puts mlm3 on the path)
from mlm3.sem import open_session, grab, last_truth, set_kv, image_angle_deg  # noqa: E402

from .config import STORES


@dataclass
class Frame:
    image: np.ndarray            # float32, as grabbed (0..255)
    wd_m: float                  # AP_WD as SmartSEM reports it when the frame was taken
    pixel_um: float
    stage_mm: tuple              # (x, y) mm
    tilt_deg: float
    rot_deg: float
    clock_s: float               # instrument time after the frame


@dataclass
class Microscope:
    task: str
    seed: int = 3
    backend: str = "edmore"      # "edmore" (option A: the twin, falls back to the harness if it is not running) or "harness"
    stage_errors: bool = False
    verbose: bool = True
    session: object = field(init=False)
    n_frames: int = field(init=False, default=0)

    def __post_init__(self):
        self.session = open_session(self.task, self.seed, prefer=self.backend, stage_errors=self.stage_errors)
        self._t_wall = time.time()

    # ------------------------------------------------------------------ basics
    @property
    def twin(self):
        return self.session.twin

    @property
    def clock_s(self) -> float:
        """Instrument time: what the score's 1 / (1 + t / T) uses."""
        return float(self.session.clock_s)

    def get(self, name):
        return self.twin.Get(name, 0)[1]

    def log(self, msg):
        if self.verbose:
            print("[%s seed %d | t=%6.1f s | wall %5.0f s] %s"
                  % (self.task, self.seed, self.clock_s, time.time() - self._t_wall, msg), flush=True)

    # ------------------------------------------------------------------ settings
    def set_kv(self, kv: float):
        if abs(float(self.get("AP_ACTUALKV")) - kv * 1e3) > 1.0:
            set_kv(self.twin, kv)

    def set_scan(self, store: int = None, mag: float = None, field_um: float = None, scan_rate: int = None):
        if store is not None:
            self.twin.Set("DP_IMAGE_STORE", STORES[store])
        if field_um is not None:
            mag = 1003.4e-3 / (field_um * 1e-6)
        if mag is not None:
            self.twin.Set("AP_MAG", float(mag))
        if scan_rate is not None:
            self.twin.Execute("CMD_SCANRATE%d" % int(scan_rate))

    def set_aperture(self, um: float = 20.0):
        """Aperture by size (um). The twin starts with 60 um, the harness with 20 um: always set it.
        S2 is scored only with 20 um or larger; a larger one shrinks the depth of field."""
        from mlm3.sem.column import CAL
        sizes = list(CAL["apertures_um"])
        self.twin.Set("DP_APERTURE", sizes.index(min(sizes, key=lambda s: abs(s - um))))
        got = float(self.get("AP_APERTURESIZE")) * 1e6
        if abs(got - um) > 0.5:
            raise RuntimeError("aperture %.0f um requested, %.0f um set" % (um, got))

    def set_detector(self, name="InLens", segment=None):
        self.twin.Set("DP_DETECTOR_TYPE", name)
        if segment:
            self.twin.Set("DP_ABSD_SEGMENT", segment)

    @property
    def wd_m(self) -> float:
        return float(self.get("AP_WD"))

    def set_wd(self, wd_m: float):
        self.twin.Set("AP_WD", float(wd_m))

    @property
    def nominal_stub_wd_m(self) -> float | None:
        """Calibrated EDMORE working distance for the flat stub at zero tilt."""
        if self.session.backend != "edmore":
            return None
        from mlm3.sem.api import Z_TOP_MM

        status, _, _, stage_z_m, tilt_deg, _, _ = self.twin.GetStagePosition()
        if status != 0 or abs(tilt_deg) > 0.01:
            return None
        return Z_TOP_MM * 1e-3 - stage_z_m

    @property
    def pixel_um(self) -> float:
        return float(self.get("AP_PIXEL_SIZE")) * 1e6

    @property
    def image_angle_deg(self) -> float:
        return float(image_angle_deg(self.twin))

    def stage(self):
        _, x, y, z, t, r, _m = self.twin.GetStagePosition()
        return x * 1e3, y * 1e3, z * 1e3, float(t), float(r)

    # ------------------------------------------------------------------ images
    def grab(self) -> Frame:
        img = grab(self.twin).astype(np.float32)
        self.n_frames += 1
        x, y, _z, t, r = self.stage()
        return Frame(img, self.wd_m, self.pixel_um, (x, y), t, r, self.clock_s)

    def stack(self, wds_m) -> list:
        """Frames at the given WDs (m), in the order given. The last frame stays the last grabbed one."""
        out = []
        for wd in wds_m:
            self.set_wd(wd)
            out.append(self.grab())
        return out

    # ------------------------------------------------------------------ S3 geometry
    def goto_view(self, tilt_deg: float, rot_deg: float = 0.0, wd_correction_m: float = 0.0) -> float:
        """Region centre under the beam at this tilt / rotation, WD on it (organisers' geometry). Returns the rise (um)."""
        return float(self.session.goto_region(tilt_deg, rot_deg, wd_correction_m=wd_correction_m))

    @property
    def wd0_m(self):
        """WD of the stub surface at the pivot as the session assumed it (set on the first goto_view)."""
        return self.session.wd0_m

    def pivot_mm(self):
        return self.session.pivot_mm()

    @property
    def roi_um(self):
        return self.session.roi_um

    # ------------------------------------------------------------------ practice only
    def truth(self, fields=None):
        """Truth of the last grabbed frame. Practice seeds only; never inside a scored pipeline."""
        if self.seed >= 1000:
            raise PermissionError("truth: practice seeds (< 1000) only")
        return last_truth(self.twin, fields)


def frames_to_array(frames) -> np.ndarray:
    return np.stack([f.image for f in frames]).astype(np.float32)


def scan_time_s(store: int, scan_rate: int) -> float:
    """Frame time (s) from the harness calibration, for planning."""
    from mlm3.sem.microscope import SEMCAL
    w, h = {512: (512, 384), 1024: (1024, 768), 2048: (2048, 1536)}[store]
    return h * (w * SEMCAL["scan_rate_dwell_s"][scan_rate] + SEMCAL["scan_line_overhead_s"][scan_rate])


__all__ = ["Microscope", "Frame", "frames_to_array", "scan_time_s"]
