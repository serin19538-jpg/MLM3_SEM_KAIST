"""Offline replay of S2 runs: the pipeline's stages on saved frames, without a microscope.

    load_run(dir)            the saved stack (stack.npz of run_s2(save_stack=True)) as an Acquisition + its result
    replay(dir, cfg, task)   stages 3-5 again on that stack; F, height RMS, simulated time and score against truth.npz
    compare(dv, dir)         is a deliverable equal, array by array, to the one the run saved?
    StackMicroscope(dir)     serves the nearest saved frame for a requested WD, to try range and frame plans (stages 1-2)

Practice seeds only, and never part of a scored run: ``replay`` evaluates against the truth. The stages themselves
get the acquisition and the settings, nothing else.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .aif import compose
from .config import S2Config, STORES, s2_config
from .focus import focus_stage
from .fusion import estimate_height
from .instrument import Frame, scan_time_s
from .s2_types import Acquisition, Deliverable, GroundReference, RangePlan

SCORER_S = 1.0                     # score_s2's own time before it reads the clock (0.7-1.0 s in the seed-3 runs)


def load_info(run_dir) -> dict:
    """The run's result.json ({} if there is none)."""
    f = Path(run_dir) / "result.json"
    return json.loads(f.read_text()) if f.exists() else {}      # same default encoding as results.record writes


def load_run(run_dir):
    """``(Acquisition, info)`` of a saved run; ``info``: see load_info."""
    d = Path(run_dir)
    with np.load(d / "stack.npz") as z:
        ground = None
        if "ground_image" in z:
            ground = GroundReference(z["ground_image"].astype(np.float32), float(z["ground_wd_m"]), z["sphere_mask"])
        acq = Acquisition(stack=z["stack"].astype(np.float32), wds_m=z["wds_m"], wd_start_m=float(z["wd_start_m"]),
                          store=int(z["stack_store"]), survey=z.get("coarse_stack"), survey_wds_m=z.get("coarse_wds_m"),
                          ground=ground)
    return acq, load_info(d)


def replay(run_dir, cfg: S2Config = None, task: str = None) -> dict:
    """Stages 3-5 on the saved stack of ``run_dir`` with ``cfg`` (default: the task's settings).

    ``time_s`` is simulated: the run's clock at the end of its stack (setup + coarse + stack) + the wall time of
    stages 3-5 on this machine now + SCORER_S; the deliverable counts as saved after scoring. F, RMS and score are
    added when the run has a truth.npz. The result holds the Deliverable and the HeightEstimate under "outputs"."""
    acq, info = load_run(run_dir)
    task = task or info["task"]
    cfg = cfg or s2_config(task)
    wds = np.asarray(acq.wds_m)
    rp = RangePlan(wd_start_m=acq.wd_start_m, lo_m=float(wds.min()), hi_m=float(wds.max()), wds_m=wds,
                   store=acq.store, scan_rate=cfg.scan_rate, window_half_um=cfg.dof_um / 2)
    t = [time.perf_counter()]
    fd = focus_stage(acq, cfg)
    t.append(time.perf_counter())
    he = estimate_height(acq, fd, cfg, task)
    t.append(time.perf_counter())
    dv = compose(acq, fd, he, rp, cfg)
    t.append(time.perf_counter())
    stages = dict(zip(("focus", "height", "aif"), np.diff(t).tolist()))
    ph = info.get("phases") or {}
    t_acq = float(ph["stack"][0]) if "stack" in ph else float(info.get("acq_time_s", 0.0))
    res = dict(task=task, seed=info.get("seed"), run=Path(run_dir).name, frames=len(wds) + int(acq.ground is not None), acq_s=t_acq,
               compute_s=t[-1] - t[0], stages_s=stages, time_s=t_acq + (t[-1] - t[0]) + SCORER_S)
    truth = Path(run_dir) / "truth.npz"
    if truth.exists():
        res.update(_evaluate(dv, truth, task, res["time_s"]))
    res["outputs"] = dict(deliverable=dv, height=he)
    return res


def _evaluate(dv: Deliverable, truth_npz, task: str, time_s: float) -> dict:
    from . import diagnostics                      # the only place a replay reads the truth
    from mlm3.sem.score import S2_TASKS
    with np.load(truth_npz) as z:
        truth = {k: z[k] for k in ("wd_true_m", "wd_offset_m", "probe_grid_m", "probe_d50_m")}
    return diagnostics.evaluate(dv.height_um, dv.focus_wd_mm, truth, S2_TASKS[task]["target_nm"], time_s)


def compare(dv: Deliverable, run_dir) -> dict:
    """Per array: is ``dv``, as it would be saved, exactly the run's s2_deliverable.npz?"""
    with np.load(Path(run_dir) / "s2_deliverable.npz") as z:
        return dict(image=np.array_equal(dv.image.astype(np.uint8), z["image"]),
                    focus_wd_mm=np.array_equal(dv.focus_wd_mm, z["focus_wd_mm"]),
                    height_um=np.array_equal(dv.height_um.astype(np.float32), z["height_um"]),
                    confidence=np.array_equal(dv.confidence, z["confidence"]))


class StackMicroscope:
    """The part of instrument.Microscope that stages 1-2 use, on the saved stack of one run: a grab returns the frame
    whose WD is nearest to the one set. ``clock_s`` advances by the scan time only (not by compute time).

    Limits: one field (the saved one; other magnifications are refused), and a smaller store takes every n-th pixel
    of the saved frame, whose noise is that of the saved scan rate. ``max_wd_error_um`` is the largest distance so
    far between a requested and a served WD: a plan is only tested where the saved stack is dense enough."""

    def __init__(self, run_dir, mag: float = None, verbose: bool = False):
        with np.load(Path(run_dir) / "stack.npz") as z:
            self._stack, self._wds, wd_start = z["stack"], np.asarray(z["wds_m"], float), float(z["wd_start_m"])
        self.mag, self.verbose = mag, verbose
        self.wd_m = wd_start
        self.store, self.scan_rate = self._stack.shape[2], 3
        self.clock_s = 0.0
        self.n_frames = 0
        self.max_wd_error_um = 0.0

    def log(self, msg):
        if self.verbose:
            print("[replay | t=%6.1f s] %s" % (self.clock_s, msg), flush=True)

    def set_scan(self, store: int = None, mag: float = None, scan_rate: int = None):
        if store is not None:
            if store not in STORES or store > self._stack.shape[2]:
                raise ValueError("store %r: the saved stack is %d px wide" % (store, self._stack.shape[2]))
            self.store = store
        if mag is not None:
            if self.mag is not None and abs(mag / self.mag - 1) > 1e-6:
                raise ValueError("the saved stack is one field, magnification %g" % self.mag)
            self.mag = mag
        if scan_rate is not None:
            self.scan_rate = int(scan_rate)

    def set_wd(self, wd_m: float):
        self.wd_m = float(wd_m)

    def grab(self) -> Frame:
        i = int(np.argmin(np.abs(self._wds - self.wd_m)))
        self.max_wd_error_um = max(self.max_wd_error_um, abs(self._wds[i] - self.wd_m) * 1e6)
        n = self._stack.shape[2] // self.store
        self.clock_s += scan_time_s(self.store, self.scan_rate)
        self.n_frames += 1
        return Frame(self._stack[i, ::n, ::n].astype(np.float32), float(self._wds[i]), float("nan"), (0.0, 0.0), 0.0,
                     0.0, self.clock_s)

    def stack(self, wds_m) -> list:
        out = []
        for wd in wds_m:
            self.set_wd(wd)
            out.append(self.grab())
        return out
