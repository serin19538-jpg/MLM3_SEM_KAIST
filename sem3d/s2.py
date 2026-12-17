"""S2 pipeline: coarse focus scan -> focus stack -> depth from focus -> all-in-focus image, WD map, height map.

Deliverables (README): the all-in-focus image, the WD (as SmartSEM reports it) at which every pixel was recorded,
and a height map (um), on the task field (2048 x 1536, the last grabbed frame).

``run_s2`` only runs the stages in order and times them; each stage is its own module, and the stages hand each
other the dataclasses of sem3d/s2_types.py:

    1. s2_plan.plan            range and stack WDs   -> RangePlan
    2. s2_acquire.acquire      the focus stack       -> Acquisition
    3. focus.focus_stage       DFF                   -> FocusData
    4. fusion.estimate_height  one height map        -> HeightEstimate
    5. aif.compose             image, WD and height  -> Deliverable

Stages 3-5 are pure functions of the acquisition: sem3d/replay.py reruns them offline on a saved stack.
The stack is taken at 2048 x 1536 (``S2Config.stack_store``). 1024 still runs (stack at 1024 x 768, maps upsampled
x2, one final 2048 frame grabbed as the scored field) but is not a deliverable, and run_s2 warns.
"""
from __future__ import annotations

import time
import warnings

import numpy as np

from . import env  # noqa: F401
from mlm3.sem.score import S2_TASKS, score_s2  # noqa: E402

from .aif import compose, to_task_grid  # noqa: F401  (to_task_grid: kept importable from here)
from .config import s2_config, S2Config  # noqa: F401
from .focus import focus_stage
from .fusion import estimate_height
from .instrument import Microscope
from .results import run_dir, record
from .s2_acquire import acquire, grab_task_field
from .s2_plan import plan, coarse_range, stack_wds  # noqa: F401  (kept importable from here)
from .s2_types import TASK_SHAPE  # noqa: F401


def run_s2(task: str, seed: int = 3, backend: str = "edmore", cfg: S2Config = None, tag: str = "",
           score: bool = True, save_stack: bool = False, verbose: bool = True) -> dict:
    """One S2 run. Returns the result dict (score on practice seeds) and writes outputs/<task>_seed<seed>[_tag]/.
    ``save_stack``: also save the raw coarse and fine stacks (after scoring, so the score's clock does not see it).
    With ``cfg.save_after_score`` the deliverable and its preview are written after scoring too."""
    T = S2_TASKS[task]
    cfg = cfg or s2_config(task)
    if cfg.plan.method == "sphere_scout" and T["specimen"] != "tin_balls":
        raise ValueError("sphere_scout is only available for tin-ball tasks (S2-a and S2-b)")
    if cfg.stack_store != 2048:
        warnings.warn("S2 stack_store=%d: maps upsampled from %d px, not a deliverable (use 2048)"
                      % (cfg.stack_store, cfg.stack_store), stacklevel=2)
    wall0 = time.time()
    m = Microscope(task, seed, backend, verbose=verbose)
    phases = {}                             # phase -> [instrument clock (s), wall (s)] at its end

    def mark(name):
        phases[name] = [m.clock_s, time.time() - wall0]

    m.set_kv(T["eht_kv"])
    m.set_aperture(20.0)                    # full resolution; the depth of field in config.py is for 20 um
    m.set_detector("InLens")
    wd_start = m.wd_m
    mark("setup")
    if cfg.stack_store != 2048:
        m.log("WARNING: stack at %d px: not a deliverable, development only" % cfg.stack_store)

    rp, survey = plan(m, cfg, T["mag"], wd_start, keep_survey=save_stack)              # 1. where is the surface?
    mark("coarse")
    acq = acquire(m, cfg, T["mag"], rp, wd_start, survey)                              # 2. focus stack
    mark("stack")
    fd = focus_stage(acq, cfg)                                                         # 3. depth from focus
    he = estimate_height(acq, fd, cfg, task)                                           # 4. one height map
    dv = compose(acq, fd, he, rp, cfg)                                                 # 5. the deliverable
    mark("dff")

    # the scored field must be the last grabbed frame (task store and magnification)
    if cfg.stack_store != 2048:
        grab_task_field(m, cfg, T["mag"], float(np.median(acq.wds_m[fd.k])))
    t_instr = m.clock_s

    out = run_dir(task, seed, tag)

    def save():
        dv.save(out / "s2_deliverable.npz")
        preview(out / "s2_preview.png", dv.image, dv.height_um, dv.confidence)
        mark("saved")

    if not cfg.save_after_score:
        save()
    method = f"dff-{cfg.stack_store}" + ("-spheres" if acq.ground is not None else "")
    if cfg.tin.enabled and he.objects:
        method += "-tin"
    res = dict(task=task, seed=seed, backend=m.session.backend, method=method + (":" + tag if tag else ""),
               frames=m.n_frames, acq_time_s=t_instr, time_s=t_instr, wall_s=time.time() - wall0)
    if score and seed < 1000:
        sc = score_s2(m.session, dv.height_um, dv.focus_wd_mm)
        res.update({k_: sc[k_] for k_ in ("score", "in_focus_fraction", "height_rms_nm", "aperture_um", "time_s")})
    mark("scored")
    if cfg.save_after_score:                # after scoring: file I/O is not part of the method's time
        save()
    res["phases"] = phases
    if save_stack:                          # after scoring: raw frames for offline replay and diagnosis
        if acq.ground is not None:
            survey.update(ground_image=acq.ground.image.astype(np.uint8), ground_wd_m=acq.ground.wd_m,
                          sphere_mask=acq.ground.particle_mask)
        np.savez_compressed(out / "stack.npz", stack=acq.stack.astype(np.uint8), wds_m=acq.wds_m,
                            wd_start_m=acq.wd_start_m, stack_store=acq.store, focus_window_px=fd.window_px, **survey)
    m.log("done: %s" % {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in res.items() if k_ != "phases"})
    res = record(out, res)
    res["outputs"] = dict(image=dv.image, height_um=dv.height_um, focus_wd_mm=dv.focus_wd_mm,
                          confidence=dv.confidence, dir=str(out), microscope=m, wds_m=acq.wds_m, wd_start_m=acq.wd_start_m)
    return res


def preview(path, image, height, conf, show=False):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].imshow(image, cmap="gray", vmin=0, vmax=255); ax[0].set_title("all-in-focus")
    im = ax[1].imshow(height); ax[1].set_title("height (um)"); plt.colorbar(im, ax=ax[1])
    im = ax[2].imshow(conf, vmin=0, vmax=1); ax[2].set_title("DFF confidence"); plt.colorbar(im, ax=ax[2])
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=80)
    if show:
        plt.show()
    else:
        plt.close(fig)
