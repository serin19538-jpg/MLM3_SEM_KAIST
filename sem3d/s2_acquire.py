"""S2 stage 2: take the frames the plan asks for. The only stage besides the plan that drives the microscope.

``acquire`` grabs the focus stack at the planned WDs (store ``rp.store``, 2048 x 1536 for a deliverable) and returns
an Acquisition. ``grab_task_field`` is the extra full-store frame the fast 1024 mode needs at the end (the scored
field must be the last grabbed frame at the task store).
"""
from __future__ import annotations

from .config import S2Config
from .instrument import Microscope, frames_to_array
from .s2_types import Acquisition, GroundReference, RangePlan


def acquire(m: Microscope, cfg: S2Config, mag: float, rp: RangePlan, wd_start_m: float, survey: dict = None) -> Acquisition:
    """Stage 2: the focus stack over ``rp.wds_m`` (in that order; the last frame stays the last grabbed one)."""
    survey = survey or {}
    m.set_scan(store=rp.store, mag=mag, scan_rate=rp.scan_rate)
    ground = None
    particle_mask = rp.hints.get("sphere_mask")
    if particle_mask is not None:
        m.set_wd(rp.wd_start_m)
        frame = m.grab()
        ground = GroundReference(frame.image, frame.wd_m, particle_mask)
        wd_start_m = rp.wd_start_m
    wds = rp.wds_m
    m.log("stack: %d frames at %d px, step %.2f um" % (len(wds), rp.store, abs(wds[1] - wds[0]) * 1e6))
    stack = frames_to_array(m.stack(wds))
    return Acquisition(stack=stack, wds_m=wds, wd_start_m=wd_start_m, store=rp.store,
                       survey=survey.get("coarse_stack"), survey_wds_m=survey.get("coarse_wds_m"), ground=ground)


def grab_task_field(m: Microscope, cfg: S2Config, mag: float, wd_m: float):
    """One frame at the task store and ``wd_m``: the scored field after a stack taken at another store."""
    m.set_scan(store=2048, mag=mag, scan_rate=cfg.scan_rate)
    m.set_wd(float(wd_m))
    return m.grab()


__all__ = ["acquire", "grab_task_field"]
