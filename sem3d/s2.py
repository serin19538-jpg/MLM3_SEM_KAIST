"""S2 baseline: coarse focus scan -> focus stack -> depth from focus -> all-in-focus image, WD map, height map.

Deliverables (README): the all-in-focus image, the WD (as SmartSEM reports it) at which every pixel was recorded,
and a height map (um), on the task field (2048 x 1536, the last grabbed frame).

Two modes (``S2Config.stack_store``):
  * 2048 (full): the stack is taken at the task store; every pixel comes from a full-resolution frame.
  * 1024 (fast, default): the stack is taken at 1024 x 768 over the same field (4x faster on the twin), the maps are
    upsampled x2, and one final 2048 frame is grabbed at the median WD as the scored field. The all-in-focus image
    is then the upsampled 1024 one: good for development, use full mode for the final deliverable.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import median_filter, zoom

from . import env  # noqa: F401
from mlm3.sem.score import S2_TASKS, score_s2  # noqa: E402

from .config import s2_config, S2Config
from .focus import focus_volume, depth_from_focus, all_in_focus, tile_best_focus, fill_low_confidence
from .geometry import height_from_wd
from .instrument import Microscope, frames_to_array
from .results import run_dir, record

TASK_SHAPE = (1536, 2048)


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


def to_task_grid(a: np.ndarray, nearest: bool = False) -> np.ndarray:
    """Upsample a map of the stack store to the task frame (2048 x 1536)."""
    if a.shape == TASK_SHAPE:
        return a
    f = (TASK_SHAPE[0] / a.shape[0], TASK_SHAPE[1] / a.shape[1])
    return zoom(a, f, order=0 if nearest else 1)


def run_s2(task: str, seed: int = 3, backend: str = "edmore", cfg: S2Config = None, tag: str = "",
           score: bool = True, save_stack: bool = False, verbose: bool = True) -> dict:
    """One S2 run. Returns the result dict (score on practice seeds) and writes outputs/<task>_seed<seed>[_tag]/.
    ``save_stack``: also save the raw coarse and fine stacks (after scoring, so the score's clock does not see it)."""
    T = S2_TASKS[task]
    cfg = cfg or s2_config(task)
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

    # 1. where is the surface?
    coarse = {} if save_stack else None
    lo, hi = coarse_range(m, cfg, T["mag"], wd_start, keep=coarse)
    mark("coarse")

    # 2. focus stack over that range
    m.set_scan(store=cfg.stack_store, mag=T["mag"], scan_rate=cfg.scan_rate)
    wds = stack_wds(lo, hi, cfg)
    m.log("stack: %d frames at %d px, step %.2f um" % (len(wds), cfg.stack_store, abs(wds[1] - wds[0]) * 1e6))
    stack = frames_to_array(m.stack(wds))
    mark("stack")

    # 3. depth from focus (window in pixels of the stack store)
    win = max(3, int(round(cfg.focus_window_px * cfg.stack_store / 2048)) | 1)
    k, wd_cont, conf = depth_from_focus(focus_volume(stack, win), wds)
    height = median_filter(height_from_wd(wd_cont, wd_start), 5)
    height = fill_low_confidence(height, conf, cfg.fill_threshold, cfg.fill_sigma_px * cfg.stack_store / 2048)
    image = all_in_focus(stack, k)
    mark("dff")

    # 4. maps on the task grid; the scored field must be the last grabbed frame (task store and magnification)
    height_um, k2, conf2 = to_task_grid(height), to_task_grid(k, nearest=True), to_task_grid(conf)
    image2 = to_task_grid(image)
    focus_wd_mm = wds[k2] * 1e3
    if cfg.stack_store != 2048:
        m.set_scan(store=2048, mag=T["mag"], scan_rate=cfg.scan_rate)
        m.set_wd(float(np.median(wds[k])))
        m.grab()
    t_instr = m.clock_s

    out = run_dir(task, seed, tag)
    np.savez_compressed(out / "s2_deliverable.npz", image=image2.astype(np.uint8), focus_wd_mm=focus_wd_mm,
                        height_um=height_um.astype(np.float32), confidence=conf2)
    preview(out / "s2_preview.png", image2, height_um, conf2)
    mark("saved")

    res = dict(task=task, seed=seed, backend=m.session.backend,
               method="dff-%d" % cfg.stack_store + (":" + tag if tag else ""),
               frames=m.n_frames, acq_time_s=t_instr, time_s=t_instr, wall_s=time.time() - wall0)
    if score and seed < 1000:
        sc = score_s2(m.session, height_um, focus_wd_mm)
        res.update({k_: sc[k_] for k_ in ("score", "in_focus_fraction", "height_rms_nm", "aperture_um", "time_s")})
    mark("scored")
    res["phases"] = phases
    if save_stack:                          # after scoring: raw frames for offline replay and diagnosis
        np.savez_compressed(out / "stack.npz", stack=stack.astype(np.uint8), wds_m=wds, wd_start_m=wd_start,
                            stack_store=cfg.stack_store, focus_window_px=win, **coarse)
    m.log("done: %s" % {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in res.items() if k_ != "phases"})
    res = record(out, res)
    res["outputs"] = dict(image=image2, height_um=height_um, focus_wd_mm=focus_wd_mm, confidence=conf2, dir=str(out),
                          microscope=m, wds_m=wds, wd_start_m=wd_start)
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
