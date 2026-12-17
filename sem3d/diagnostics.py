"""S2 diagnosis against the truth of practice seeds: where the height error and the out-of-focus pixels come from.

Analysis only. It needs the truth (``last_truth``) and the probe model (``TwinProbe``), read AFTER a run has been
scored (scripts/diagnose_s2.py), so it never touches a scored pipeline: s2.py must not import this module.

What it measures, for one run (all heights in um, RMS as score_s2 computes it: error minus its mean):
  * the twin's depth bins: the blur of option A is rendered in at most 10 equal bins of true WD between the 0.5 and
    99.5 percentiles of the frame (sem_twin/imaging.py, _depth_blur), so blur alone cannot place a pixel inside its
    bin. ``floors`` gives the RMS of ideal per-pixel answers: the mean height of the pixel's bin (the best any
    blur-only per-pixel estimate can do), the bin centre, and the nearest stack frame;
  * the delivered height map and the DFF variants recomputed from the saved stack (frame only, sub-frame peak,
    + median, + low-confidence fill = the pipeline), broken down by bin error, material, steep slopes, confidence;
  * the in-focus fraction: the probe's in-focus window at the scoring state, the best fraction the stack's frames
    allow (each pixel from its best frame), and why the failing pixels fail (no frame in focus vs a wrong frame);
  * the time: instrument clock and wall time per phase.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import median_filter

from .focus import focus_volume, depth_from_focus, fill_low_confidence
from .geometry import height_from_wd

MAX_BINS = 10            # sem_twin.imaging._depth_blur(max_bins=10)
SPREAD_STEP = 1.3        # one bin per factor 1.3 of probe size over the frame's depth range


# ------------------------------------------------------------------ scoring and bins
def scorer_rms_nm(h_um, h_true_um, mask=None) -> float:
    """Height RMS (nm) as score_s2 computes it: error minus its mean over the whole frame. With ``mask``, the RMS
    over the masked pixels of the same (globally offset-corrected) error."""
    err = np.asarray(h_um, float) - h_true_um
    err = err - np.nanmean(err)
    if mask is not None:
        err = err[mask]
    return float(np.sqrt(np.nanmean(err ** 2)) * 1e3) if err.size else float("nan")


def scorer_in_focus(focus_wd_mm, wd_true_m, wd_offset_m, probe_grid_m, probe_d50_m, target_nm) -> float:
    """In-focus fraction as score_s2 computes it: the probe d50 on 25 defocus values between the smallest and the
    largest defocus of the map, linearly interpolated per pixel. The d50 at those 25 values comes from the saved
    TwinProbe curve (truth.npz, 401 points) instead of a new TwinProbe call."""
    wd_true = np.asarray(wd_true_m, float)
    dfoc = np.asarray(focus_wd_mm, float) * 1e-3 + float(wd_offset_m) - wd_true
    grid = np.linspace(np.nanmin(dfoc), np.nanmax(dfoc), 25)
    if grid[0] < probe_grid_m[0] or grid[-1] > probe_grid_m[-1]:
        raise ValueError("defocus %.1f ... %.1f um is outside the saved probe curve" % (grid[0] * 1e6, grid[-1] * 1e6))
    d = np.interp(grid, probe_grid_m, np.asarray(probe_d50_m, float)) * 1e9
    return float(np.mean(np.interp(dfoc, grid, d) <= target_nm))


def s2_score(in_focus: float, rms_nm: float, time_s: float) -> float:
    """The S2 score (aperture of 20 um or larger)."""
    return in_focus / (1 + rms_nm / 100.0) / (1 + time_s / 600.0)


def evaluate(height_um, focus_wd_mm, truth, target_nm, time_s) -> dict:
    """F, height RMS and score of a delivered height and WD map, as score_s2 computes them. ``truth``: the run's
    truth.npz (scripts/diagnose_s2.py saves it after scoring)."""
    f = scorer_in_focus(focus_wd_mm, truth["wd_true_m"], truth["wd_offset_m"], truth["probe_grid_m"],
                        truth["probe_d50_m"], target_nm)
    rms = scorer_rms_nm(height_um, -np.asarray(truth["wd_true_m"], float) * 1e6)
    return dict(in_focus_fraction=f, height_rms_nm=rms, time_s=float(time_s), score=s2_score(f, rms, time_s))


def depth_range(wd_true):
    """The WD range the twin bins (0.5 and 99.5 percentiles of the frame's true WD)."""
    lo, hi = np.percentile(wd_true, [0.5, 99.5])
    return float(lo), float(hi)


def bin_index(wd, lo, hi, nb):
    edges = np.linspace(lo, hi, nb + 1)
    return np.clip(np.searchsorted(edges, wd, side="right") - 1, 0, nb - 1), edges


def frame_nb(wd_set, lo, hi, d50_at) -> int:
    """Bins of one frame as _depth_blur picks them, from the probe size at the near, far and middle depth.
    Approximation: the twin compares the larger PSF sigma, TwinProbe gives d50 (their geometric mean)."""
    s = [d50_at(wd_set - lo), d50_at(wd_set - hi), d50_at(wd_set - 0.5 * (lo + hi))]
    spread = max(s) / max(min(s), 1e-15)
    if spread < SPREAD_STEP:
        return 1
    return int(min(MAX_BINS, max(2, math.ceil(math.log(spread) / math.log(SPREAD_STEP)))))


def joint_key(wd_true, lo, hi, nbs):
    """Pixels the stack's blur cannot tell apart share a key: same bin in every frame (bins depend only on nb)."""
    key = np.zeros(wd_true.shape, np.int64)
    for nb in sorted({int(n) for n in nbs if n >= 2}):
        w, _ = bin_index(wd_true, lo, hi, nb)
        key = key * (MAX_BINS + 1) + w
    return key


def group_mean(values, key):
    u, inv = np.unique(key.ravel(), return_inverse=True)
    s = np.bincount(inv, weights=values.ravel())
    c = np.bincount(inv)
    return (s / c)[inv].reshape(values.shape)


# ------------------------------------------------------------------ the diagnosis
def dff_variants(stack, wds_m, wd_start_m, window, fill_threshold, fill_sigma_px):
    """The pipeline's DFF steps, recomputed from the raw stack (s2.py, step 3)."""
    k, wd_cont, conf = depth_from_focus(focus_volume(stack, window), wds_m)
    v = {"frame": height_from_wd(np.asarray(wds_m)[k], wd_start_m),
         "subframe": height_from_wd(wd_cont, wd_start_m)}
    v["median5"] = median_filter(v["subframe"], 5)
    v["pipeline"] = fill_low_confidence(v["median5"], conf, fill_threshold, fill_sigma_px)
    return v, k, conf


def diagnose(stack, wds_m, wd_start_m, height_um, focus_wd_mm, truth, probe_grid_m, probe_d50_m, target_nm,
             window=15, fill_threshold=0.3, fill_sigma_px=20.0, phases=None, coarse=None) -> tuple:
    """Returns (report dict, maps dict for figures)."""
    wds_m = np.asarray(wds_m, float)
    wd_true = np.asarray(truth["wd_true_m"], float)
    off = float(truth.get("wd_offset_m", 0.0))
    h_true = -wd_true * 1e6                                    # um up to an offset, as the scorer
    grid, d50 = np.asarray(probe_grid_m, float), np.asarray(probe_d50_m, float)
    log_d50 = np.log(d50)
    d50_at = lambda dz: float(np.exp(np.interp(dz, grid, log_d50)))
    rep = {}

    # --- scene and the twin's depth bins
    lo, hi = depth_range(wd_true)
    nbs = [frame_nb(w + off, lo, hi, d50_at) for w in wds_m]
    which, edges = bin_index(wd_true, lo, hi, MAX_BINS)
    occ = np.bincount(which.ravel(), minlength=MAX_BINS) / which.size
    rep["scene"] = dict(relief_um=(hi - lo) * 1e6, full_range_um=float(np.ptp(wd_true) * 1e6),
                        bin_width_nm=(hi - lo) / MAX_BINS * 1e9, frame_bins=nbs,
                        bin_occupancy=[round(float(o), 4) for o in occ])
    mat = np.asarray(truth.get("material", np.zeros_like(which)))
    names = list(truth.get("materials", []))
    rep["scene"]["materials"] = {(names[i] if i < len(names) else str(i)): round(float(np.mean(mat == i)), 4)
                                 for i in np.unique(mat)}

    # --- ideal answers (floors)
    key = joint_key(wd_true, lo, hi, nbs)
    nearest = np.zeros(wd_true.shape, np.int64)
    best_d = np.full(wd_true.shape, np.inf)
    for i, w in enumerate(wds_m):
        d = np.abs(w + off - wd_true)
        nearest[d < best_d] = i
        best_d = np.minimum(best_d, d)
    centre = 0.5 * (edges[:-1] + edges[1:])
    rep["floors_nm"] = dict(
        bin_mean_10=scorer_rms_nm(group_mean(h_true, which), h_true),
        bin_mean_joint=scorer_rms_nm(group_mean(h_true, key), h_true),
        bin_centre=scorer_rms_nm(-centre[which] * 1e6, h_true),
        nearest_frame=scorer_rms_nm(-(wds_m[nearest] + off) * 1e6, h_true))

    # --- delivered map and DFF variants
    variants, k, conf = dff_variants(stack, wds_m, wd_start_m, window, fill_threshold, fill_sigma_px)
    rep["rms_nm"] = {name: scorer_rms_nm(v, h_true) for name, v in variants.items()}
    rep["rms_nm"]["delivered"] = scorer_rms_nm(height_um, h_true)
    err = np.asarray(height_um, float) - h_true
    err -= np.nanmean(err)
    mse = np.nanmean(err ** 2)

    def part(mask):
        m = mask & np.isfinite(err)
        return dict(fraction=round(float(m.mean()), 4), rms_nm=round(float(np.sqrt(np.mean(err[m] ** 2)) * 1e3), 1)
                    if m.any() else None, mse_share=round(float(np.sum(err[m] ** 2) / (mse * err.size)), 4))

    db = np.abs(err) / ((hi - lo) / MAX_BINS * 1e6)            # error in bin widths (after the offset)
    rep["by_bin_error"] = {"<0.5": part(db < 0.5), "0.5-1.5": part((db >= 0.5) & (db < 1.5)),
                           "1.5-3.5": part((db >= 1.5) & (db < 3.5)), ">=3.5": part(db >= 3.5)}
    rep["by_material"] = {(names[i] if i < len(names) else str(i)): part(mat == i) for i in np.unique(mat)}
    px_um = float(truth.get("pixel_size_m", 1e-8)) * 1e6
    gy, gx = np.gradient(h_true, px_um)
    slope = np.hypot(gx, gy)
    rep["by_slope"] = {"<0.3": part(slope < 0.3), "0.3-1": part((slope >= 0.3) & (slope < 1)), ">=1": part(slope >= 1)}
    rep["by_confidence"] = {"filled (<%.2f)" % fill_threshold: part(conf < fill_threshold),
                            "kept": part(conf >= fill_threshold)}
    per_bin = []
    for j in range(MAX_BINS):
        s = which == j
        if not s.any():
            continue
        e = err[s]
        per_bin.append(dict(bin=j, fraction=round(float(s.mean()), 4), true_um=round(float(h_true[s].mean()), 3),
                            mean_err_nm=round(float(np.nanmean(e)) * 1e3, 1),
                            rms_nm=round(float(np.sqrt(np.nanmean(e ** 2))) * 1e3, 1)))
    rep["per_bin"] = per_bin

    # --- in focus
    # in focus: probe d50 at the defocus of the pixel's frame (reported WD + offset - surface) within the target, from
    # a dense TwinProbe curve. With astigmatism the d50 has a local maximum at zero defocus, which can exceed the
    # target: the in-focus defocus is then two intervals, not one window.
    good = d50 * 1e9 <= target_nm
    starts = np.flatnonzero(good & ~np.r_[False, good[:-1]])
    ends = np.flatnonzero(good & ~np.r_[good[1:], False])
    rep["focus"] = dict(target_nm=target_nm, d50_at_focus_nm=d50_at(0.0) * 1e9,
                        d50_min_nm=float(d50.min() * 1e9), d50_min_at_um=float(grid[np.argmin(d50)] * 1e6),
                        windows_um=[[float(grid[a] * 1e6), float(grid[b] * 1e6)] for a, b in zip(starts, ends)])
    in_win = lambda dz: np.exp(np.interp(dz, grid, log_d50)) * 1e9 <= target_nm
    dfoc = np.asarray(focus_wd_mm, float) * 1e-3 + off - wd_true
    ok = in_win(dfoc)
    covered = np.zeros(wd_true.shape, bool)
    for w in wds_m:
        covered |= in_win(w + off - wd_true)
    stack_lo, stack_hi = wds_m.min() + off, wds_m.max() + off
    rep["focus"].update(in_focus=float(ok.mean()), best_possible_with_stack=float(covered.mean()),
                        fail_no_frame_in_focus=float((~covered).mean()), fail_wrong_frame=float((covered & ~ok).mean()),
                        truth_outside_stack_range=float(((wd_true < stack_lo) | (wd_true > stack_hi)).mean()),
                        stack_range_um=[(stack_lo - lo) * 1e6, (stack_hi - lo) * 1e6],
                        truth_range_um=[0.0, (hi - lo) * 1e6])
    fr = np.abs(k - nearest)
    rep["focus"]["frames_off_from_nearest"] = {"0": float((fr == 0).mean()), "1": float((fr == 1).mean()),
                                               ">=2": float((fr >= 2).mean())}

    # --- coarse scan (range finder)
    if coarse is not None and "coarse_best_m" in coarse:
        best, contrast = np.asarray(coarse["coarse_best_m"]), np.asarray(coarse["coarse_contrast"])
        ty, tx = best.shape
        H, W = wd_true.shape
        tile_true = np.array([[np.median(wd_true[i * H // ty:(i + 1) * H // ty, j * W // tx:(j + 1) * W // tx])
                               for j in range(tx)] for i in range(ty)])
        okc = contrast > 1.15
        rep["coarse"] = dict(tiles_with_texture=int(okc.sum()), tiles=int(okc.size),
                             contrast_median=float(np.median(contrast)),
                             tile_error_um_median=float(np.median(np.abs(best - tile_true - off)) * 1e6),
                             tile_error_um_max=float(np.max(np.abs(best - tile_true - off)) * 1e6))
    if phases:
        rep["phases"] = phases

    maps = dict(h_true=h_true - np.nanmean(h_true), h_est=np.asarray(height_um) - np.nanmean(height_um),
                err=err, bins=which, bin_err=db, in_focus=ok, covered=covered, conf=conf)
    return rep, maps


def figure(path, maps, title=""):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    lim = np.nanpercentile(np.abs(maps["h_true"]), 99.5)
    panels = [("true height (um)", maps["h_true"], dict(cmap="viridis", vmin=-lim, vmax=lim)),
              ("delivered height (um)", maps["h_est"], dict(cmap="viridis", vmin=-lim, vmax=lim)),
              ("height error (um)", maps["err"], dict(cmap="RdBu_r", vmin=-2, vmax=2)),
              ("twin depth bin (true)", maps["bins"], dict(cmap="tab10", vmin=-0.5, vmax=9.5)),
              ("|error| in bin widths", np.minimum(maps["bin_err"], 5), dict(cmap="magma", vmin=0, vmax=5)),
              ("in focus (white) / no frame in focus (grey)",
               np.where(maps["in_focus"], 1.0, np.where(maps["covered"], 0.0, 0.5)), dict(cmap="gray", vmin=0, vmax=1))]
    for a, (t, im, kw) in zip(ax.ravel(), panels):
        h = a.imshow(im, **kw)
        a.set_title(t)
        a.axis("off")
        plt.colorbar(h, ax=a, fraction=0.035)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def summary(rep) -> str:
    s, f, r = rep["scene"], rep["focus"], rep["rms_nm"]
    lines = ["relief %.2f um (full %.2f), bin %.0f nm, frame bins %s" % (s["relief_um"], s["full_range_um"],
                                                                        s["bin_width_nm"], s["frame_bins"]),
             "floors (nm): " + ", ".join("%s %.0f" % kv for kv in rep["floors_nm"].items()),
             "RMS (nm): " + ", ".join("%s %.0f" % kv for kv in r.items()),
             "by bin error: " + ", ".join("%s: %s%% px, %s nm, %s%% of MSE" % (k_, round(v["fraction"] * 100, 1),
                                          v["rms_nm"], round(v["mse_share"] * 100, 1))
                                          for k_, v in rep["by_bin_error"].items()),
             "in focus %.3f (best with this stack %.3f; no frame in focus %.3f, wrong frame %.3f), in-focus defocus %s um,"
             " d50 at focus %.1f nm (min %.1f nm at %+.2f um)"
             % (f["in_focus"], f["best_possible_with_stack"], f["fail_no_frame_in_focus"], f["fail_wrong_frame"],
                [[round(a, 2), round(b, 2)] for a, b in f["windows_um"]], f["d50_at_focus_nm"], f["d50_min_nm"],
                f["d50_min_at_um"])]
    if "coarse" in rep:
        c = rep["coarse"]
        lines.append("coarse: %d/%d tiles pass, tile WD error median %.2f um, max %.2f um"
                     % (c["tiles_with_texture"], c["tiles"], c["tile_error_um_median"], c["tile_error_um_max"]))
    return "\n".join(lines)
