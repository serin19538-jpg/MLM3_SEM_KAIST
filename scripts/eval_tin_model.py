"""Evaluate the tin sphere model (sem3d/tin_model.py) on the frames of saved S2-a / S2-b runs. Analysis only: reads the
truth of practice seeds; never part of a scored run.

    python scripts/eval_tin_model.py --run outputs/S2-a_seed3_diag2048
    python scripts/eval_tin_model.py --run outputs/S2-?_seed?_diag2048 --image frame:5 --r-bias 0.0 --plot out_dir

Builds the height map from one image (the delivered image, frame k of the stack, or survey frame k) and prints one line
per run: scorer-equivalent height RMS (all / C / Sn, nm), the mask's IoU with the true tin, balls found / missed / extra
(truth: one sphere fitted to every isolated tin component of more than 2000 px), radius and centre errors (um, median
and spread over the matched balls), and the compute time.
"""
import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sem3d import tin_model as tm  # noqa: E402
from sem3d.diagnostics import scorer_rms_nm  # noqa: E402


def load_image(run: Path, which: str, shape) -> np.ndarray:
    kind, _, k = which.partition(":")
    if kind == "deliverable":
        with np.load(run / "s2_deliverable.npz") as z:
            return z["image"].astype(np.float32)
    with np.load(run / "stack.npz") as z:
        img = z["stack" if kind == "frame" else "coarse_stack"][int(k)].astype(np.float32)
    f = shape[1] // img.shape[1]
    return np.repeat(np.repeat(img, f, 0), f, 1) if f > 1 else img


def truth_balls(h, tin, px, min_px=2000):
    """(cx, cy, R, zc) in px of every tin component that one sphere explains (fit residual < 5 % of R), and the rest."""
    floor = float(np.median(h[~tin]))
    lab, n = ndi.label(tin)
    one, other = [], []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == i
        npx = int(m.sum())
        if npx < min_px:
            continue
        y, x = np.nonzero(m)
        j = np.random.default_rng(0).choice(npx, min(npx, 4000), replace=False)
        y, x = y[j] + sl[0].start, x[j] + sl[1].start
        z = (h[y, x] - floor) / px
        r0 = math.sqrt(npx / math.pi)
        fun = lambda p: p[2] + np.sqrt(np.clip(p[3] ** 2 - (x - p[0]) ** 2 - (y - p[1]) ** 2, 0, None)) - z  # noqa: E731
        s = least_squares(fun, [x.mean(), y.mean(), r0, r0], loss="soft_l1", f_scale=2)
        b = (s.x[0], s.x[1], abs(s.x[3]), s.x[2])
        (one if np.median(np.abs(fun(s.x))) < 0.05 * b[2] else other).append(b)
    return one, other


def evaluate(run, which="deliverable", r_bias_um=None, plot=None, **kw):
    run = Path(run)
    with np.load(run / "truth.npz") as T:
        h = -T["wd_true_m"].astype(np.float64) * 1e6
        px = float(T["pixel_size_m"]) * 1e6
        names = [str(s) for s in T["materials"]]
        tin = T["material"] == names.index("Sn")
    img = load_image(run, which, h.shape)
    if r_bias_um is not None:
        kw["r_bias_um"] = r_bias_um
    t0 = time.perf_counter()
    model, balls = tm.tin_heights(img, px, **kw)
    dt = time.perf_counter() - t0
    mask = tm.segment_tin(img, px)
    one, other = truth_balls(h, tin, px)
    used, dr, dc, missed = set(), [], [], []
    for b in one:
        d = [math.hypot(a.cx_px - b[0], a.cy_px - b[1]) + abs(a.r_px - b[2]) for a in balls]
        j = int(np.argmin(d)) if d else -1
        if j >= 0 and d[j] < 0.4 * b[2]:
            used.add(j)
            dr.append((balls[j].r_px - b[2]) * px)
            dc.append(math.hypot(balls[j].cx_px - b[0], balls[j].cy_px - b[1]) * px)
        else:
            missed.append(b)
    err = model - h
    err -= err.mean()
    res = dict(run=run.name, image=which, rms=scorer_rms_nm(model, h), C=scorer_rms_nm(model, h, ~tin),
               Sn=scorer_rms_nm(model, h, tin), iou=float((mask & tin).sum() / (mask | tin).sum()), balls=len(balls),
               truth_single=len(one), truth_merged=len(other), found=len(used), dr_med=float(np.median(dr)),
               dr_std=float(np.std(dr)), dc_med=float(np.median(dc)), compute_s=dt, px_um=px)
    if plot:
        _plot(Path(plot), run.name + "_" + which.replace(":", ""), img, balls, missed, other, err)
    return res


def _plot(out, name, img, balls, missed, other, err):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(22, 8.5))
    ax[0].imshow(img, cmap="gray")
    for lst, col in ((balls, "y"), (missed, "r"), (other, "c")):
        for b in lst:
            x, y, r = (b.cx_px, b.cy_px, b.r_px) if hasattr(b, "cx_px") else b[:3]
            ax[0].add_patch(plt.Circle((x, y), r, fill=False, color=col, lw=0.7))
    ax[0].set_xlim(0, img.shape[1]); ax[0].set_ylim(img.shape[0], 0)
    im = ax[1].imshow(err, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax[1], label="height error (um)")
    fig.tight_layout(); fig.savefig(out / (name + ".png"), dpi=75); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs="+", required=True)
    p.add_argument("--image", default="deliverable", help="deliverable | frame:<k> | coarse:<k>")
    p.add_argument("--r-bias", type=float, default=None, help="um taken off every radius (default: the module's)")
    p.add_argument("--plot", default=None, help="folder for an overview PNG per run")
    p.add_argument("--json", default=None, help="write the results to this file")
    a = p.parse_args()
    rows = []
    print("%-24s %6s %6s %6s %6s %6s %11s %16s %7s %6s" % ("run", "RMS", "C", "Sn", "IoU", "balls", "found/truth",
                                                       "dR med+-std um", "dc um", "s"))
    for r in [r for pat in a.run for r in (sorted(glob.glob(pat)) or [pat])]:
        q = evaluate(r, a.image, a.r_bias, a.plot)
        rows.append(q)
        print("%-24s %6.0f %6.0f %6.0f %6.3f %6d %5d/%d+%dm %8.3f+-%.3f %7.3f %6.2f" % (
            q["run"], q["rms"], q["C"], q["Sn"], q["iou"], q["balls"], q["found"], q["truth_single"], q["truth_merged"],
            q["dr_med"], q["dr_std"], q["dc_med"], q["compute_s"]), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
