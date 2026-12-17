"""Experiment 1 for S2: run the pipeline at full resolution (2048 x 1536 stack), score it, then read the truth and the
probe model to break the height error and the out-of-focus pixels down (sem3d/diagnostics.py). Practice seeds only.

    .venv/Scripts/python scripts/diagnose_s2.py --task S2-a --seed 3
    .venv/Scripts/python scripts/diagnose_s2.py --task all --seed 3
    .venv/Scripts/python scripts/diagnose_s2.py --replay outputs/S2-a_seed3_diag     # analysis only, saved files

Writes, next to the run's deliverable: stack.npz (raw coarse and fine stacks), truth.npz (truth and probe curve,
read after scoring), diagnosis.json and diagnosis.png. The score in results.csv is the pipeline's own: the truth is
read only after score_s2 has run, and the stack is saved after it too.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sem3d.config import s2_config  # noqa: E402
from sem3d import diagnostics as dg  # noqa: E402

TASKS = ["S2-a", "S2-b", "S2-c", "S2-d"]


def collect_truth(res, out: Path):
    """Truth of the last grabbed frame (the task field) and the probe's d50 against defocus at the scoring state."""
    m = res["outputs"]["microscope"]
    t = m.truth(("wd_true_m", "height_nm", "material"))
    wd_true = np.asarray(t["wd_true_m"], float)
    wds = np.asarray(res["outputs"]["wds_m"], float)
    off = float(t.get("wd_offset_m", 0.0))
    span = (wds.min() + off - wd_true.max(), wds.max() + off - wd_true.min())
    pad = 0.25 * (span[1] - span[0]) + 2e-6
    grid = np.linspace(span[0] - pad, span[1] + pad, 401)
    d50 = np.asarray(m.twin.TwinProbe(list(map(float, grid)))["d50_m"], float)
    np.savez_compressed(out / "truth.npz", wd_true_m=wd_true.astype(np.float32),
                        height_nm=np.asarray(t["height_nm"], np.float32), material=np.asarray(t["material"]),
                        materials=np.array(t.get("materials", [])), wd_offset_m=off,
                        pixel_size_m=float(t.get("pixel_size_m", 0.0)), probe_grid_m=grid, probe_d50_m=d50)


def analyse(out: Path, task: str):
    from mlm3.sem.score import S2_TASKS
    cfg = s2_config(task)
    S = np.load(out / "stack.npz")
    D = np.load(out / "s2_deliverable.npz")
    Tz = np.load(out / "truth.npz")
    truth = dict(wd_true_m=Tz["wd_true_m"], material=Tz["material"], materials=list(Tz["materials"]),
                 wd_offset_m=float(Tz["wd_offset_m"]), pixel_size_m=float(Tz["pixel_size_m"]))
    result = json.loads((out / "result.json").read_text())
    coarse = {k: S[k] for k in ("coarse_best_m", "coarse_contrast") if k in S.files}
    rep, maps = dg.diagnose(S["stack"], S["wds_m"], float(S["wd_start_m"]), D["height_um"], D["focus_wd_mm"], truth,
                            Tz["probe_grid_m"], Tz["probe_d50_m"], S2_TASKS[task]["target_nm"],
                            window=int(S["focus_window_px"]), fill_threshold=cfg.fill_threshold,
                            fill_sigma_px=cfg.fill_sigma_px * int(S["stack_store"]) / 2048,
                            phases=result.get("phases"), coarse=coarse or None)
    rep["run"] = {k: result.get(k) for k in ("task", "seed", "backend", "method", "git", "score", "in_focus_fraction",
                                             "height_rms_nm", "time_s", "frames", "wall_s")}
    (out / "diagnosis.json").write_text(json.dumps(dg_plain(rep), indent=2))
    dg.figure(out / "diagnosis.png", maps, "%s seed %s: score %.3f, F %.3f, RMS %.0f nm, t %.0f s"
              % (task, result.get("seed"), result.get("score", 0), result.get("in_focus_fraction", 0),
                 result.get("height_rms_nm", 0), result.get("time_s", 0)))
    print("== %s ==\n%s" % (out.name, dg.summary(rep)), flush=True)
    return rep


def dg_plain(x):
    if isinstance(x, dict):
        return {str(k): dg_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [dg_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="S2-a", help="S2-a ... S2-d, or all")
    p.add_argument("--seeds", "--seed", type=int, nargs="+", default=[3])
    p.add_argument("--backend", default="edmore", choices=["edmore", "harness"])
    p.add_argument("--tag", default="diag2048")
    p.add_argument("--replay", nargs="*", help="run folders to analyse again (no microscope)")
    a = p.parse_args()
    if a.replay:
        for d in a.replay:
            d = Path(d)
            analyse(d, json.loads((d / "result.json").read_text())["task"])
        return
    from sem3d.s2 import run_s2
    tasks = TASKS if a.task == "all" else [a.task]
    for t in tasks:
        for s in a.seeds:
            if s >= 1000:
                raise SystemExit("diagnosis reads the truth: practice seeds (< 1000) only")
            res = run_s2(t, s, a.backend, cfg=s2_config(t, stack_store=2048), tag=a.tag, save_stack=True)
            out = Path(res["outputs"]["dir"])
            collect_truth(res, out)
            analyse(out, t)


if __name__ == "__main__":
    main()
