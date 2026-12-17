"""Run S2 stages 3-5 again on saved stacks, without the microscope, and score the result against the saved truth.
Practice seeds only (runs of scripts/diagnose_s2.py: stack.npz, truth.npz, result.json).

    python scripts/replay_s2.py --run outputs/S2-a_seed3_diag2048
    python scripts/replay_s2.py --run outputs/S2-?_seed3_diag2048 --check
    python scripts/replay_s2.py --run outputs/S2-a_seed3_diag2048 --set dff.method=window_argmax fill_threshold=0.4

One line per run: F, height RMS, simulated time, score, and the same four numbers as the run recorded them (its own
time includes saving the deliverable if it was made before save_after_score). --check also says whether the
deliverable equals the saved one, array by array.
"""
import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sem3d.config import s2_config, apply_overrides  # noqa: E402
from sem3d.replay import compare, load_info, replay  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs="+", required=True, help="run folders (wildcards allowed)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="settings, as in scripts/run_s2.py")
    p.add_argument("--check", action="store_true", help="compare with the saved deliverable (np.array_equal)")
    a = p.parse_args()
    runs = [r for pat in a.run for r in (sorted(glob.glob(pat)) or [pat])]
    print("%-26s %6s %9s %7s %8s | %6s %9s %7s %8s | %s" % ("run", "F", "RMS nm", "t_sim", "score", "F", "RMS nm", "t",
                                                            "score", "compute s (focus / height / aif)"))
    ok = True
    for r in runs:
        old = load_info(r)
        res = replay(r, apply_overrides(s2_config(old["task"]), a.set), old["task"])
        dv = res.pop("outputs")["deliverable"]
        num = lambda d: "%6.4f %9.2f %7.2f %8.5f" % tuple(
            d.get(k, float("nan")) for k in ("in_focus_fraction", "height_rms_nm", "time_s", "score"))
        print("%-26s %s | %s | %s" % (res["run"], num(res), num(old),
                                      " / ".join("%.2f" % v for v in res["stages_s"].values())), flush=True)
        if a.check:
            eq = compare(dv, r)
            ok &= all(eq.values())
            print("    equal to the saved deliverable: " + ", ".join("%s %s" % kv for kv in eq.items()), flush=True)
        del dv
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
