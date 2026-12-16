"""Run the S2 pipeline on one or all tasks and record the scores (outputs/results.csv).

    python scripts/run_s2.py --task S2-a --seed 3
    python scripts/run_s2.py --task all --seeds 3 4 5 --tag my-idea
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sem3d.s2 import run_s2  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--task", default="S2-a", help="S2-a ... S2-d, or all")
p.add_argument("--seeds", "--seed", type=int, nargs="+", default=[3])
p.add_argument("--backend", default="edmore", choices=["edmore", "harness"], help="edmore = option A (twin)")
p.add_argument("--tag", default="", help="label of this run (method / branch)")
p.add_argument("--save-stack", action="store_true", help="also save the raw focus stack (training data)")
a = p.parse_args()
tasks = ["S2-a", "S2-b", "S2-c", "S2-d"] if a.task == "all" else [a.task]
for t in tasks:
    for s in a.seeds:
        run_s2(t, s, a.backend, tag=a.tag, save_stack=a.save_stack)
