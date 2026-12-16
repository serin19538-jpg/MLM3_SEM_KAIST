"""Run the S3 pipeline on one or all tasks and record the scores (outputs/results.csv).

    python scripts/run_s3.py --task S3-d --seed 3
    python scripts/run_s3.py --task all --seeds 3 4 --tag my-idea
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sem3d.s3 import run_s3  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--task", default="S3-d", help="S3-a ... S3-d, or all")
p.add_argument("--seeds", "--seed", type=int, nargs="+", default=[3])
p.add_argument("--backend", default="edmore", choices=["edmore", "harness"], help="edmore = option A (twin)")
p.add_argument("--tag", default="", help="label of this run (method / branch)")
p.add_argument("--save-views", action="store_true", help="also save per-view height maps and images")
a = p.parse_args()
tasks = ["S3-a", "S3-b", "S3-c", "S3-d"] if a.task == "all" else [a.task]
for t in tasks:
    for s in a.seeds:
        run_s3(t, s, a.backend, tag=a.tag, save_views=a.save_views)
