"""Where runs write their outputs, and one CSV that collects every scored run (to compare methods)."""
from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .env import OUTPUTS, REPO


def run_dir(task: str, seed: int, tag: str = "") -> Path:
    d = OUTPUTS / ("%s_seed%d%s" % (task, seed, ("_" + tag) if tag else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


def git_rev() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True)
        b = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO, capture_output=True, text=True)
        return "%s@%s" % (b.stdout.strip(), r.stdout.strip())
    except OSError:
        return "?"


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def record(out_dir: Path, result: dict) -> dict:
    """Write result.json in the run folder and append a row to outputs/results.csv."""
    result = _plain(dict(result, git=git_rev(), when=time.strftime("%Y-%m-%d %H:%M:%S")))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    cols = ["when", "git", "task", "seed", "backend", "method", "score", "time_s", "acq_time_s", "frames", "wall_s",
            "in_focus_fraction", "height_rms_nm", "f_score", "precision", "recall"]
    f = OUTPUTS / "results.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(result)
    return result
