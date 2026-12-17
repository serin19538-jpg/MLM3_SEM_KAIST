"""The scored S2 pipeline must not touch the truth: no truth calls, no simulator sources, no analysis modules.

Comments and docstrings are ignored (they may say what a module must not do). ``sem3d/instrument.py`` and
``sem3d/twin.py`` are the instrument wrappers and are not checked; calling ``Microscope.truth`` is."""
import ast
import re
from pathlib import Path

import pytest

SEM3D = Path(__file__).resolve().parents[1] / "sem3d"
OTHERS = ["focus.py", "fusion.py", "aif.py", "tin_model.py", "paper_model.py", "stig.py", "shading.py"]
SCORED = sorted(SEM3D.glob("s2*.py")) + [SEM3D / n for n in OTHERS if (SEM3D / n).exists()]

FORBIDDEN = re.compile(r"""last_truth
    | \bTwin(?!ApiError\b|ConnectionError\b)[A-Z]\w*   # TwinProbe, TwinTruth, TwinColumn ...: not SmartSEM calls
    | \.truth\b | \btruth\.npz
    | \bscene3d\b | \bpaper\.py\b | \bsem_twin\b
    | \bdiagnostics\b | \breplay\b                     # analysis modules, which read the truth""", re.VERBOSE)


def code_only(source: str) -> str:
    """The source without comments and docstrings."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            node.body = [n for n in body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                                                 and isinstance(n.value.value, str))] or [ast.Pass()]
    return ast.unparse(tree)


def violations(source: str) -> list:
    return [m.group(0) for m in FORBIDDEN.finditer(code_only(source))]


def test_the_pipeline_modules_are_found():
    assert {"s2.py", "s2_plan.py", "s2_acquire.py", "s2_types.py", "focus.py", "fusion.py", "aif.py"} <= \
           {p.name for p in SCORED}


@pytest.mark.parametrize("path", SCORED, ids=lambda p: p.name)
def test_no_truth_in_the_scored_pipeline(path):
    assert violations(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("line", [
    "from mlm3.sem import last_truth", "m.twin.TwinProbe([0.0])", "S.twin.TwinLastTruth()", "t = m.truth()",
    "f = m.truth", "np.load(d / 'truth.npz')", "from sem_twin import scene3d", "open('paper.py')",
    "from . import diagnostics", "from .replay import replay"])
def test_the_check_catches(line):
    assert violations(line)


@pytest.mark.parametrize("line", [
    "m.twin.Set('AP_WD', 0.005)", "from .twin import start", "x = 1  # not last_truth", "'''diagnostics'''",
    "from . import paper_model", "except_ = TwinApiError"])
def test_the_check_allows(line):
    assert not violations(line)
