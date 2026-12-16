"""Put the organisers' code on the Python path.

``external/MLM3_Challenges`` (the ``mlm3`` package: harness, SmartSEM calls, scoring) and ``external/EDMORE``
(the SEM twin, emtwin) are git submodules. ``mlm3.edmore`` finds EDMORE by itself because it sits next to
MLM3_Challenges; ``EDMORE`` in the environment overrides that.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXTERNAL = REPO / "external"
MLM3_ROOT = EXTERNAL / "MLM3_Challenges"
EDMORE_ROOT = EXTERNAL / "EDMORE"
OUTPUTS = Path(os.environ.get("SEM3D_OUTPUTS", REPO / "outputs"))   # Colab: a Google Drive folder


def setup() -> None:
    """Idempotent: make ``import mlm3`` work and point mlm3 at our EDMORE submodule."""
    if not (MLM3_ROOT / "mlm3").is_dir():
        raise ImportError(
            "external/MLM3_Challenges is empty: run  git submodule update --init")
    if str(MLM3_ROOT) not in sys.path:
        sys.path.insert(0, str(MLM3_ROOT))
    if "EDMORE" not in os.environ and (EDMORE_ROOT / "vendor" / "emtwin").is_dir():
        os.environ["EDMORE"] = str(EDMORE_ROOT)


setup()
