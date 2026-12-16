import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: talks to the microscope harness")


def pytest_collection_modifyitems(config, items):
    if config.getoption("-m"):
        return
    import pytest
    skip = pytest.mark.skip(reason="slow (harness): run with  pytest -m slow")
    for it in items:
        if "slow" in it.keywords:
            it.add_marker(skip)
