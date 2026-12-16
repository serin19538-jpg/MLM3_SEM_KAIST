"""Slow: talks to the harness (option B). Run with  pytest -m slow"""
import pytest

pytestmark = pytest.mark.slow


def test_microscope_grabs():
    from sem3d.instrument import Microscope
    m = Microscope("S2-a", seed=3, verbose=False)
    m.set_scan(store=512, mag=40000.0, scan_rate=0)
    f = m.grab()
    assert f.image.shape == (384, 512) and m.clock_s > 0
    assert m.truth(("wd_true_m",))["wd_true_m"].shape == (384, 512)
