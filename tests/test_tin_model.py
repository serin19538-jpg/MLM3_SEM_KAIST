"""Tin sphere model on synthetic discs: centres and radii, touching / border-cut / hidden balls, heights."""
import math

import cv2
import numpy as np
import pytest

from sem3d import tin_model as tm
from sem3d.primitives import detect_circles

PX = 0.01


def scene(balls, shape=(768, 1024), noise=12.0):
    """Bright discs with a brighter rim on a dark floor, smallest first (a larger ball hides a smaller one)."""
    H, W = shape
    img = np.full((H, W), 60, np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for x, y, r in sorted(balls, key=lambda b: b[2]):
        d = np.hypot(xx - x, yy - y)
        cover = np.clip(r - d + 0.5, 0, 1)
        img = img * (1 - cover) + cover * (130 + 80 * np.clip(d / r, 0, 1) ** 4)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    return img + np.random.default_rng(1).normal(0, noise, shape).astype(np.float32)


def match(found, b):
    d = [math.hypot(c[0] - b[0], c[1] - b[1]) + abs(c[2] - b[2]) for c in found]
    return found[int(np.argmin(d))]


SCENES = {
    "single": [(400.3, 300.7, 40.0)],
    "sizes": [(150.2, 160.4, 12.0), (400.6, 200.1, 55.5), (740.4, 420.3, 180.2)],
    "touching pair": [(400.0, 300.0, 50.0), (500.0, 300.0, 50.0)],
    "small at large": [(400.0, 350.0, 120.0), (400.0 + 2 * math.sqrt(120 * 30), 350.0, 30.0)],
    "cut by the border": [(-30.0, 300.0, 150.0), (700.0, 790.0, 90.0)],
}


@pytest.mark.parametrize("name", SCENES)
def test_centres_and_radii(name):
    found = detect_circles(scene(SCENES[name]), PX, (0.05, 5.0))
    assert len(found) == len(SCENES[name])
    for b in SCENES[name]:
        c = match(found, b)
        tol = 0.4 if b[0] > 0 and b[1] < 768 else 1.5
        assert math.hypot(c[0] - b[0], c[1] - b[1]) < tol and abs(c[2] - b[2]) < tol, (b, c)


def test_nothing_in_noise():
    img = np.random.default_rng(0).normal(100, 10, (512, 512)).astype(np.float32)
    assert detect_circles(img, PX, (0.2, 5.0)) == []
    assert detect_circles(np.full((512, 512), 7.0), PX, (0.2, 5.0)) == []


def test_sphere_heights():
    h = tm.sphere_heights([tm.Ball(100, 80, 50, 1, False)], 1.0, (200, 200), PX)
    assert h[80, 100] == pytest.approx(1.0 + 2 * 0.5) and h[80, 100 + 30] == pytest.approx(1.0 + 0.5 + 0.4)
    assert h[0, 0] == 1.0
    assert tm.sphere_heights([tm.Ball(100, 80, 50, 1, False)], 0.0, (200, 200), PX, 0.1)[80, 100] == pytest.approx(0.8)


def test_heights_from_an_image():
    balls = SCENES["sizes"]
    img = scene(balls)
    h, _ = tm.tin_heights(img, PX, r_bias_um=0.0)
    ref = tm.sphere_heights([tm.Ball(*b, 1, False) for b in balls], 0.0, img.shape, PX)
    e = h - ref
    assert np.sqrt(np.mean((e - e.mean()) ** 2)) < 0.05
    assert tm.top_height_um(img, PX, 0.0) == pytest.approx(2 * 1.802, abs=0.02)


def test_floor_plane():
    yy, xx = np.mgrid[0:200, 0:240]
    z = 0.5 + 1e-3 * xx - 2e-3 * yy
    assert np.allclose(tm.floor_level(np.zeros(z.shape, bool), "plane", z), z, atol=1e-5)


def test_fusion_uses_the_model_only_when_enabled():
    from sem3d.config import TinCfg, s2_config
    from sem3d.fusion import estimate_height
    from sem3d.s2_types import Acquisition, FocusData, SOURCE_TIN
    img = scene(SCENES["sizes"])
    zero = np.zeros(img.shape)
    acq = Acquisition(stack=img[None], wds_m=np.array([5e-3]), wd_start_m=5e-3, extra={"pixel_um": PX})
    fd = FocusData(fv=None, k=zero.astype(int), height_um=zero - 2.0, conf=zero + 1.0)
    assert np.array_equal(estimate_height(acq, fd, s2_config("S2-a"), "S2-a").height_um, fd.height_um)
    on = s2_config("S2-a", tin=TinCfg(enabled=True))
    he = estimate_height(acq, fd, on, "S2-a")
    assert np.all(he.source == SOURCE_TIN) and he.height_um[0, 0] == pytest.approx(-2.0)
    assert he.height_um.max() == pytest.approx(-2.0 + 2 * 1.802, abs=0.02)
    acq.stack = np.full_like(acq.stack, 9.0)                  # nothing to see: the DFF height stays
    assert np.array_equal(estimate_height(acq, fd, on, "S2-a").height_um, fd.height_um)


def test_aif_keeps_fitted_caps_missing_from_scout_mask(monkeypatch):
    from sem3d import aif
    from sem3d.config import TinCfg, s2_config
    from sem3d.fusion import estimate_height
    from sem3d.s2_types import Acquisition, FocusData, GroundReference

    img = scene(SCENES["sizes"])
    monkeypatch.setattr(aif, "TASK_SHAPE", img.shape)
    wd_zero = 5e-3
    wd_particle = wd_zero - 2e-6
    ground = GroundReference(np.full_like(img, 19), wd_zero, np.zeros((32, 32), dtype=bool))
    acq = Acquisition(img[None], np.array([wd_particle]), wd_zero, extra={"pixel_um": PX}, ground=ground)
    zero = np.zeros(img.shape)
    fd = FocusData(fv=None, k=zero.astype(int), height_um=zero - 2.0, conf=zero + 1.0)
    cfg = s2_config("S2-a", tin=TinCfg(enabled=True))

    he = estimate_height(acq, fd, cfg, "S2-a")
    dv = aif.compose(acq, fd, he, None, cfg)

    cap = he.height_um > 0
    assert cap.any() and not cap.all()
    assert he.height_um[0, 0] == 0
    np.testing.assert_array_equal(dv.height_um, he.height_um)
    np.testing.assert_array_equal(dv.image[cap], img[cap])
    assert np.all(dv.focus_wd_mm[cap] == wd_particle * 1e3)
    assert np.all(dv.image[~cap] == 19)
    assert np.all(dv.focus_wd_mm[~cap] == wd_zero * 1e3)
