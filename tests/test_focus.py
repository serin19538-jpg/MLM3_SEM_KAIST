"""Fast unit tests (no microscope): synthetic focus stacks with known depth."""
import numpy as np
from scipy.ndimage import gaussian_filter

from sem3d.focus import focus_volume, depth_from_focus, peak_1d, all_in_focus


def synthetic_stack(depth_wd, wds, sigma_per_um=1.5, seed=0):
    rng = np.random.default_rng(seed)
    tex = rng.normal(128, 40, depth_wd.shape)
    frames = []
    for wd in wds:
        blur = np.abs(depth_wd - wd) * sigma_per_um
        levels = np.linspace(0, blur.max() + 1e-6, 12)
        out = np.zeros_like(tex)
        for lo, hi in zip(levels[:-1], levels[1:]):
            m = (blur >= lo) & (blur <= hi)
            out[m] = gaussian_filter(tex, 0.5 * (lo + hi) + 0.3)[m]
        frames.append(out)
    return np.array(frames, np.float32)


def test_peak_1d_parabola():
    xs = np.linspace(-4, 4, 9)
    assert abs(peak_1d(-(xs - 0.7) ** 2, xs) - 0.7) < 1e-6


def test_dff_recovers_a_ramp():
    H, W = 64, 96
    depth = np.tile(np.linspace(0, 6, W), (H, 1))          # um
    wds = np.arange(-1, 7.01, 1.0)
    st = synthetic_stack(depth, wds)
    k, wd_cont, conf = depth_from_focus(focus_volume(st, 9), wds)
    inner = (slice(8, -8), slice(12, -12))
    err = np.abs(wd_cont - depth)[inner]
    assert np.median(err) < 0.5, np.median(err)
    assert all_in_focus(st, k).shape == (H, W)
