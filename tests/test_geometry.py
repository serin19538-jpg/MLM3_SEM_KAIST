import numpy as np

from sem3d.geometry import voxel_downsample, heightmap_mesh, save_ply
from sem3d.primitives import Sphere, fit_sphere, sample_sphere


def test_sphere_fit_roundtrip():
    s = Sphere(np.array([0.3, -0.2, 0.5]), 0.4)
    p = sample_sphere(s, 0.02, z_min=0.4)                  # only the visible cap
    f = fit_sphere(p + np.random.default_rng(0).normal(0, 1e-3, p.shape))
    assert np.allclose(f.centre, s.centre, atol=5e-3) and abs(f.radius - s.radius) < 5e-3


def test_voxel_and_mesh(tmp_path):
    p = np.random.default_rng(1).random((5000, 3))
    assert len(voxel_downsample(p, 0.25)) <= 64
    h = np.zeros((10, 12)); h[:, 6:] = 5.0
    V, F = heightmap_mesh(h, 0.1, max_jump_um=1.0)
    assert len(F) < 2 * 9 * 11                             # the wall triangles are gone
    save_ply(tmp_path / "m.ply", V, F)
    assert (tmp_path / "m.ply").read_text().startswith("ply")
