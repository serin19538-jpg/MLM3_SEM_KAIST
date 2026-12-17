"""Replay on a tiny synthetic run: a tilted textured plane, blurred by its defocus in every frame."""
import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from sem3d import aif, diagnostics
from sem3d.config import apply_overrides, s2_config
from sem3d.instrument import scan_time_s
from sem3d.replay import SCORER_S, StackMicroscope, compare, load_run, replay
from sem3d.s2_plan import plan
from sem3d.s2_acquire import acquire

H, W = 96, 128
WD0 = 5e-3
WDS = WD0 - np.arange(-2.0, 8.1, 1.0) * 1e-6          # heights -2 ... 8 um


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A saved run as run_s2(save_stack=True) and diagnose_s2.py write it, on a small task grid."""
    monkeypatch.setattr(aif, "TASK_SHAPE", (H, W))
    rng = np.random.default_rng(0)
    texture = rng.normal(0, 1, (H, W))
    h = np.broadcast_to(np.linspace(0.0, 6.0, W), (H, W))                      # um
    levels = np.linspace(0, 12, 49)
    blurred = np.stack([gaussian_filter(texture, 0.5 + 0.6 * d) for d in levels])
    stack = []
    for wd in WDS:
        i = np.abs(np.abs(h - (WD0 - wd) * 1e6)[None] - levels[:, None, None]).argmin(0)
        stack.append(np.clip(128 + 60 * np.take_along_axis(blurred, i[None], 0)[0], 0, 255))
    grid = np.linspace(-20e-6, 20e-6, 401)
    np.savez(tmp_path / "stack.npz", stack=np.array(stack).astype(np.uint8), wds_m=WDS, wd_start_m=WD0,
             stack_store=2048, focus_window_px=15)
    np.savez(tmp_path / "truth.npz", wd_true_m=(WD0 - h * 1e-6).astype(np.float32), wd_offset_m=0.0,
             probe_grid_m=grid, probe_d50_m=np.hypot(5e-9, np.abs(grid) * 5e-3))   # 25 nm at 4.9 um defocus
    (tmp_path / "result.json").write_text(json.dumps(dict(task="S2-a", seed=3, phases={"stack": [12.0, 40.0]})))
    return tmp_path


def test_replay_scores_a_plane(run):
    res = replay(run)
    assert res["task"] == "S2-a" and res["frames"] == len(WDS)
    assert res["height_rms_nm"] < 500
    assert res["in_focus_fraction"] > 0.95
    assert res["time_s"] == pytest.approx(12.0 + res["compute_s"] + SCORER_S)
    assert res["score"] == pytest.approx(diagnostics.s2_score(res["in_focus_fraction"], res["height_rms_nm"],
                                                              res["time_s"]))


def test_replay_is_repeatable_and_compare_sees_changes(run):
    dv = replay(run)["outputs"]["deliverable"]
    dv.save(run / "s2_deliverable.npz")
    assert all(compare(replay(run)["outputs"]["deliverable"], run).values())
    dv.height_um = dv.height_um + 0.01
    assert compare(dv, run) == dict(image=True, focus_wd_mm=True, height_um=False, confidence=True)


def test_settings_reach_the_stages(run):
    cfg = apply_overrides(s2_config("S2-a"), ["focus_window_px=31"])
    a, b = (replay(run, c)["outputs"]["deliverable"].height_um for c in (None, cfg))
    assert not np.array_equal(a, b)
    with pytest.raises(ValueError):
        replay(run, apply_overrides(s2_config("S2-a"), ["dff.method=nope"]))


def test_replay_without_truth_has_no_score(run):
    (run / "truth.npz").unlink()
    res = replay(run)
    assert "score" not in res and "time_s" in res


def test_in_focus_counts_the_pixels_within_the_target():
    grid = np.linspace(-10e-6, 10e-6, 401)
    d50 = np.abs(grid) * 1e-3                                    # 5 nm at 5 um defocus
    wd_true = np.linspace(5.000e-3, 5.008e-3, 1001)[None]        # defocus 0 ... -8 um for a frame at 5 mm
    f = diagnostics.scorer_in_focus(np.full((1, 1001), 5.0), wd_true, 0.0, grid, d50, target_nm=5.0)
    assert f == pytest.approx(5 / 8, abs=0.005)


def test_stack_microscope_serves_the_nearest_frame(tmp_path):
    stack = np.arange(3, dtype=np.uint8)[:, None, None] * np.ones((1, 1536, 2048), np.uint8)
    wds = np.array([5.002e-3, 5.001e-3, 5.000e-3])
    np.savez(tmp_path / "stack.npz", stack=stack, wds_m=wds, wd_start_m=5.0e-3, stack_store=2048)
    m = StackMicroscope(tmp_path, mag=40000.0)
    m.set_scan(store=512, mag=40000.0, scan_rate=2)
    m.set_wd(5.0013e-3)
    f = m.grab()
    assert f.image.shape == (384, 512) and f.image[0, 0] == 1 and f.wd_m == wds[1]
    assert m.max_wd_error_um == pytest.approx(0.3)
    assert m.clock_s == pytest.approx(scan_time_s(512, 2)) and m.n_frames == 1
    with pytest.raises(ValueError):
        m.set_scan(mag=20000.0)


def test_stages_1_and_2_run_on_the_stack_microscope(tmp_path):
    rng = np.random.default_rng(1)
    wds = 5e-3 - np.arange(-6.0, 16.1, 2.0) * 1e-6
    np.savez(tmp_path / "stack.npz", stack=rng.integers(0, 255, (len(wds), 1536, 2048), dtype=np.uint8), wds_m=wds,
             wd_start_m=5e-3, stack_store=2048)
    m = StackMicroscope(tmp_path)
    cfg = s2_config("S2-a", max_frames=3)
    rp, survey = plan(m, cfg, 40000.0, m.wd_m)
    n = m.n_frames
    acq = acquire(m, cfg, 40000.0, rp, rp.wd_start_m, survey)
    assert acq.stack.shape == (3, 1536, 2048) and m.n_frames == n + 3
    assert m.clock_s == pytest.approx(n * scan_time_s(512, cfg.coarse_scan_rate) + 3 * scan_time_s(2048, 3))


def test_load_run_gives_the_stack_as_grabbed(run):
    acq, info = load_run(run)
    assert acq.stack.dtype == np.float32 and acq.store == 2048 and info["seed"] == 3


def test_replay_keeps_separate_ground_frame_and_wd(run):
    archive = run / "stack.npz"
    with np.load(archive) as data:
        stack_fields = {name: data[name] for name in data.files}
    particle_mask = np.zeros((H // 2, W // 2), dtype=bool)
    particle_mask[:, :W // 4] = True
    ground_image = np.full((H, W), 17, dtype=np.uint8)
    ground_wd_m = WD0 + 3e-6       # not on the regular focus stack grid
    np.savez(archive, **stack_fields, sphere_mask=particle_mask,
             ground_image=ground_image, ground_wd_m=ground_wd_m)

    res = replay(run)
    dv = res["outputs"]["deliverable"]

    assert res["frames"] == len(WDS) + 1
    np.testing.assert_array_equal(dv.image[:, W // 2:], ground_image[:, W // 2:])
    assert np.all(dv.height_um[:, W // 2:] == 0)
    assert np.all(dv.focus_wd_mm[:, W // 2:] == ground_wd_m * 1e3)
    assert np.isin(dv.focus_wd_mm[:, :W // 2], WDS * 1e3).all()
