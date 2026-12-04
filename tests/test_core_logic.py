"""Unit tests for pure-logic parts of the final application (no models, videos or TensorFlow needed).

They check that the signal-processing and decision logic behaves as designed on synthetic inputs.
They say nothing about accuracy on real cricket footage.

Run from the repository root:
    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricket_final import balance, movement, pose_filter, timing_v3  # noqa: E402
from cricket_v2 import pose_features  # noqa: E402


def _synthetic_pose(T=90, seed=0, noise=0.0):
    """A standing figure (normalised MediaPipe coordinates) whose right wrist moves in a smooth arc."""
    rng = np.random.default_rng(seed)
    pose = np.zeros((T, 33, 3), np.float32)
    base = {11: (0.45, 0.30), 12: (0.55, 0.30), 23: (0.47, 0.55), 24: (0.53, 0.55),
            13: (0.42, 0.40), 14: (0.58, 0.40), 25: (0.47, 0.72), 26: (0.53, 0.72),
            27: (0.47, 0.90), 28: (0.53, 0.90), 15: (0.40, 0.50), 16: (0.60, 0.50)}
    for j, (x, y) in base.items():
        pose[:, j, 0], pose[:, j, 1] = x, y
    t = np.linspace(0, np.pi, T)
    pose[:, 16, 0] = 0.60 + 0.10 * np.sin(t)
    pose[:, 16, 1] = 0.50 - 0.10 * np.cos(t)
    if noise:
        pose[:, :, :2] += rng.normal(0, noise, (T, 33, 2)).astype(np.float32)
    return pose


# ---------- timing_v3: variable-frame-rate handling ----------
def test_uniform_timestamps_are_detected():
    assert timing_v3.is_uniform(np.arange(0, 1000, 33.333), 30)
    assert timing_v3.is_uniform(None, 30)                       # no timestamps: fall back to index / fps


def test_variable_frame_rate_is_detected():
    t = np.cumsum([33.3] * 10 + [50.0] * 10)
    assert not timing_v3.is_uniform(t, 30)


def test_resample_puts_frames_on_an_even_grid():
    pose = _synthetic_pose(T=20)
    t_ms = np.cumsum([0] + [33.3] * 9 + [50.0] * 10)
    grid, out = timing_v3._resample(pose, t_ms, 30)
    assert np.allclose(np.diff(grid), 1000 / 30)
    assert out.shape[1:] == (33, 3)
    assert np.isfinite(out[:, 0, 0]).all()


def test_resample_leaves_long_gaps_missing():
    pose = _synthetic_pose(T=6)
    t_ms = np.array([0, 33, 66, 400, 433, 466], float)           # a 334 ms hole
    grid, out = timing_v3._resample(pose, t_ms, 30)
    inside_gap = (grid > 66) & (grid < 400)
    assert np.isnan(out[inside_gap, 0, 0]).all()                 # nothing is invented inside the hole


# ---------- pose_filter: Kalman / RTS smoother ----------
def test_disabled_filter_returns_input_unchanged():
    pose = _synthetic_pose()
    out, info = pose_filter.smooth_pose(pose, 30, 1080, 1920)
    assert out is pose and info == {"enabled": False}


def test_rts_smoother_reduces_jitter_and_keeps_input():
    clean = _synthetic_pose()
    noisy = _synthetic_pose(noise=0.004, seed=1)
    before = noisy.copy()
    cfg = pose_filter.KalmanConfig(enabled=True, mode="rts")
    out, info = pose_filter.smooth_pose(noisy, 30, 1080, 1920, cfg)
    assert np.array_equal(noisy, before)                         # the input array is not modified
    err_raw = np.nanmean(np.abs(noisy[:, 16, :2] - clean[:, 16, :2]))
    err_rts = np.nanmean(np.abs(out[:, 16, :2] - clean[:, 16, :2]))
    assert err_rts < err_raw


def test_filter_does_not_fill_missing_frames():
    pose = _synthetic_pose(noise=0.002)
    pose[40:43, 16] = np.nan
    cfg = pose_filter.KalmanConfig(enabled=True, mode="rts")
    out, _ = pose_filter.smooth_pose(pose, 30, 1080, 1920, cfg)
    assert np.isnan(out[40:43, 16, 0]).all()


# ---------- movement: joint angles ----------
def test_angle_right_angle_and_straight_line():
    a, b = np.array([[1.0, 0.0]]), np.array([[0.0, 0.0]])
    assert np.allclose(movement._angle(a, b, np.array([[0.0, 1.0]])), 90.0)
    assert np.allclose(movement._angle(a, b, np.array([[-1.0, 0.0]])), 180.0)


# ---------- pose_features: camera-independent normalisation ----------
def test_normalisation_is_scale_and_shift_invariant():
    win = _synthetic_pose(T=30)
    f1 = pose_features.normalise(win, 1080, 1920)
    shifted = win.copy()
    shifted[:, :, 0] = shifted[:, :, 0] * 0.5 + 0.2               # zoom out and move the batter sideways
    shifted[:, :, 1] = shifted[:, :, 1] * 0.5 + 0.1
    f2 = pose_features.normalise(shifted, 1080, 1920)
    assert f1.shape == (30, 66)
    assert np.allclose(f1, f2, atol=1e-4)


def test_mirror_twice_is_identity():
    win = _synthetic_pose(T=30)
    f = pose_features.normalise(win, 1080, 1920, mirror=True).reshape(30, 33, 2)
    f[:, :, 0] = -f[:, :, 0]
    f = f[:, pose_features.PERM]
    assert np.allclose(f.reshape(30, 66), pose_features.normalise(win, 1080, 1920), atol=1e-5)


def test_windows_need_at_least_15_valid_frames():
    pose = _synthetic_pose(T=14)
    assert pose_features.windows_from_clip(pose, 30) == []
    assert len(pose_features.windows_from_clip(_synthetic_pose(T=20), 30)) == 1
    assert len(pose_features.windows_from_clip(_synthetic_pose(T=60), 30)) == 7


# ---------- balance: personal baseline comparison ----------
def _baseline(values):
    return {"clips": [{"clip": f"c{i}", "value": v, "stable": True, "loo_status": "within_usual"} for i, v in enumerate(values)]}


def test_balance_refuses_other_footage():
    out = balance.compare(0.5, 0.01, _baseline([0.2] * 10), footage_is_camera1=False)
    assert out["status"] == "cannot_assess"


def test_balance_needs_enough_references():
    out = balance.compare(0.5, 0.01, _baseline([0.2] * 3))
    assert out["status"] == "cannot_assess" and out["n_ref"] == 3


@pytest.mark.parametrize("value,expected", [(0.60, "off_balance"), (0.20, "within_usual")])
def test_balance_verdicts(value, expected):
    refs = [0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30, 0.32]
    out = balance.compare(value, 0.01, _baseline(refs))
    assert out["status"] == expected


def test_balance_leaves_the_clip_itself_out():
    base = _baseline([0.2] * 10)
    out = balance.compare(0.2, 0.01, base, clip_name="c0")
    assert out["excluded"] == ["c0"] and out["n_ref"] == 9
