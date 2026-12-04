"""Kalman filtering of the cleaned pose and the per-measurement signal plan (24 Nov 2026, revised the same day).

Where it sits
    MediaPipe pose (raw, already smoothed internally by smooth_landmarks=True)
      -> pipeline.clean_pose (camera stabilisation + identity filter)            = RAW cleaned pose (always kept)
      -> smooth_pose (this module)                                              = FILTERED copy
    Each pose-derived measurement then reads RAW or FILTERED according to SignalPlan.sources (see DEFAULT_SOURCES).
    Never filtered, not configurable: the shot classifier input (the LSTM keeps the preprocessing it was trained with).
    Skeleton drawings use the raw landmarks unless a filtered display is explicitly selected.

Filter model
    Only the image x, y of selected landmarks (default: the 12 body joints). Each coordinate is an independent constant-velocity model:
        state  s = [position, velocity]   (in torso lengths, so settings do not depend on image size or camera distance)
        measurement z = position
        process noise: white-noise acceleration, density q = 800 (torso lengths / s^2)^2 per s - the value with the highest
        measurement likelihood pooled over the 13 own clips (results/diagnostics/kalman_study_20261124); it was not tuned
        on the timing annotations
        measurement noise r: estimated per clip and coordinate from the stillest 0.5 s
    Missing frames: up to max_gap frames bridged by prediction but left missing in the output (nothing invented); longer gaps
    restart the filter.

Modes (chosen by workflow, see mode_for)
    offline -> "rts": forward filter + Rauch-Tung-Striebel backward smoother; uses past and future frames, no time lag.
               Every current workflow is offline: uploaded videos and Quick Capture recordings are complete clips.
    live    -> "forward": causal filter only, for a future frame-by-frame workflow.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import numpy as np

# MediaPipe BlazePose indices
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28
BODY_JOINTS = (L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_ANK, R_ANK)


@dataclass
class KalmanConfig:
    enabled: bool = False                 # a bare KalmanConfig() is off; SignalPlan() switches it on for the measurements below
    mode: str = "rts"                     # "rts" (offline, no lag) or "forward" (causal, lags)
    q: float = 800.0                      # process noise density, (torso lengths / s^2)^2 per s (likelihood-selected; was 400 before 24 Nov evening)
    r_floor: float = 1e-6                 # lower bound for the per-clip measurement variance (torso lengths^2)
    max_gap: int = 5                      # frames bridged by prediction; longer gaps restart the filter
    landmarks: tuple = field(default=BODY_JOINTS)

    def as_dict(self):
        d = asdict(self); d["landmarks"] = list(self.landmarks); return d


DEFAULT = KalmanConfig()

WORKFLOW_MODE = {"offline": "rts", "live": "forward"}

# Which signal each measurement reads. Decided measurement by measurement from the evaluation in
# results/diagnostics/kalman_integration_20261124 (13 own clips; semi-synthetic accuracy test + noise-robustness re-runs):
DEFAULT_SOURCES = {
    # joint-angle trajectories (2-D image angles; descriptive, not used by the coach)
    "angle_lead_elbow": "filtered",     # more accurate on 13/13 clips (median -9 % angle error); peak angular speed not suppressed
    "angle_front_knee": "filtered",     # more accurate on 13/13 clips (median -3 %)
    "angle_back_knee": "filtered",      # more accurate on 12/13 clips (median -4 %; worst clip +4 %)
    "angle_back_elbow": "raw",          # mixed: worse on 4/13 clips, by up to +18 % (often hidden behind the body) -> keep raw
    # hand trajectory (wrist-midpoint path, positions only)
    "hand_path": "filtered",            # position error lower on 11/13 clips (median -5 %; worst clip +8 %), no time shift.
                                        # Positions only: speed taken frame to frame from the smoothed path reads the fastest part of
                                        # the swing too low (median -6 %, up to -14 %), so no speed is computed from it
    # hand speed and the timing events derived from it
    "hand_speed_timing": "raw",         # no accuracy gain: identical errors on the 7 annotated clips. The detector's own speed
                                        # signal barely changes (peak value median -0.4 %), but the PEAK CHOICE changes on
                                        # squarecut4 (+483 ms, a near-tie; a visual check suggests the filtered choice is the stroke,
                                        # not an annotation) and becomes less robust to noise on squarecut3 (85 % vs 100 %) ->
                                        # keep the validated raw configuration until squarecut3/4 are annotated
    # balance (follow-through sway) and the other kept technique values
    "balance_sway": "raw",              # filtering the hip signal changes sway by <= 0.009 torso lengths on 13/13 clips (no gain);
                                        # verdict robustness unchanged overall, slightly lower on cover1 (the one flagged clip);
                                        # the personal baseline was built from raw values -> keep raw
    "technique_other": "raw",           # stance stillness etc.: not evaluated with the filter -> raw
}
SOURCES = ("raw", "filtered")


@dataclass
class SignalPlan:
    """Per-measurement choice of raw or Kalman-filtered pose. SignalPlan() is the default used by the app."""
    workflow: str = "offline"                                # offline -> RTS smoother; live -> forward filter
    q: float = 800.0
    sources: dict = field(default_factory=lambda: dict(DEFAULT_SOURCES))
    skeleton_display: str = "raw"                            # "filtered" only when explicitly selected (display only)

    def __post_init__(self):
        if self.workflow not in WORKFLOW_MODE: raise ValueError(f"unknown workflow {self.workflow!r}")
        for k, v in self.sources.items():
            if k not in DEFAULT_SOURCES: raise ValueError(f"unknown measurement {k!r}")
            if v not in SOURCES: raise ValueError(f"source for {k} must be 'raw' or 'filtered', not {v!r}")
        if self.skeleton_display not in SOURCES: raise ValueError("skeleton_display must be 'raw' or 'filtered'")

    @property
    def mode(self): return WORKFLOW_MODE[self.workflow]

    def kalman(self): return KalmanConfig(enabled=True, mode=self.mode, q=self.q)

    def needs_filter(self): return self.skeleton_display == "filtered" or any(v == "filtered" for v in self.sources.values())

    def source(self, measurement): return self.sources.get(measurement, "raw")

    def as_dict(self): return dict(workflow=self.workflow, mode=self.mode, q=self.q, sources=dict(self.sources), skeleton_display=self.skeleton_display)


def mode_for(workflow): return WORKFLOW_MODE[workflow]


def all_raw(workflow="offline"):
    """Plan that reproduces the pipeline exactly as it was before filtering (every measurement raw)."""
    return SignalPlan(workflow=workflow, sources={k: "raw" for k in DEFAULT_SOURCES})


def plan_from_env(default=None):
    """CRICKET_POSE_FILTER=off -> all_raw(); =forward -> default sources with the forward filter (live-style comparison);
    unset / rts -> the default plan."""
    import os
    m = os.environ.get("CRICKET_POSE_FILTER", "").strip().lower()
    if m in ("off", "raw", "none"): return all_raw()
    if m == "forward": return SignalPlan(workflow="live")
    return default or SignalPlan()


def torso_length_px(pose, W, H):
    xy = pose[:, :, :2].astype(float) * [W, H]
    d = np.linalg.norm((xy[:, L_SH] + xy[:, R_SH]) / 2 - (xy[:, L_HIP] + xy[:, R_HIP]) / 2, axis=1)
    return float(np.nanmedian(d)) if np.isfinite(d).any() else float("nan")


def measurement_variance(x, fps, win_s=0.5):
    """Noise variance of one coordinate series (torso lengths): from the second difference in the stillest window.
    For white measurement noise of variance r on a smooth path, var(second difference) = 6 r."""
    n = max(5, int(round(win_s * fps))); d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    if np.isfinite(d2).sum() < n: return None
    best = None
    sp = np.abs(np.diff(x))
    for s in range(0, len(d2) - n + 1):
        w = d2[s:s + n]; m = sp[s:s + n]
        if np.isfinite(w).mean() < 0.8: continue
        a = float(np.nanmean(m))
        if best is None or a < best[0]: best = (a, s)
    if best is None: return None
    w = d2[best[1]:best[1] + n]; w = w[np.isfinite(w)]
    mad = 1.4826 * np.median(np.abs(w - np.median(w)))
    return float(mad ** 2 / 6.0)


def _kf_1d(z, dt, q, r, max_gap, smooth):
    """Constant-velocity Kalman filter (+ optional RTS smoother) on one series with NaN gaps."""
    T = len(z); out = np.full(T, np.nan)
    F = np.array([[1.0, dt], [0.0, 1.0]]); Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    i = 0
    while i < T:                                          # process each segment separated by long gaps on its own
        if not np.isfinite(z[i]): i += 1; continue
        j = i; gap = 0; last = i
        while j < T:
            if np.isfinite(z[j]): gap = 0; last = j
            else:
                gap += 1
                if gap > max_gap: break
            j += 1
        seg = z[i:last + 1]; n = len(seg)
        xs = np.zeros((n, 2)); Ps = np.zeros((n, 2, 2)); xp = np.zeros((n, 2)); Pp = np.zeros((n, 2, 2))
        x = np.array([seg[0], 0.0]); P = np.diag([r, 1e2])
        for k in range(n):
            if k > 0:
                x = F @ x; P = F @ P @ F.T + Q
            xp[k], Pp[k] = x, P
            if np.isfinite(seg[k]):
                S = P[0, 0] + r; K = P[:, 0] / S
                x = x + K * (seg[k] - x[0]); P = P - np.outer(K, P[0, :])
            xs[k], Ps[k] = x, P
        if smooth:
            for k in range(n - 2, -1, -1):
                C = Ps[k] @ F.T @ np.linalg.inv(Pp[k + 1])
                xs[k] = xs[k] + C @ (xs[k + 1] - xp[k + 1]); Ps[k] = Ps[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
        est = xs[:, 0].copy(); est[~np.isfinite(seg)] = np.nan       # bridged frames stay missing: nothing is invented
        out[i:last + 1] = est
        i = last + 1
    return out


def smooth_pose(pose, fps, W, H, cfg: KalmanConfig = DEFAULT):
    """Returns (filtered_copy, info). The input array is not modified. With cfg.enabled False the input is returned
    unchanged (same object), so the pipeline behaves exactly as without this module."""
    if not cfg.enabled:
        return pose, dict(enabled=False)
    if cfg.mode not in ("rts", "forward"):
        raise ValueError(f"unknown Kalman mode {cfg.mode!r}")
    pose = np.asarray(pose); out = pose.copy(); torso = torso_length_px(pose, W, H)
    info = dict(enabled=True, config=cfg.as_dict(), torso_px=torso, r={})
    if not np.isfinite(torso) or torso <= 1:
        info["skipped"] = "torso length unavailable - pose left unfiltered"; return pose, info
    dt = 1.0 / float(fps); scale = np.array([W, H], float) / torso
    for l in cfg.landmarks:
        for c in (0, 1):
            x = pose[:, l, c].astype(float) * scale[c]
            r = measurement_variance(x, fps)
            r = max(r if r is not None else 1e-4, cfg.r_floor); info["r"][f"{l}_{'xy'[c]}"] = r
            out[:, l, c] = (_kf_1d(x, dt, cfg.q, r, cfg.max_gap, smooth=cfg.mode == "rts") / scale[c]).astype(pose.dtype)
    return out, info
