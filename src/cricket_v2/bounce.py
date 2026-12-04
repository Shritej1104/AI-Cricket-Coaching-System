"""Bounce estimation from the tracked trajectory (image coordinates) + physical-plausibility checks.

Assumption (stated, camera-specific): when the ball pitches, image-y reaches an extremum and reverses.
down_is_positive_y=True means the ball moves toward larger image-y before the bounce (typical when the camera looks
along/over the pitch). If your camera is mounted differently set it False. If no reliable reversal exists the result is
None - a bounce is never invented. Full tosses legitimately have NO bounce.
"""
from __future__ import annotations
import numpy as np, pandas as pd

K_SIGMA = 3.0
MIN_SIGMA_PX = 0.5
MIN_SIDE_POINTS = 2
MIN_POINTS = 6


def _noise_sigma(y):
    d2 = np.diff(y, n=2)
    if len(d2) == 0: return MIN_SIGMA_PX
    return float(max(MIN_SIGMA_PX, 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6)))


def estimate_bounce(track_df: pd.DataFrame, down_is_positive_y: bool = True, k_sigma: float = K_SIGMA, side_points: int = 3) -> dict:
    t = track_df[track_df["status"].isin(["detected", "redetected", "interpolated"])].dropna(subset=["x", "y"]).sort_values("frame")
    res = dict(frame=None, x=None, y=None, status="not_determined", confidence=0.0, reason="", validated=False)
    if len(t) < MIN_POINTS: res["reason"] = f"only {len(t)} trajectory points"; return res
    fr = t["frame"].to_numpy(float); y = t["y"].to_numpy(float); x = t["x"].to_numpy(float)
    if not down_is_positive_y: y = -y
    sig = _noise_sigma(y); best = None
    for k in range(MIN_SIDE_POINTS, len(y) - MIN_SIDE_POINTS):
        a = slice(max(0, k - side_points), k + 1); b = slice(k, min(len(y), k + side_points + 1))
        rise_before = y[k] - y[a][0]               # y increases (descends) up to k
        drop_after = y[k] - y[b][-1]               # then decreases
        if rise_before > k_sigma * sig and drop_after > k_sigma * sig and y[k] >= np.max(y[a]) and y[k] >= np.max(y[b]):
            strength = min(rise_before, drop_after) / sig
            if best is None or strength > best[1]: best = (k, strength)
    if best is None: res["reason"] = "no reversal exceeding noise"; return res
    k, strength = best
    res.update(frame=int(fr[k]), x=float(x[k]), y=float(t["y"].to_numpy(float)[k]), status="estimated_unvalidated",
               confidence=float(min(1.0, strength / 10.0)), reason=f"reversal strength {strength:.1f} sigma (sigma={sig:.2f}px)")
    res["interpolated_point"] = bool(t["status"].to_numpy()[k] == "interpolated")
    return res


def check_plausibility(bounce_t_s, events_t_s: dict, flight_window_s=(0.10, 1.50)) -> dict:
    """bounce_t_s and events_t_s must be on ONE clock (see sync.py). Rules (assumptions, adjustable):
      R1 bounce must occur before peak hand speed (otherwise: false bounce or full toss - no valid bounce);
      R2 bounce within flight_window of the earliest batter event (stride init) is not required, but stride init after
         bounce is reported as a warning, not a rejection;
      R3 time from bounce to peak hand speed must be within flight_window (ball cannot take longer than that to reach the bat).
    Returns dict(ok, rejected_reasons, warnings)."""
    rej, warn = [], []
    if bounce_t_s is None: return dict(ok=False, rejected_reasons=["no bounce"], warnings=[])
    ph = events_t_s.get("peak_hand_speed")
    if ph is not None:
        dt = ph - bounce_t_s
        if dt < 0: rej.append(f"bounce {abs(dt)*1000:.0f} ms AFTER peak hand speed (false bounce or full toss)")
        elif dt > flight_window_s[1]: rej.append(f"bounce {dt:.2f}s before peak hand speed exceeds plausible flight window")
    si = events_t_s.get("stride_init")
    if si is not None and si > bounce_t_s: warn.append(f"stride initiation {1000*(si-bounce_t_s):.0f} ms after bounce")
    return dict(ok=not rej, rejected_reasons=rej, warnings=warn)
