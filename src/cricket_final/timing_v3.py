"""Timing helpers (16 Nov 2026). The production event detector (cricket_v2.timing_events.compute_timing_events) is still
called UNCHANGED; this module only
  1. uses real frame timing: event times in ms come from the decoder timestamps when they exist; if the timestamps are not
     evenly spaced (variable-frame-rate video), the pose is first resampled onto an even time grid at the nominal frame rate,
     because the detector's speeds assume equal spacing between frames;
  2. attaches per-clip quality indicators to the hand-speed peak (prominence, a competing second peak, missing pose frames
     around the peak, peak at the clip edge). These are warnings derived from the signal, not validated probabilities.
Bat-ball contact is NOT detected anywhere here; the hand-speed peak is a movement-timing proxy.
"""
from __future__ import annotations
import numpy as np

EVENTS = ["stride_init", "stride_complete", "downswing_onset", "peak_hand_speed"]
UNIFORM_TOL = 0.02          # timestamps count as evenly spaced if every step is within 2 % of the median step


def is_uniform(frame_ms, fps) -> bool:
    t = np.asarray(frame_ms if frame_ms is not None else [], float)
    if len(t) < 3 or not np.all(np.isfinite(t)): return True       # nothing better to use -> index / fps
    d = np.diff(t)
    if np.any(d <= 0): return True
    return bool(np.all(np.abs(d - np.median(d)) <= UNIFORM_TOL * np.median(d)))


def _resample(pose, t_ms, fps):
    """Linear resampling of (T,33,3) onto an even grid; frames whose neighbours are > 0.1 s apart stay missing."""
    grid = np.arange(t_ms[0], t_ms[-1] + 1e-6, 1000.0 / fps); out = np.full((len(grid), *pose.shape[1:]), np.nan, np.float32)
    v = np.isfinite(pose[:, 0, 0]); tv = t_ms[v]; pv = pose[v]
    if len(tv) < 2: return grid, out
    j = np.clip(np.searchsorted(tv, grid), 1, len(tv) - 1); t0, t1 = tv[j - 1], tv[j]
    w = np.where(t1 > t0, (grid - t0) / np.maximum(t1 - t0, 1e-9), 0.0)
    ok = (grid >= tv[0]) & (grid <= tv[-1]) & ((t1 - t0) <= 100.0)
    out[ok] = (pv[j - 1][ok] * (1 - w[ok, None, None]) + pv[j][ok] * w[ok, None, None]).astype(np.float32)
    return grid, out


def compute(pose_clean, W, H, fps, frame_ms=None) -> dict:
    """Returns the detector's events as frame numbers of the ORIGINAL video, events_ms from real frame timing, the signals,
    the method used and the peak quality indicators."""
    from cricket_v2 import timing_events as te
    T = len(pose_clean)
    t = np.asarray(frame_ms, float) if frame_ms is not None and len(frame_ms) == T else np.arange(T) * 1000.0 / fps
    t = t - t[0] if len(t) else t
    if is_uniform(t, fps):
        ev = te.compute_timing_events(pose_clean, W, H, fps)
        ev_ms = {k: (float(t[ev[k]]) if ev.get(k) is not None else None) for k in EVENTS}
        method = "evenly spaced frames: detector on the original frames; times from " + ("decoder timestamps" if frame_ms is not None else "frame index / fps")
        frames = {k: ev.get(k) for k in EVENTS}; sig_t = t
    else:
        grid, pu = _resample(np.asarray(pose_clean, np.float32), t, fps)
        ev = te.compute_timing_events(pu, W, H, fps)
        ev_ms = {k: (float(grid[ev[k]]) if ev.get(k) is not None else None) for k in EVENTS}
        frames = {k: (int(np.argmin(np.abs(t - ev_ms[k]))) if ev_ms[k] is not None else None) for k in EVENTS}   # nearest real frame
        method = "variable frame rate: pose resampled to an even time grid before the detector; times from decoder timestamps"
        sig_t = grid
    return dict(frames=frames, events_ms=ev_ms, detector=ev, method=method, signal_times_ms=sig_t,
                peak_quality=peak_quality(ev, fps, pose_clean if is_uniform(t, fps) else None))


def peak_quality(ev, fps, pose_clean=None) -> dict:
    """Warnings about the hand-speed peak of one clip (heuristics; NOT a validated confidence)."""
    hand = (ev.get("signals") or {}).get("hand"); p0 = ev.get("peak_hand_speed"); out = dict(warnings=[])
    if hand is None or p0 is None:
        out["warnings"].append("no hand-speed peak found"); out["level"] = "not found"; return out
    h = np.asarray(hand, float); T = len(h); pk = float(h[p0]); med = float(np.nanmedian(h)) if np.isfinite(h).any() else np.nan
    out["prominence"] = round(pk / med, 2) if med and np.isfinite(med) and med > 0 else None
    far = np.ones(T, bool); r = int(round(0.3 * fps)); far[max(0, p0 - r):p0 + r + 1] = False
    second = float(np.nanmax(h[far])) if far.any() and np.isfinite(h[far]).any() else 0.0
    out["second_peak_ratio"] = round(second / pk, 2) if pk > 0 else None
    if pose_clean is not None:
        w = int(round(0.25 * fps)); seg = np.asarray(pose_clean)[max(0, p0 - w):p0 + w + 1, 15, 0]
        out["missing_pose_near_peak"] = round(float(np.mean(~np.isfinite(seg))), 2) if len(seg) else None
    if out.get("second_peak_ratio") is not None and out["second_peak_ratio"] >= 0.8:
        out["warnings"].append("another, almost equally fast hand movement more than 0.3 s away - the peak may be the wrong movement")
    if out.get("prominence") is not None and out["prominence"] < 3:
        out["warnings"].append("the peak is not much faster than the rest of the clip")
    if (out.get("missing_pose_near_peak") or 0) > 0.2:
        out["warnings"].append("more than 20 % of pose frames missing within 0.25 s of the peak")
    if p0 < 0.02 * T or p0 > 0.98 * T:
        out["warnings"].append("the peak is at the very start or end of the clip")
    out["level"] = "normal" if not out["warnings"] else "reduced"
    return out
