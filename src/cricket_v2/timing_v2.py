"""Camera-robust timing events (v2.1). The PRODUCTION detector timing_events.compute_timing_events is called UNCHANGED;
only its input is cleaned:
  1. identity filter - drop pose frames inconsistent with their neighbours (MediaPipe briefly locking onto another body:
     hip centre > 1 torso length from the local median, or torso length outside 0.6-1.6 x the local median, +/-0.25 s);
  2. camera stabilisation - landmarks mapped into frame-0 coordinates with the estimated background motion.
Validation (results/diagnostics/timing_v2_validation_*, manual annotations of 7 clips, 100 ms tolerance):
  peak hand speed   production 2/7 within 100 ms (MAE 550 ms)  ->  v2.1 4/7 (MAE 167 ms)
  stride completion production 0/7 (2 detected)                ->  v2.1 3/7 (4 detected, MAE 92 ms)
  stride start      production 0/7 (2 detected)                ->  v2.1 2/7 (5 detected, MAE 307 ms)
  downswing onset   production 0/7 (4 detected)                ->  v2.1 1/7 (6 detected, MAE 211 ms)
Only 7 annotated clips from one session/batter: these are indicative numbers, reported with every result.
"""
from __future__ import annotations
import numpy as np
from . import timing_events as te
from .video_analysis import stabilise, camera_speed_torso_s

EVENTS = ["stride_init", "stride_complete", "downswing_onset", "peak_hand_speed"]
# measured on the annotated clips (see module docstring); used to attach an honest uncertainty to each event
VALIDATION = {"n_clips": 7, "tolerance_ms": 100,
              "peak_hand_speed": dict(within=4, detected=7, mae_ms=167), "stride_complete": dict(within=3, detected=4, mae_ms=92),
              "stride_init": dict(within=2, detected=5, mae_ms=307), "downswing_onset": dict(within=1, detected=6, mae_ms=211)}
RELIABLE_ENOUGH_FOR_COACHING = {"peak_hand_speed"}          # >= half of annotated clips within tolerance


def identity_filter(pose, W, H, fps, win_s=0.25, max_jump=1.0, ratio=(0.6, 1.6)):
    p = pose.copy(); xy = np.stack([p[:, :, 0] * W, p[:, :, 1] * H], -1)
    sh = (xy[:, 11] + xy[:, 12]) / 2; hp = (xy[:, 23] + xy[:, 24]) / 2; tl = np.linalg.norm(sh - hp, axis=1)
    valid = np.isfinite(tl); k = max(2, int(round(win_s * fps))); bad = np.zeros(len(p), bool)
    for t in np.where(valid)[0]:
        nb = [i for i in range(max(0, t - k), min(len(p), t + k + 1)) if i != t and valid[i]]
        if len(nb) < 3:
            continue
        mh = np.median(hp[nb], axis=0); mt = np.median(tl[nb])
        if np.linalg.norm(hp[t] - mh) > max_jump * mt or not (ratio[0] * mt <= tl[t] <= ratio[1] * mt):
            bad[t] = True
    p[bad] = np.nan
    return p, int(bad.sum())


def compute(analysis: dict) -> dict:
    """analysis = video_analysis.analyse_camera1(...) output. Returns the production event dict plus v2.1 metadata."""
    W, H, fps = analysis["W"], analysis["H"], analysis["fps"]
    pose, n_rej = identity_filter(analysis["pose_full"], W, H, fps)
    cam = analysis.get("cam")
    stab_used = cam is not None
    if stab_used:
        pose = stabilise(pose, cam, W, H)
    ev = te.compute_timing_events(pose, W, H, fps)
    raw = te.compute_timing_events(analysis["pose_full"], W, H, fps)        # production result, kept for comparison
    out = {k: ev.get(k) for k in ("front_foot", *EVENTS)}
    out["notes"] = list(ev.get("notes", []))
    out["method"] = "v2.1: identity filter + camera stabilisation + production detector"
    out["identity_rejected_frames"] = n_rej
    out["production_events"] = {k: raw.get(k) for k in EVENTS}
    out["signals"] = {k: (np.asarray(v).tolist() if v is not None else None) for k, v in (ev.get("signals") or {}).items()}
    torso = ev.get("torso_px")
    if stab_used and torso:
        cs = camera_speed_torso_s(cam, W, H, fps, torso); out["camera_speed_torso_s"] = np.nan_to_num(cs, nan=-1).tolist()
        p0 = ev.get("peak_hand_speed"); hand = ev.get("signals", {}).get("hand")
        if p0 is not None and hand is not None and np.isfinite(cs[p0]) and hand[p0] > 0 and cs[p0] > hand[p0]:
            out["notes"].append("camera moved faster than the stabilised hands at the peak frame - peak may be unreliable")
    out["uncertainty"] = {k: dict(VALIDATION[k], coaching_use=k in RELIABLE_ENOUGH_FOR_COACHING) for k in EVENTS}
    out["uncertainty"]["n_clips"] = VALIDATION["n_clips"]
    out["fps"] = fps
    out["events_ms"] = {k: (1000.0 * out[k] / fps if out[k] is not None else None) for k in EVENTS}
    return out
