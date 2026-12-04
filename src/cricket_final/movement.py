"""Movement trajectories (24 Nov 2026): 2-D joint angles and the hand path through the clip, for display and the report.

Each series is computed from the RAW cleaned pose and, where the signal plan says so, also from the Kalman-filtered pose; the
series shown is the planned one, and the raw series is always kept next to it (R["movement"][...]["raw"]).
These are image-plane measurements from one front-on camera: knee and elbow angles here are 2-D projections, not true joint
flexion, so they are DESCRIPTIVE ONLY - the coach does not use them and no judgement is made from them (see
pipeline.DISABLED_TECHNIQUE for why camera-angle-sensitive values are not coached on).
"""
from __future__ import annotations
import numpy as np

ANGLES = {   # key: (label, (a, vertex, c) for front foot LEFT; mirrored for front foot right)
    "angle_lead_elbow": ("Lead elbow", (11, 13, 15)),
    "angle_back_elbow": ("Back elbow", (12, 14, 16)),
    "angle_front_knee": ("Front knee", (23, 25, 27)),
    "angle_back_knee": ("Back knee", (24, 26, 28)),
}
MIRROR = {11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15, 23: 24, 24: 23, 25: 26, 26: 25, 27: 28, 28: 27}


def _angle(a, b, c):
    v1, v2 = a - b, c - b; n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    return np.degrees(np.arccos(np.clip(np.sum(v1 * v2, -1) / np.where(n > 0, n, np.nan), -1, 1)))


def _r(a, nd=2):
    return [None if not np.isfinite(x) else round(float(x), nd) for x in a]


def _series(pose, W, H, torso, front):
    xy = pose[:, :, :2].astype(float) * [W, H] / torso
    out = {}
    for key, (_, (a, b, c)) in ANGLES.items():
        if front == "right": a, b, c = MIRROR[a], MIRROR[b], MIRROR[c]
        out[key] = _angle(xy[:, a], xy[:, b], xy[:, c])
    hand = (xy[:, 15] + xy[:, 16]) / 2
    out["hand_path"] = hand
    return out


def compute(raw_pose, filtered_pose, W, H, fps, front_foot, plan, frame_ms=None) -> dict:
    """raw_pose / filtered_pose: cleaned (stabilised, identity-filtered) landmarks; filtered_pose may be None when no
    measurement uses the filter. Returns per-measurement dict(values, raw, source)."""
    from .pose_filter import torso_length_px
    torso = torso_length_px(raw_pose, W, H)
    if not np.isfinite(torso) or torso <= 1:
        return dict(available=False, reason="torso length unavailable")
    front = front_foot if front_foot in ("left", "right") else "left"
    raw = _series(raw_pose, W, H, torso, front)
    fil = _series(filtered_pose, W, H, torso, front) if filtered_pose is not None else None
    T = len(raw_pose)
    t = (np.asarray(frame_ms, float)[:T] / 1000.0) if frame_ms is not None and len(frame_ms) >= T else np.arange(T) / float(fps)
    res = dict(available=True, t_s=_r(t, 3), front_foot=front, front_foot_assumed=front_foot not in ("left", "right"),
               units=dict(angles="degrees (2-D image angle; 180 = straight)", hand_path="torso lengths from the image origin (x right, y down)"),
               note="2-D image measurements from one camera position - descriptive only, not used by the coach")
    for key in list(ANGLES) + ["hand_path"]:
        src = plan.source(key) if fil is not None else "raw"
        val = fil[key] if src == "filtered" else raw[key]
        if key == "hand_path":
            res[key] = dict(label="Hand path (wrist midpoint)", source=src, x=_r(val[:, 0], 4), y=_r(val[:, 1], 4),
                            raw=dict(x=_r(raw[key][:, 0], 4), y=_r(raw[key][:, 1], 4)))
        else:
            res[key] = dict(label=ANGLES[key][0], source=src, values=_r(val), raw=_r(raw[key]))
    return res
