"""Batting technique MEASUREMENTS from Camera 1 pose (stance, stride, head position, front knee, balance).

What these numbers are: 2-D image-plane geometry of MediaPipe landmarks, in torso lengths (shoulder-centre to hip-centre)
and degrees, after the same identity filter and camera stabilisation as the timing analysis. They depend on where the
camera stands, so they are only compared with clips filmed from the same camera position (a 'reference profile').
Camera view matters: your phone clips are filmed FRONT-ON (from the bowler's end), so 'stride' and 'head vs front foot' are
sideways image offsets there, not the forward stride; coaching conventions that assume a side-on view are only applied when
the camera view is declared side-on (--camera-view side_on).
What they are NOT: they are not checked against expert labels or a motion-capture system (none exists for these clips),
so no number here is a validated accuracy claim. Two checks are attached to every value:
  * jitter      - spread of the value over +/-2 frames around its anchor (pose noise);
  * sensitivity - change of the value when its anchor event moves by the event's measured timing error
                  (peak hand speed ~167 ms, stride completion ~92 ms, stride start ~307 ms).
A value whose sensitivity is large compared with the differences between your own clips is marked 'unstable' and is not
used for coaching.
Anchors: stance = 0.5 s before stride start (or before the first movement); plant = stride completion;
contact proxy = peak hand speed (NOT detected bat-ball contact).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

NOSE, L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 11, 12, 23, 24, 25, 26, 27, 28
EVENT_MAE_MS = dict(stride_init=307, stride_complete=92, downswing_onset=211, peak_hand_speed=167)

METRICS = {   # key: (label, unit, anchor, coaching heuristic or None)
    "stance_width": ("Stance width (ankle to ankle)", "torso lengths", "stance", None),
    "stance_knee_angle": ("Knee bend in stance (hip-knee-ankle, 180 = straight)", "deg", "stance", None),
    "stance_stillness": ("Hip movement while waiting (lower = stiller)", "torso lengths", "stance", None),
    "shoulder_tilt_stance": ("Shoulder line tilt in stance", "deg", "stance", None),
    "stride_length": ("Change of foot spacing in the image at foot plant (forward stride only if filmed side-on)", "torso lengths", "plant", None),
    "front_knee_plant": ("Front knee angle at foot plant", "deg", "plant", None),
    "head_vs_front_foot": ("Head offset from the front foot, image-horizontal, at the hand-speed peak (+ = beyond the foot in the stride direction; "
                           "side-on view: along the stride; front-on view: sideways)", "torso lengths", "contact", "head_over_front_foot"),
    "front_knee_contact": ("Front knee angle at the hand-speed peak", "deg", "contact", None),
    "head_drop": ("Head lowering from stance to the hand-speed peak", "torso lengths", "contact", None),
    "follow_through_sway": ("Hip sway in the 0.5 s after the hand-speed peak (lower = more balanced)", "torso lengths", "after", None),
}
HEURISTICS = {
    "head_over_front_foot": ("Coaching convention for front-foot drives: the head should be over, or slightly beyond, the front foot "
                             "when the ball is struck. This is a coaching rule of thumb, not a measured fact about good technique."),
}


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    return np.degrees(np.arccos(np.clip(np.sum(v1 * v2, -1) / np.where(n > 0, n, np.nan), -1, 1)))


def _xy(pose, W, H):
    return np.stack([pose[:, :, 0] * W, pose[:, :, 1] * H], -1)


def _med(series, f, half=2):
    T = len(series); lo, hi = max(0, f - half), min(T, f + half + 1)
    w = np.asarray(series[lo:hi], float); w = w[np.isfinite(w)]
    if len(w) == 0: return np.nan, np.nan
    return float(np.median(w)), float(np.max(w) - np.min(w)) if len(w) > 1 else 0.0


def compute(pose_clean, W, H, fps, events: dict, front_foot: str | None) -> dict:
    """pose_clean: identity-filtered, stabilised (T,33,3) normalised landmarks; events: frame numbers (may be None)."""
    xy = _xy(pose_clean, W, H); T = len(xy)
    sh = (xy[:, L_SH] + xy[:, R_SH]) / 2; hp = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    torso = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))
    out = dict(values={}, notes=[], anchors={}, torso_px=torso)
    if not np.isfinite(torso) or torso <= 1:
        out["notes"].append("torso length unavailable - no technique measurements"); return out
    fa, ba = (L_ANK, R_ANK) if front_foot == "left" else (R_ANK, L_ANK) if front_foot == "right" else (None, None)
    fk, fh = (L_KNEE, L_HIP) if front_foot == "left" else (R_KNEE, R_HIP)
    ankle_d = np.linalg.norm(xy[:, L_ANK] - xy[:, R_ANK], axis=1) / torso
    knees = np.nanmean(np.stack([_angle(xy[:, L_HIP], xy[:, L_KNEE], xy[:, L_ANK]), _angle(xy[:, R_HIP], xy[:, R_KNEE], xy[:, R_ANK])]), 0)
    tilt = np.degrees(np.arctan2(xy[:, R_SH, 1] - xy[:, L_SH, 1], np.abs(xy[:, R_SH, 0] - xy[:, L_SH, 0])))
    k = lambda ms: max(1, int(round(ms * fps / 1000.0)))
    si, sc, pk = events.get("stride_init"), events.get("stride_complete"), events.get("peak_hand_speed")
    # ---- stance window: 0.5 s ending at stride start (or 0.6 s before the peak if stride start is unknown)
    end = si if si is not None else (pk - k(600) if pk is not None else None)
    if end is not None and end > 3:
        s0 = max(0, end - k(500)); out["anchors"]["stance"] = [int(s0), int(end)]
        def stance_val(series, s0_, e_):
            w = np.asarray(series[s0_:e_], float); w = w[np.isfinite(w)]
            return float(np.median(w)) if len(w) >= 3 else np.nan
        def stance_metric(series):
            v = stance_val(series, s0, end); sh_ = k(EVENT_MAE_MS["stride_init"] if si is not None else EVENT_MAE_MS["peak_hand_speed"])
            alt = [stance_val(series, max(0, s0 + d), max(1, end + d)) for d in (-sh_, sh_)]
            alt = [a for a in alt if np.isfinite(a)]
            return v, 0.0, (max(abs(a - v) for a in alt) if alt and np.isfinite(v) else np.nan)
        out["values"]["stance_width"] = stance_metric(ankle_d)
        out["values"]["stance_knee_angle"] = stance_metric(knees)
        out["values"]["shoulder_tilt_stance"] = stance_metric(tilt)
        def still(a_, b_):
            hw = hp[max(0, a_):max(1, b_)]; hw = hw[np.isfinite(hw).all(1)]
            return float(np.std(hw[:, 0]) / torso) if len(hw) >= 5 else np.nan
        v0 = still(s0, end)
        if np.isfinite(v0):
            sh_ = k(EVENT_MAE_MS["stride_init"] if si is not None else EVENT_MAE_MS["peak_hand_speed"])
            alt = [x for x in (still(s0 - sh_, end - sh_), still(s0 + sh_, end + sh_)) if np.isfinite(x)]
            out["values"]["stance_stillness"] = (v0, 0.0, max(abs(x - v0) for x in alt) if alt else np.nan)
    else:
        out["notes"].append("no stance window (stride start and hand-speed peak unknown)")
    def at(series, f, ev):
        v, j = _med(series, f); d = k(EVENT_MAE_MS[ev])
        alt = [_med(series, int(np.clip(f + s, 0, T - 1)))[0] for s in (-d, d)]
        alt = [a for a in alt if np.isfinite(a)]
        return v, j, (max(abs(a - v) for a in alt) if alt and np.isfinite(v) else np.nan)
    if fa is None:
        out["notes"].append("front foot unknown - front-foot measurements skipped")
    if sc is not None and fa is not None:
        out["anchors"]["plant"] = int(sc)
        base0 = out["values"].get("stance_width", (np.nan,))[0]
        sl = at(ankle_d, sc, "stride_complete")
        out["values"]["stride_length"] = (sl[0] - base0 if np.isfinite(base0) else np.nan, sl[1], sl[2])
        out["values"]["front_knee_plant"] = at(_angle(xy[:, fh], xy[:, fk], xy[:, fa]), sc, "stride_complete")
    elif fa is not None:
        out["notes"].append("stride completion not detected - plant measurements skipped")
    if pk is not None and fa is not None:
        out["anchors"]["contact"] = int(pk)
        st = out["anchors"].get("stance")
        f0 = xy[st[0]:st[1], fa, 0] if st else np.array([])
        f0 = float(np.nanmedian(f0)) if np.isfinite(f0).any() else np.nan
        direction = np.sign(_med(xy[:, fa, 0], pk)[0] - f0) if np.isfinite(f0) else np.nan
        if not np.isfinite(direction) or direction == 0:
            direction = np.sign(_med(xy[:, fa, 0], pk)[0] - _med(xy[:, ba, 0], pk)[0])     # front foot is ahead of the back foot
        head_rel = direction * (xy[:, NOSE, 0] - xy[:, fa, 0]) / torso
        out["values"]["head_vs_front_foot"] = at(head_rel, pk, "peak_hand_speed")
        out["values"]["front_knee_contact"] = at(_angle(xy[:, fh], xy[:, fk], xy[:, fa]), pk, "peak_hand_speed")
        if st:
            n0 = float(np.nanmedian(xy[st[0]:st[1], NOSE, 1])) if np.isfinite(xy[st[0]:st[1], NOSE, 1]).any() else np.nan
            hd = at((xy[:, NOSE, 1] - n0) / torso, pk, "peak_hand_speed"); out["values"]["head_drop"] = hd
        def sway(f):
            f = int(np.clip(f, 0, T - 1)); w = hp[f:min(T, f + k(500))]; w = w[np.isfinite(w).all(1)]
            return float((w[:, 0].max() - w[:, 0].min()) / torso) if len(w) >= 5 else np.nan
        v0 = sway(pk)
        if np.isfinite(v0):
            d = k(EVENT_MAE_MS["peak_hand_speed"]); alt = [x for x in (sway(pk - d), sway(pk + d)) if np.isfinite(x)]
            out["values"]["follow_through_sway"] = (v0, 0.0, max(abs(x - v0) for x in alt) if alt else np.nan)
        else:
            out["notes"].append("too few pose frames after the hand-speed peak for the balance measurement")
    # tidy: (value, jitter, sensitivity) -> dict, NaN -> None
    clean = {}
    for key, (v, j, s) in out["values"].items():
        if not np.isfinite(v): continue
        lab, unit, anchor, heur = METRICS[key]
        clean[key] = dict(value=round(float(v), 3), jitter=None if not np.isfinite(j) else round(float(j), 3),
                          sensitivity=None if not np.isfinite(s) else round(float(s), 3), unit=unit, label=lab, anchor=anchor, heuristic=heur)
    out["values"] = clean
    return out


def from_analysis(A: dict, tim: dict) -> dict:
    """Run on video_analysis output + timing_v2 output (same cleaning as timing)."""
    from .timing_v2 import identity_filter
    from .video_analysis import stabilise
    pose, _ = identity_filter(A["pose_full"], A["W"], A["H"], A["fps"])
    if A.get("cam") is not None:
        pose = stabilise(pose, A["cam"], A["W"], A["H"])
    ev = {k: tim.get(k) for k in ("stride_init", "stride_complete", "downswing_onset", "peak_hand_speed")}
    return compute(pose, A["W"], A["H"], A["fps"], ev, tim.get("front_foot"))


# ------------------------------------------------------------------ personal reference (same camera position only)
def load_reference(path) -> dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else dict(profile=p.stem, clips=[])


MIN_REF_CONTEXT = 3      # show your range from 3 clips on
MIN_REF_JUDGE = 5        # judge 'outside your range' only from 5 clips on (fixed in advance: with 3-4 clips a normal clip falls
                         # outside the range of the others 40-50 % of the time by chance; measured 29 % on the 13 phone clips)


def compare(tech: dict, reference: dict, shot: str | None, clip: str, min_n: int = MIN_REF_CONTEXT, judge_n: int = MIN_REF_JUDGE) -> dict:
    """Compare each measured value with the same measurement in your own reference clips of the same shot (the analysed clip
    itself is always excluded). With >= judge_n clips: 'outside' when the value is beyond your range by more than its
    sensitivity. With fewer: 'context_only' (range shown, no judgement)."""
    refs = [r for r in reference.get("clips", []) if r.get("clip") != clip and (shot is None or r.get("shot") == shot)]
    res = {}
    for key, m in tech.get("values", {}).items():
        vals = [r["values"][key]["value"] for r in refs if key in r.get("values", {})]
        if len(vals) < min_n:
            res[key] = dict(status="no_reference", n=len(vals)); continue
        lo, hi = float(np.min(vals)), float(np.max(vals)); med = float(np.median(vals)); spread = hi - lo
        sens = m.get("sensitivity") or 0.0
        unstable = spread > 0 and sens > 0.5 * spread
        if unstable:
            st = "unstable"
        elif len(vals) < judge_n:
            st = "context_only"
        elif m["value"] > hi + sens: st = "above_your_range"
        elif m["value"] < lo - sens: st = "below_your_range"
        else: st = "within_your_range"
        res[key] = dict(status=st, n=len(vals), ref_min=round(lo, 3), ref_max=round(hi, 3), ref_median=round(med, 3))
    return dict(profile=reference.get("profile"), shot=shot, n_reference_clips=len(refs), metrics=res)
