"""Timing events from Camera 1 pose. PORTED UNCHANGED from AI_Cricket_Timing_11Clip_Validation_FINAL.ipynb (cell 7).

Reused as-is on purpose; only the constants (cell 1) are copied in. Outputs are ESTIMATES: not validated until
compared with manual annotations (see timing_eval.py / annotate_events.py). Peak hand speed is a proxy for
shot-execution timing, NOT bat-ball contact.
Input: pose (T, 33, 3) normalised MediaPipe landmarks, NaN rows for frames without pose; image size W,H; fps (read from the file).
"""
import numpy as np

# ---- constants copied from the notebook's configuration cell ----
BASELINE_WINDOW_S = 0.5
BASELINE_SEARCH_FRAC = 0.5
K_SIGMA = 5.0
MIN_SUSTAIN_S = 0.05
STRIDE_MIN_PEAK_FRAC = 0.25
SMOOTH_WINDOW_S = 0.07
MAX_INTERP_GAP_FRAMES = 5

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_ANK, R_ANK = 11, 12, 15, 16, 23, 24, 27, 28
KEY_LM = [L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_ANK, R_ANK]

def _odd(n):
    n = int(max(3, round(n)))
    return n if n % 2 == 1 else n + 1

def interpolate_gaps(a, max_gap):
    out = a.copy(); T = len(a); isn = np.isnan(a); i = 0
    while i < T:
        if isn[i]:
            j = i
            while j < T and isn[j]: j += 1
            if i > 0 and j < T and (j - i) <= max_gap:
                out[i:j] = np.interp(np.arange(i, j), [i - 1, j], [a[i - 1], a[j]])
            i = j
        else:
            i += 1
    return out

def smooth_nan(x, win):
    valid = ~np.isnan(x); k = np.ones(win)
    num = np.convolve(np.where(valid, x, 0.0), k, mode="same")
    den = np.convolve(valid.astype(float), k, mode="same")
    out = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    out[~valid] = np.nan
    return out

def prepare_landmarks(pose, W, H, fps):
    xy = pose[:, :, :2].astype(float).copy()
    xy[:, :, 0] *= W; xy[:, :, 1] *= H                       # normalised -> pixels (isotropic distances)
    win = _odd(SMOOTH_WINDOW_S * fps)
    for l in KEY_LM:
        for c in (0, 1):
            xy[:, l, c] = smooth_nan(interpolate_gaps(xy[:, l, c], MAX_INTERP_GAP_FRAMES), win)
    return xy

def torso_reference(xy):
    sh = (xy[:, L_SH] + xy[:, R_SH]) / 2.0; hp = (xy[:, L_HIP] + xy[:, R_HIP]) / 2.0
    d = np.linalg.norm(sh - hp, axis=1)
    return float(np.nanmedian(d)) if np.isfinite(d).any() else float("nan")

def norm_speed(p, fps, torso):
    # torso-lengths per second (central difference)
    if len(p) < 3: return np.full(len(p), np.nan)
    return np.linalg.norm(np.gradient(p, axis=0), axis=1) * fps / torso

def adaptive_threshold(sig, fps, search_end):
    n = int(max(3, round(BASELINE_WINDOW_S * fps)))
    last_start = int(max(0, min(search_end * BASELINE_SEARCH_FRAC, search_end - n)))
    best = None
    for s in range(0, last_start + 1):
        w = sig[s:s + n]
        if len(w) < n or np.isnan(w).mean() > 0.2: continue
        m = np.nanmean(w)
        if best is None or m < best[0]: best = (m, s)
    if best is None: return None
    s = best[1]; w = sig[s:s + n]; w = w[~np.isnan(w)]
    med = float(np.median(w)); sigma = float(1.4826 * np.median(np.abs(w - med)))
    thr = float(max(med + K_SIGMA * sigma, w.max()))
    return dict(threshold=thr, baseline_median=med, baseline_sigma=sigma, baseline_start=int(s), baseline_end=int(s + n))

def first_sustained(sig, thr, start, end, n, above=True):
    end = min(end, len(sig))
    for i in range(max(0, int(start)), end - n + 1):
        w = sig[i:i + n]
        if np.isnan(w).any(): continue
        if (above and (w > thr).all()) or ((not above) and (w <= thr).all()): return int(i)
    return None

def first_prominent_run(sig, thr, start, end, n, min_peak):
    # first sustained threshold crossing whose contiguous above-threshold run reaches at least min_peak
    # (guards against brief noise bursts just above the baseline-derived threshold being taken as the stride)
    end = min(end, len(sig)); i = max(0, int(start))
    while i <= end - n:
        s = first_sustained(sig, thr, i, end, n, above=True)
        if s is None: return None
        j = s
        while j < end and np.isfinite(sig[j]) and sig[j] > thr: j += 1
        if np.nanmax(sig[s:j]) >= min_peak: return int(s)
        i = j + 1
    return None

def compute_timing_events(pose, W, H, fps):
    out = dict(front_foot=None, stride_init=None, stride_complete=None, downswing_onset=None,
               peak_hand_speed=None, notes=[], thresholds={}, torso_px=None, signals={})
    notes = out["notes"]; T = pose.shape[0]
    xy = prepare_landmarks(pose, W, H, fps)
    torso = torso_reference(xy)
    if not np.isfinite(torso) or torso <= 1.0:
        notes.append("torso length could not be estimated from pose -> no timing events"); return out
    out["torso_px"] = torso
    n_sus = int(max(2, round(MIN_SUSTAIN_S * fps)))

    hand_xy = (xy[:, L_WR] + xy[:, R_WR]) / 2.0              # both wrists required (no mixed definitions)
    hand = norm_speed(hand_xy, fps, torso)
    aL, aR = norm_speed(xy[:, L_ANK], fps, torso), norm_speed(xy[:, R_ANK], fps, torso)
    out["signals"] = dict(hand=hand, ankle_L=aL, ankle_R=aR)
    if not np.isfinite(hand).any():
        notes.append("hand speed unavailable (wrist landmarks missing)"); return out

    p0 = int(np.nanargmax(hand))                             # measured peak of the hand-speed proxy (global maximum in clip)
    out["peak_hand_speed"] = p0
    if p0 < 0.02 * T or p0 > 0.98 * T: notes.append("peak hand speed lies at the very start/end of the clip - check pose quality")

    thL, thR = adaptive_threshold(aL, fps, p0), adaptive_threshold(aR, fps, p0)
    thH = adaptive_threshold(hand, fps, p0)
    out["thresholds"] = dict(hand=thH, ankle_L=thL, ankle_R=thR)
    if thL is None or thR is None:
        notes.append("ankle baseline window not found -> stride events unavailable")
    else:
        act = {}
        for name, a, th in (("left", aL, thL), ("right", aR, thR)):
            act[name] = float(np.nansum(np.clip(a - th["threshold"], 0, None)[:p0 + 1]))
        front = "left" if act["left"] >= act["right"] else "right"
        out["front_foot"] = front
        a_f, th_f = (aL, thL) if front == "left" else (aR, thR)
        out["signals"]["ankle_front"] = a_f
        seg0 = a_f[th_f["baseline_end"]:p0 + 1]
        pk0 = float(np.nanmax(seg0)) if seg0.size and np.isfinite(seg0).any() else float("nan")
        si = (first_prominent_run(a_f, th_f["threshold"], th_f["baseline_end"], p0 + 1, n_sus, STRIDE_MIN_PEAK_FRAC * pk0)
              if np.isfinite(pk0) else None)
        out["stride_init"] = si
        if si is None:
            notes.append("front-ankle speed never exceeded its adaptive threshold before peak hand speed")
        else:
            seg = a_f[si:p0 + 1]
            pk = si + int(np.nanargmax(seg)) if np.isfinite(seg).any() else si
            sc = first_sustained(a_f, th_f["threshold"], pk, len(a_f), n_sus, above=False)
            out["stride_complete"] = sc
            if sc is None: notes.append("front-ankle speed did not return below threshold (stride completion unavailable)")
            elif sc > p0: notes.append("stride completion detected AFTER peak hand speed - check")
    if thH is None:
        notes.append("hand baseline window not found -> downswing onset unavailable")
    elif hand[p0] <= thH["threshold"]:
        notes.append("peak hand speed does not exceed its adaptive threshold -> downswing onset unavailable")
    else:
        lower = out["stride_init"] if out["stride_init"] is not None else thH["baseline_end"]
        i = p0
        while i - 1 >= lower and np.isfinite(hand[i - 1]) and hand[i - 1] > thH["threshold"]: i -= 1
        out["downswing_onset"] = int(i)
        if i == lower: notes.append("downswing onset reached the search bound (hand speed stayed above threshold) - check visually")
        sc = out["stride_complete"]
        if sc is not None and out["downswing_onset"] < sc: notes.append("downswing onset precedes stride completion (overlapping phases)")
    return out

