"""Camera 1 <-> Camera 2 synchronisation, estimated PER CLIP on a common clock (seconds). No fixed frame offset is assumed.

Convention: cam2_time = cam1_time + offset_s   (so an event at t1 on Camera 1 appears at t1 + offset_s on Camera 2).
estimate_offset() cross-correlates two 1-D activity signals that both cameras see (e.g. the audio envelope of the bat/ball
sound, or motion energy in a region visible to both). The cameras see different scenes, so the visual version alone is weak -
the audio route (shared sound, e.g. impact or a clap) is the most defensible common event. Confidence = height of the best
peak above the best peak outside +/-0.1 s of it, so ambiguous (multi-peak) signals score low.
A global offset is only called 'supported' when >= min_clips estimates agree within tol_s; it is NEVER auto-marked validated -
validation needs a manual visual check (manual_check=True).
"""
from __future__ import annotations
import numpy as np, pandas as pd, subprocess, tempfile, wave
from pathlib import Path


def _znorm(a):
    a = np.asarray(a, float); a = a - np.nanmean(a); s = np.nanstd(a)
    return np.nan_to_num(a / s if s > 0 else a)


def resample(sig, fps, dt=0.01, t_end=None):
    sig = np.asarray(sig, float); t = np.arange(len(sig)) / fps
    t_end = t[-1] if t_end is None else t_end
    grid = np.arange(0, t_end, dt); return grid, np.interp(grid, t, np.nan_to_num(sig))


def estimate_offset(sig1, fps1, sig2, fps2, max_lag_s=1.0, dt=0.01, exclude_s=0.1) -> dict:
    _, a = resample(sig1, fps1, dt); _, b = resample(sig2, fps2, dt)
    a, b = _znorm(a), _znorm(b); L = int(round(max_lag_s / dt)); lags = np.arange(-L, L + 1); c = np.zeros(len(lags))
    for i, k in enumerate(lags):                       # corr(k) = mean( a(t) * b(t + k) ) over the overlap
        x = a[max(0, -k):len(a) - max(0, k)]; y = b[max(0, k):len(b) - max(0, -k)][:len(x)]; x = x[:len(y)]
        c[i] = float(np.mean(x * y)) if len(x) > 10 else -1
    i0 = int(np.argmax(c)); ex = int(round(exclude_s / dt)); mask = np.abs(lags - lags[i0]) > ex
    second = float(np.max(c[mask])) if mask.any() else 0.0
    return dict(offset_s=float(lags[i0] * dt), corr=float(c[i0]), runner_up=second, confidence=float(max(0.0, c[i0] - second)),
                status="estimate_weak" if c[i0] < 0.3 or c[i0] - second < 0.05 else "estimate")


def audio_envelope(video_path, win_s=0.01):
    """RMS envelope of the video's audio track via ffmpeg (must be installed). Returns (env, env_fps). Untested here."""
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        subprocess.run(["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True, capture_output=True)
        with wave.open(str(wav)) as w: x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float); sr = w.getframerate()
    n = int(sr * win_s); m = len(x) // n; env = np.sqrt((x[:m * n].reshape(m, n) ** 2).mean(axis=1)); return env, 1.0 / win_s


def summarize(offsets: pd.DataFrame, tol_s: float = 0.05, min_clips: int = 5, manual_check: bool = False) -> dict:
    """offsets: one row per clip with column offset_s (and optional confidence). Does not trust weak estimates."""
    d = offsets.dropna(subset=["offset_s"])
    if "status" in d.columns: d = d[d["status"] == "estimate"]
    n = len(d)
    if n == 0: return dict(n=0, status="NOT VALIDATED: no usable estimates")
    med = float(d["offset_s"].median()); mad = float(1.4826 * (d["offset_s"] - med).abs().median())
    out = dict(n=n, median_s=med, mad_s=mad, min_s=float(d["offset_s"].min()), max_s=float(d["offset_s"].max()))
    stable = n >= min_clips and mad <= tol_s and (out["max_s"] - out["min_s"]) <= 3 * tol_s
    out["global_offset_defensible"] = bool(stable)
    out["status"] = ("VALIDATED (manual check confirmed)" if stable and manual_check else
                     "SUPPORTED by data, NOT VALIDATED (needs manual visual check)" if stable else "NOT VALIDATED: offsets vary or too few clips - use per-clip offsets")
    return out


def cam1_time_from_cam2_frame(frame2, fps2, offset_s):
    return frame2 / fps2 - offset_s
