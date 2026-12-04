"""Automatic ball tracking from RAW detection candidates. No manual edits; every decision is recorded.

Method (first-order DP + post checks):
  1. Nodes = plausible candidates (status 'raw'). A path takes at most one node per frame.
  2. Link i->j allowed if 1 <= frame gap <= max_gap+1 and displacement <= max_speed_px * gap (speed gate).
  3. Path score = sum(node reward = base + conf_weight*conf) - sum(link penalties: distance & gap). Best path by DP.
  4. Acceleration check on the chosen path: a point whose deviation from the line through its neighbours exceeds
     accel_tol_px is rejected (recorded as rejected_accel).
  5. Gap filling only between two ACCEPTED points, gap <= max_interp_gap; optional local re-detection callback first.
Everything not on the final path keeps its row with a reason. Output CSVs are written by write_tracking_outputs().
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np, pandas as pd


@dataclass
class TrackParams:
    max_speed_px: float = 300.0       # px per frame; SET PER CAMERA (baseline notebook used 0.10 * frame diagonal)
    max_gap: int = 5
    max_interp_gap: int = 3
    conf_weight: float = 2.0
    base_reward: float = 1.0
    dist_penalty: float = 1.5         # x (dist / (max_speed*gap))
    gap_penalty: float = 0.4
    accel_tol_px: float = 60.0
    min_track_points: int = 8


def _best_path(fr, xy, conf, p: TrackParams):
    n = len(fr); order = np.lexsort((np.arange(n), fr)); fr, xy, conf = fr[order], xy[order], conf[order]
    score = p.base_reward + p.conf_weight * conf; prev = np.full(n, -1)
    node = score.copy()
    for j in range(n):
        for i in range(j - 1, -1, -1):
            gap = fr[j] - fr[i]
            if gap < 1: continue
            if gap > p.max_gap + 1: break
            d = float(np.hypot(*(xy[j] - xy[i])))
            if d > p.max_speed_px * gap: continue
            s = node[i] + score[j] - p.dist_penalty * d / (p.max_speed_px * gap) - p.gap_penalty * (gap - 1)
            if s > node[j]: node[j] = s; prev[j] = i
    if n == 0: return [], order
    j = int(np.argmax(node)); path = []
    while j != -1: path.append(j); j = prev[j]
    return path[::-1], order


def track(cands: pd.DataFrame, params: TrackParams | None = None, redetect=None):
    """cands: rows with frame, cand, x, y, confidence, status ('raw' = plausible). redetect(frame, (x_pred,y_pred)) -> (x,y,conf)|None.
    Returns (decisions, track, summary). decisions has one row per input candidate."""
    p = params or TrackParams()
    d = cands.copy().reset_index(drop=True)
    d["decision"] = ""; d["reason"] = ""
    ok = (d["cand"] >= 0) & (d["status"] == "raw")
    pre = ~ok & (d["cand"] >= 0)
    d.loc[pre, "decision"] = "rejected_prefilter"; d.loc[pre, "reason"] = d.loc[pre, "status"]
    err = d["cand"] < 0
    d.loc[err, "decision"] = "error_frame"; d.loc[err, "reason"] = d.loc[err, "status"]
    nodes = d[ok]
    if len(nodes) == 0:
        return d, pd.DataFrame(columns=["frame", "x", "y", "confidence", "source", "status"]), dict(status="no_candidates", n_points=0)
    fr = nodes["frame"].to_numpy(int); xy = nodes[["x", "y"]].to_numpy(float); conf = nodes["confidence"].to_numpy(float)
    path, order = _best_path(fr, xy, conf, p)
    idx = nodes.index.to_numpy()[order]
    on_path = set(idx[path])
    for i in nodes.index:
        if i not in on_path: d.loc[i, ["decision", "reason"]] = ["rejected_no_consistent_link", "not on best temporally consistent path"]
    keep = [i for i in idx[path]]
    # acceleration check (iterate until stable)
    changed = True
    while changed and len(keep) >= 3:
        changed = False
        for k in range(1, len(keep) - 1):
            a, b, c = keep[k - 1], keep[k], keep[k + 1]
            fa, fb, fc = d.loc[[a, b, c], "frame"].to_numpy(float)
            pa, pb, pc = d.loc[[a, b, c], ["x", "y"]].to_numpy(float)
            t = (fb - fa) / max(1e-9, fc - fa); pred = pa + t * (pc - pa)
            if np.hypot(*(pb - pred)) > p.accel_tol_px:
                d.loc[b, ["decision", "reason"]] = ["rejected_accel", f"deviation > {p.accel_tol_px}px from neighbours"]
                keep.pop(k); changed = True; break
    for i in keep: d.loc[i, ["decision", "reason"]] = ["accepted", "on best path"]
    tr = d.loc[keep, ["frame", "x", "y", "confidence"]].copy(); tr["source"] = "rfdetr"; tr["status"] = "detected"
    tr = tr.sort_values("frame").reset_index(drop=True)
    # gap filling
    extra = []
    for a, b in zip(tr.index[:-1], tr.index[1:]):
        fa, fb = int(tr.loc[a, "frame"]), int(tr.loc[b, "frame"]); gap = fb - fa - 1
        if gap < 1: continue
        pa, pb = tr.loc[a, ["x", "y"]].to_numpy(float), tr.loc[b, ["x", "y"]].to_numpy(float)
        for f in range(fa + 1, fb):
            pred = pa + (f - fa) / (fb - fa) * (pb - pa)
            if redetect is not None:
                r = redetect(f, tuple(pred))
                if r is not None and np.hypot(r[0] - pred[0], r[1] - pred[1]) <= p.accel_tol_px:
                    extra.append(dict(frame=f, x=r[0], y=r[1], confidence=r[2], source="local_redetect", status="redetected")); continue
            if gap <= p.max_interp_gap:
                extra.append(dict(frame=f, x=pred[0], y=pred[1], confidence=np.nan, source="interpolation", status="interpolated"))
            else:
                extra.append(dict(frame=f, x=np.nan, y=np.nan, confidence=np.nan, source="none", status="missing_gap_too_long"))
    tr = pd.concat([tr, pd.DataFrame(extra)], ignore_index=True).sort_values("frame").reset_index(drop=True)
    n_det = int((tr["status"] == "detected").sum())
    summary = dict(status="ok" if n_det >= p.min_track_points else "insufficient_points", n_points=n_det,
                   n_interpolated=int((tr["status"] == "interpolated").sum()), n_redetected=int((tr["status"] == "redetected").sum()),
                   n_missing=int((tr["status"] == "missing_gap_too_long").sum()),
                   first_frame=int(tr["frame"].min()), last_frame=int(tr["frame"].max()),
                   n_candidates=int(ok.sum()), n_accepted=n_det, continuity=n_det / max(1, int(tr["frame"].max() - tr["frame"].min() + 1)))
    return d, tr, summary


def write_tracking_outputs(decisions, track_df, summary, out_dir, stem):
    from .safe_io import safe_to_csv, safe_write_json
    safe_to_csv(decisions, f"{out_dir}/{stem}_tracking_decisions.csv")
    safe_to_csv(track_df, f"{out_dir}/{stem}_track.csv")
    safe_write_json(f"{out_dir}/{stem}_track_summary.json", summary)


def plot_trajectory(track_df, out_png, bounce=None, title=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from .safe_io import safe_savefig
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    colors = {"detected": "tab:green", "interpolated": "tab:orange", "redetected": "tab:blue"}
    for st, c in colors.items():
        s = track_df[track_df["status"] == st]; ax[0].scatter(s["x"], s["y"], c=c, s=18, label=st)
    miss = track_df[track_df["status"] == "missing_gap_too_long"]
    ax[0].plot(track_df["x"], track_df["y"], "-", c="gray", lw=0.6)
    if bounce and bounce.get("frame") is not None: ax[0].scatter([bounce["x"]], [bounce["y"]], marker="*", s=220, c="red", label="bounce candidate")
    ax[0].invert_yaxis(); ax[0].set_xlabel("x (px)"); ax[0].set_ylabel("y (px)"); ax[0].set_title(title or "trajectory (image coords)"); ax[0].legend(fontsize=7)
    ax[1].plot(track_df["frame"], track_df["y"], "o-", ms=3); ax[1].invert_yaxis()
    for f in miss["frame"]: ax[1].axvline(f, c="lightgray", lw=0.5)
    if bounce and bounce.get("frame") is not None: ax[1].axvline(bounce["frame"], c="red", ls="--")
    ax[1].set_xlabel("frame"); ax[1].set_ylabel("y (px)"); ax[1].set_title("vertical motion (grey = missing)")
    fig.tight_layout(); safe_savefig(fig, out_png, dpi=110); plt.close(fig)
