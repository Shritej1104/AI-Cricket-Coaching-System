"""Timing-event evaluation against MANUAL reference frames. No reference => no accuracy claim.

Annotations CSV columns: clip, event, frame, fps, annotator      (event in EVENTS; frame in Camera 1 video frames)
Predictions CSV columns: clip, stride_init, stride_complete, downswing_onset, peak_hand_speed (Camera 1 frames), fps
"""
from __future__ import annotations
import numpy as np, pandas as pd

EVENTS = ["stride_init", "stride_complete", "downswing_onset", "peak_hand_speed"]


def evaluate(pred: pd.DataFrame, ann: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for _, a in ann.iterrows():
        p = pred[pred["clip"] == a["clip"]]
        if p.empty: rows.append(dict(clip=a["clip"], event=a["event"], ref_frame=a["frame"], pred_frame=np.nan, fps=a["fps"], err_frames=np.nan, err_ms=np.nan, status="no_prediction_row")); continue
        pf = p.iloc[0][a["event"]]; fps = float(a["fps"])
        if pd.isna(pf): rows.append(dict(clip=a["clip"], event=a["event"], ref_frame=a["frame"], pred_frame=np.nan, fps=fps, err_frames=np.nan, err_ms=np.nan, status="event_not_detected")); continue
        e = float(pf) - float(a["frame"]); rows.append(dict(clip=a["clip"], event=a["event"], ref_frame=a["frame"], pred_frame=pf, fps=fps, err_frames=e, err_ms=1000 * e / fps, status="ok"))
    per = pd.DataFrame(rows); summ = []
    for ev, g in per.groupby("event"):
        ok = g[g["status"] == "ok"]; e = ok["err_ms"].to_numpy(float); ef = ok["err_frames"].to_numpy(float)
        summ.append(dict(event=ev, n_reference=len(g), n_detected=len(ok), detection_rate=len(ok) / max(1, len(g)),
                         MAE_frames=float(np.mean(np.abs(ef))) if len(ok) else np.nan, MAE_ms=float(np.mean(np.abs(e))) if len(ok) else np.nan,
                         median_abs_ms=float(np.median(np.abs(e))) if len(ok) else np.nan, std_ms=float(np.std(e, ddof=1)) if len(ok) > 1 else np.nan,
                         bias_ms=float(np.mean(e)) if len(ok) else np.nan,
                         within_100ms=float(np.mean(np.abs(e) <= 100)) if len(ok) else np.nan,
                         note="n<5: indicative only" if len(ok) < 5 else ""))
    return per, pd.DataFrame(summ)
