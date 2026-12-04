"""RF-DETR cricket-ball detection through the existing Roboflow model (cricket-ball-detection-6hfsq/3).

INPUT FORMAT: raw bytes (cv2.imencode(...).tobytes()) is NOT used - the earlier notebook cell that did this failed on
every Camera 2 frame ("Unknown type of input (bytes)"). The notebook cells that worked passed a numpy frame or a JPEG
file path. probe_input_formats() re-tests those on one real frame and records which are accepted; do not assume.

API key: read from ROBOFLOW_API_KEY or prompted with getpass. It is never written to disk.
Coverage != correctness: this module writes EVERY candidate (several per frame) with status flags; nothing is deleted.
"""
from __future__ import annotations
import os, getpass, time, tempfile
from pathlib import Path
import numpy as np, pandas as pd

MODEL_ID = "cricket-ball-detection-6hfsq/3"
API_URL = "https://detect.roboflow.com"
CSV_COLUMNS = ["video", "frame", "cand", "x", "y", "confidence", "x1", "y1", "x2", "y2", "w", "h", "source", "status"]

# candidate-flag constants (from the timing notebook configuration)
MIN_CONF = 0.30
MAX_BOX_FRAC = 0.10
MAX_ASPECT = 4.0
STATIC_RADIUS_PX = 4.0
STATIC_FRAC = 0.25
STATIC_MIN_FRAMES = 5


def make_client(api_key: str | None = None):
    from inference_sdk import InferenceHTTPClient
    key = api_key or os.environ.get("ROBOFLOW_API_KEY") or getpass.getpass("Roboflow API key (hidden, not stored): ")
    if not key: raise RuntimeError("no Roboflow API key supplied")
    return InferenceHTTPClient(api_url=API_URL, api_key=key)


def _predictions(result) -> list[dict]:
    if isinstance(result, list): result = result[0] if result else {}
    return list(result.get("predictions", []) or [])


def infer_numpy(client, frame_bgr: np.ndarray, model_id: str = MODEL_ID):
    """frame_bgr: HxWx3 uint8 in OpenCV (BGR) order. Never bytes."""
    return _predictions(client.infer(np.ascontiguousarray(frame_bgr), model_id=model_id))


def infer_path(client, image_path, model_id: str = MODEL_ID):
    return _predictions(client.infer(str(image_path), model_id=model_id))


def probe_input_formats(client, video_path, frame_idx: int, work_dir) -> pd.DataFrame:
    """Try numpy-BGR, numpy-RGB, JPEG path, PNG path on ONE real frame. Records accepted / n_predictions / error.
    work_dir must be inside the v2 folder (temporary images are written there)."""
    import cv2
    from .safe_io import safe_mkdir
    work = safe_mkdir(work_dir)
    cap = cv2.VideoCapture(str(video_path)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx)); ok, bgr = cap.read(); cap.release()
    if not ok: raise RuntimeError(f"cannot read frame {frame_idx} of {video_path}")
    jpg, png = work / f"probe_{frame_idx}.jpg", work / f"probe_{frame_idx}.png"
    cv2.imwrite(str(jpg), bgr); cv2.imwrite(str(png), bgr)
    trials = {"numpy_bgr": lambda: infer_numpy(client, bgr),
              "numpy_rgb": lambda: infer_numpy(client, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
              "jpeg_path": lambda: infer_path(client, jpg),
              "png_path": lambda: infer_path(client, png)}
    rows = []
    for name, fn in trials.items():
        t0 = time.time()
        try:
            preds = fn(); rows.append(dict(format=name, accepted=True, n_predictions=len(preds),
                                           best_conf=max([p.get("confidence", 0) for p in preds], default=None), seconds=round(time.time() - t0, 2), error=""))
        except Exception as e:                      # one attempt per format - no brute-force retries
            rows.append(dict(format=name, accepted=False, n_predictions=0, best_conf=None, seconds=round(time.time() - t0, 2), error=str(e)[:200]))
    return pd.DataFrame(rows)


def detect_video(client, video_path, out_csv, frame_step: int = 1, input_format: str = "numpy_bgr",
                 start: int = 0, end: int | None = None, max_errors: int = 10) -> pd.DataFrame:
    """Run the detector on frames of a video; write ALL candidates to CSV (video, frame, cand, x, y, confidence, bbox...)."""
    import cv2
    from .safe_io import safe_to_csv
    cap = cv2.VideoCapture(str(video_path)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows, errors = [], 0
    end = n if end is None else min(end, n)
    tmp = Path(tempfile.gettempdir()) / "cricket_v2_frames"; tmp.mkdir(exist_ok=True)   # temp only for path input
    for f in range(start, end, frame_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = cap.read()
        if not ok: continue
        try:
            if input_format == "numpy_bgr": preds = infer_numpy(client, fr)
            elif input_format == "numpy_rgb": preds = infer_numpy(client, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            elif input_format == "jpeg_path":
                p = tmp / f"{Path(video_path).stem}_{f:05d}.jpg"; cv2.imwrite(str(p), fr); preds = infer_path(client, p)
            else: raise ValueError(f"unknown input_format {input_format}")
        except Exception as e:
            errors += 1; rows.append(dict(video=Path(video_path).name, frame=f, cand=-1, source="rfdetr", status=f"error:{str(e)[:80]}"))
            if errors >= max_errors: break
            continue
        for k, p in enumerate(preds):
            x, y, w, h = float(p["x"]), float(p["y"]), float(p["width"]), float(p["height"])
            rows.append(dict(video=Path(video_path).name, frame=f, cand=k, x=x, y=y, confidence=float(p.get("confidence", np.nan)),
                             x1=x - w / 2, y1=y - h / 2, x2=x + w / 2, y2=y + h / 2, w=w, h=h, source="rfdetr", status="raw"))
    cap.release()
    df = pd.DataFrame(rows).reindex(columns=CSV_COLUMNS)
    df = flag_candidates(df, W, H)
    safe_to_csv(df, out_csv)
    return df


def flag_candidates(df: pd.DataFrame, W: int, H: int) -> pd.DataFrame:
    """Add reject flags to status (rows are KEPT). 'raw' stays raw only if no flag applies.
    Flags: low_conf, box_too_large, bad_aspect, static_artifact. These are plausibility checks, not proof of correctness."""
    df = df.copy()
    if df.empty: return df
    ok = df["cand"] >= 0
    flags = {i: [] for i in df.index}
    maxbox = MAX_BOX_FRAC * min(W, H)
    for i, r in df[ok].iterrows():
        if r["confidence"] < MIN_CONF: flags[i].append("low_conf")
        if max(r["w"], r["h"]) > maxbox: flags[i].append("box_too_large")
        if max(r["w"], r["h"]) / max(1e-6, min(r["w"], r["h"])) > MAX_ASPECT: flags[i].append("bad_aspect")
    # static artefacts: same pixel repeating in many distinct frames
    good = df[ok]
    nframes = max(1, good["frame"].nunique())
    pts = good[["x", "y"]].to_numpy()
    for i, (idx, r) in enumerate(good.iterrows()):
        near = np.hypot(pts[:, 0] - r["x"], pts[:, 1] - r["y"]) <= STATIC_RADIUS_PX
        nf = good["frame"].to_numpy()[near]
        if len(np.unique(nf)) >= max(STATIC_MIN_FRAMES, STATIC_FRAC * nframes): flags[idx].append("static_artifact")
    df.loc[ok, "status"] = [("rejected:" + "+".join(flags[i])) if flags[i] else "raw" for i in df[ok].index]
    return df


def coverage_summary(df: pd.DataFrame, n_frames_run: int) -> dict:
    """Detection COVERAGE only. Not accuracy: correctness needs the manual labels (ball_validation below)."""
    good = df[(df["cand"] >= 0)]
    plaus = good[good["status"] == "raw"]
    return dict(frames_run=n_frames_run, frames_with_any_candidate=int(good["frame"].nunique()),
                frames_with_plausible_candidate=int(plaus["frame"].nunique()),
                coverage_any_pct=100 * good["frame"].nunique() / max(1, n_frames_run),
                coverage_plausible_pct=100 * plaus["frame"].nunique() / max(1, n_frames_run),
                mean_conf_plausible=float(plaus["confidence"].mean()) if len(plaus) else None,
                note="coverage is NOT accuracy - validate visually / with labels")


def contact_sheet(video_path, df: pd.DataFrame, frames: list[int], out_png, cols: int = 4, crop_pad: int | None = None):
    """Grid of frames with bbox, centre, confidence and frame number drawn (visual validation). Rejected candidates are drawn red."""
    import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from .safe_io import safe_savefig
    cap = cv2.VideoCapture(str(video_path)); rows = int(np.ceil(len(frames) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows)); axs = np.atleast_1d(axs).ravel()
    for ax, f in zip(axs, frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, fr = cap.read()
        ax.axis("off")
        if not ok: continue
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB); ax.imshow(fr); ax.set_title(f"frame {f}", fontsize=8)
        sub = df[(df["frame"] == f) & (df["cand"] >= 0)]
        for _, r in sub.iterrows():
            col = "lime" if r["status"] == "raw" else "red"
            ax.add_patch(plt.Rectangle((r["x1"], r["y1"]), r["w"], r["h"], fill=False, ec=col, lw=1.5))
            ax.plot(r["x"], r["y"], "+", color=col, ms=8); ax.text(r["x"], r["y1"] - 5, f"{r['confidence']:.2f}", color=col, fontsize=7)
        if crop_pad and len(sub):
            r = sub.iloc[0]; ax.set_xlim(r["x"] - crop_pad, r["x"] + crop_pad); ax.set_ylim(r["y"] + crop_pad, r["y"] - crop_pad)
    cap.release(); fig.tight_layout(); safe_savefig(fig, out_png, dpi=110); plt.close(fig)


def ball_validation(df: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """labels: manual CSV (video, frame, correct) with correct in {1,0} for the TOP candidate of that frame, or
    (video, frame, ball_x, ball_y) with the true centre. Reports precision on LABELLED frames only."""
    if "correct" in labels.columns:
        m = labels.dropna(subset=["correct"]); return dict(n_labelled=len(m), precision=float(m["correct"].astype(int).mean()) if len(m) else None)
    raise NotImplementedError("provide a 'correct' column (1/0) for the highest-confidence plausible candidate per labelled frame")
