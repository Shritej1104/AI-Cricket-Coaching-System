"""Quick Capture: turn a short browser webcam recording into a clip the existing pipeline can analyse.

This is RECORD-THEN-ANALYSE, not live coaching: nothing is detected while recording, and the whole clip is analysed afterwards
by the unchanged pipeline. The browser records WebM (VP8/VP9) with a variable frame rate and often without a reliable frame
count or fps in the header, so the clip is re-timed here from the per-frame timestamps:
  * frames are read with OpenCV (no ffmpeg needed) together with their timestamps (CAP_PROP_POS_MSEC);
  * the true frame rate is measured from the timestamps, not taken from the header;
  * only the last KEEP_S seconds are kept (the shot is played just before pressing stop);
  * frames are resampled to a constant frame rate (nearest frame in time), because the timing analysis assumes equal spacing;
  * written as Motion-JPEG AVI, which OpenCV writes and reads on Windows without extra codecs.
"""
from __future__ import annotations
from collections import deque
from pathlib import Path
import numpy as np

KEEP_S = 8.0          # the request: a 5-8 second clip
MIN_S = 2.0           # shorter than this cannot hold a full shot
MIN_FRAMES = 30       # the shot model needs 30-frame windows


class CaptureError(ValueError):
    pass


def prepare(src, out_dir, keep_s: float = KEEP_S, min_s: float = MIN_S):
    import cv2
    src = Path(src); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise CaptureError("the recording could not be opened")
    hdr_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    buf = deque(); n_read = 0; last_t = None; ts_ok = True
    while True:
        ok, fr = cap.read()
        if not ok: break
        t = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
        if last_t is not None and t <= last_t: ts_ok = False      # missing / non-increasing timestamps
        last_t = t; n_read += 1; buf.append((t, fr))
        while ts_ok and len(buf) > 2 and buf[-1][0] - buf[0][0] > keep_s + 0.5:   # keep a little more than needed, trimmed below
            buf.popleft()
    cap.release()
    if n_read == 0:
        raise CaptureError("no frames could be read from the recording")
    frames = [f for _, f in buf]
    if ts_ok and len(buf) > 1 and buf[-1][0] - buf[0][0] > 0.5:
        t = np.array([x for x, _ in buf]); span = t[-1] - t[0]
        meas_fps = (len(t) - 1) / span
        timing_source = "frame timestamps"
    else:      # fall back to the header frame rate (or 30) and keep only the last keep_s seconds of frames
        meas_fps = hdr_fps if 5 <= hdr_fps <= 120 else 30.0
        frames = frames[-int(round(keep_s * meas_fps)):]
        t = np.arange(len(frames)) / meas_fps; span = t[-1] - t[0] if len(t) > 1 else 0.0
        timing_source = "header frame rate (timestamps unavailable)"
    t = t - t[-1] + min(span, keep_s)                       # trim to the last keep_s seconds
    keep = t >= 0; t = t[keep]; frames = [f for f, k in zip(frames, keep) if k]
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    if dur < min_s or len(frames) < MIN_FRAMES:
        raise CaptureError(f"the recording is too short ({dur:.1f} s, {len(frames)} frames); record at least {min_s:.0f} s with the whole shot in view")
    fps = float(min(60, max(10, round(meas_fps))))
    grid = t[0] + np.arange(int(np.floor(dur * fps)) + 1) / fps
    idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    prev = np.clip(idx - 1, 0, len(t) - 1)
    idx = np.where(np.abs(t[prev] - grid) < np.abs(t[idx] - grid), prev, idx)
    H, W = frames[0].shape[:2]
    out = out_dir / f"quick_capture_{src.stem[:24]}.avi"
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    if not wr.isOpened():
        raise CaptureError("could not write the converted clip (MJPG AVI)")
    for i in idx:
        f = frames[int(i)]
        wr.write(f if f.shape[:2] == (H, W) else cv2.resize(f, (W, H)))
    wr.release()
    info = dict(source=src.name, frames_read=n_read, header_fps=round(hdr_fps, 2), measured_fps=round(float(meas_fps), 2),
                output_fps=fps, kept_seconds=round(dur, 2), output_frames=len(idx), size=[W, H], timing_source=timing_source,
                duplicated_or_dropped=int(len(idx) - len(np.unique(idx))), output=str(out))
    return out, info
