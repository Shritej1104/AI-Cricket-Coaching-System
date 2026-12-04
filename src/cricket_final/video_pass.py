"""One decoding pass for the whole analysis (speed fix, 16 Nov 2026).

Why: profiling showed that decoding a 4K HEVC phone clip is the most expensive operation (about 57 % of the pose stage),
and the old pipeline decoded every clip THREE times: once for pose (cricket_v2.video_analysis.analyse_camera1), again for
the key frames (with seeking) and again for the skeleton GIF.

What this module does:
  * the pose / camera-motion loop is the SAME code as cricket_v2.video_analysis.analyse_camera1 (same MediaPipe settings,
    the full-resolution frame goes to MediaPipe, same optical-flow settings), so landmarks and camera motion are identical
    (checked by tests: max difference 0);
  * while each frame is decoded anyway, a display copy (longer side DISPLAY_LONG_SIDE px, JPEG in memory) is kept for the
    key frames and the GIF, so the video is never decoded again;
  * the decoder's timestamp of every frame (CAP_PROP_POS_MSEC) is recorded, so event times can use real frame timing.
Resolution was NOT reduced for pose estimation: measured gain was small (MediaPipe resizes internally) and it would change
the landmarks the models were validated on.
"""
from __future__ import annotations
import time
import numpy as np

FLOW_WIDTH = 360
DISPLAY_LONG_SIDE = 1280        # enough for the 380-px batter crop of the GIF and the 360-px key frames
JPEG_QUALITY = 90


class FrameStore:
    """Display copies of the decoded frames (JPEG bytes). get(i) returns a BGR image of size (h, w) = display size."""

    def __init__(self, scale, w, h):
        self.scale, self.w, self.h, self._buf = scale, w, h, []

    def add(self, jpg):
        self._buf.append(jpg)

    def __len__(self):
        return len(self._buf)

    def get(self, i):
        import cv2
        if not (0 <= i < len(self._buf)): return None
        return cv2.imdecode(self._buf[i], cv2.IMREAD_COLOR)

    def nbytes(self):
        return int(sum(b.nbytes for b in self._buf))


def open_capture(path, hw_accel=False):
    import cv2
    if hw_accel and hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
        if cap.isOpened():
            return cap, "hardware (if available)"
    return cv2.VideoCapture(str(path)), "software"


def analyse_video(video_path, with_camera_motion: bool = True, keep_display: bool = True, hw_accel: bool = False,
                  progress=None) -> dict:
    """Same outputs as cricket_v2.video_analysis.analyse_camera1, plus: frame_ms (decoder timestamps), display (FrameStore),
    decode_info, stage_seconds. progress: optional callback(fraction 0..1)."""
    import cv2, mediapipe as mp
    cap, decoder = open_capture(video_path, hw_accel)
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_hdr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    det = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                 enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    nums, lms, full, vis, cam, inl, ts = [], [], [], [], [], [], []
    prev_g = prev_box = None; total = 0; dec_wh = None; store = None
    sec = dict(decode=0.0, pose=0.0, camera_motion=0.0, display_copy=0.0)
    try:
        while True:
            t0 = time.perf_counter(); ok, fr = cap.read(); sec["decode"] += time.perf_counter() - t0
            if not ok:
                break
            ts.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
            h, w = fr.shape[:2]; dec_wh = (w, h)
            t0 = time.perf_counter()
            res = det.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks and len(res.pose_landmarks.landmark) == 33:
                L = res.pose_landmarks.landmark
                v = []
                for lm in L: v.extend([lm.x, lm.y, lm.z])
                nums.append(total); lms.append(v)
                full.append([[l.x, l.y, l.z] for l in L]); vis.append([l.visibility for l in L])
            else:
                full.append([[np.nan] * 3] * 33); vis.append([np.nan] * 33)
            sec["pose"] += time.perf_counter() - t0
            if with_camera_motion:
                t0 = time.perf_counter()
                s = FLOW_WIDTH / w
                g = cv2.cvtColor(cv2.resize(fr, (FLOW_WIDTH, int(round(h * s))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                p = np.asarray(full[-1], float); box = None
                if np.isfinite(p[:, 0]).any():
                    x0, x1 = np.nanmin(p[:, 0]) * w, np.nanmax(p[:, 0]) * w; y0, y1 = np.nanmin(p[:, 1]) * h, np.nanmax(p[:, 1]) * h
                    bw, bh = x1 - x0, y1 - y0; box = (x0 - 0.8 * bw, y0 - 0.3 * bh, x1 + 0.8 * bw, y1 + 0.2 * bh)
                if prev_g is None:
                    cam.append(np.eye(3)); inl.append(np.nan)
                else:
                    mask = np.full(prev_g.shape, 255, np.uint8); b = prev_box or box
                    if b is not None:
                        bx0, by0, bx1, by1 = [int(round(t * s)) for t in b]
                        mask[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)] = 0
                    pts = cv2.goodFeaturesToTrack(prev_g, maxCorners=400, qualityLevel=0.01, minDistance=6, mask=mask)
                    M, n_in = None, 0
                    if pts is not None and len(pts) >= 12:
                        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, g, pts, None, winSize=(21, 21), maxLevel=3)
                        good = st.reshape(-1) == 1
                        if good.sum() >= 12:
                            M, ii = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                            n_in = int(ii.sum()) if ii is not None else 0
                    if M is None or n_in < 10:
                        cam.append(None); inl.append(n_in)
                    else:
                        A = np.eye(3); A[:2] = M; S = np.diag([1 / s, 1 / s, 1.0]); cam.append(S @ A @ np.linalg.inv(S)); inl.append(n_in)
                prev_g, prev_box = g, box
                sec["camera_motion"] += time.perf_counter() - t0
            if keep_display:
                t0 = time.perf_counter()
                if store is None:
                    sc = min(1.0, DISPLAY_LONG_SIDE / max(h, w)); store = FrameStore(sc, int(round(w * sc)), int(round(h * sc)))
                small = fr if store.scale >= 1.0 else cv2.resize(fr, (store.w, store.h), interpolation=cv2.INTER_AREA)
                store.add(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1])
                sec["display_copy"] += time.perf_counter() - t0
            total += 1
            if progress and n_hdr > 0 and total % 10 == 0:
                progress(min(1.0, total / n_hdr))
    finally:
        cap.release(); det.close()
    pose_tuple = (np.asarray(nums, np.int32), np.asarray(lms, np.float32), total, fps, (W, H))
    frame_ms = np.asarray(ts, float)
    return dict(pose_tuple=pose_tuple, pose_full=np.asarray(full, np.float32), vis=np.asarray(vis, np.float32),
                cam=cam if with_camera_motion else None, inliers=np.asarray(inl, float), fps=fps, W=W, H=H, decoded_wh=dec_wh,
                frame_ms=frame_ms, display=store, decode_info=dict(decoder=decoder, frames=total, header_frames=n_hdr),
                stage_seconds={k: round(v, 3) for k, v in sec.items()})


def frame_times_ms(frame_ms, fps, n):
    """Per-frame times in ms from the start of the clip. Uses the decoder timestamps when they are complete and strictly
    increasing; otherwise index / fps. Returns (times, source)."""
    t = np.asarray(frame_ms if frame_ms is not None else [], float)
    if len(t) == n and n > 1 and np.all(np.isfinite(t)) and np.all(np.diff(t) > 0):
        return t - t[0], "decoder timestamps"
    return np.arange(n) * 1000.0 / max(fps, 1e-6), "frame index / fps (timestamps unavailable)"
