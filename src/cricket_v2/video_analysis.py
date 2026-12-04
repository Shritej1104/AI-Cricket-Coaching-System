"""One decoding pass over a Camera 1 video: MediaPipe pose with EXACTLY the production settings (same values as
shot_inference.extract_pose - verified identical on cover1, check C2 of diagnose_timing_events) plus the background
(camera) motion between consecutive frames.

Camera motion: Shi-Tomasi corners OUTSIDE the batter's expanded pose box, Lucas-Kanade optical flow, RANSAC similarity
transform (translation + rotation + scale) at 360 px width, scaled to full resolution. Validated in
results/diagnostics/timing_2026102*: on a synthetic clip with a known camera tilt the estimate was within 0.6 px of the truth.

Returned pose is in production format, so shot recognition and timing use the same landmarks:
  pose_tuple = (frame_numbers, landmarks (N, 99), total_frames, fps, (W, H))    <- identical to shot_inference.extract_pose
"""
from __future__ import annotations
import numpy as np

FLOW_WIDTH = 360


def analyse_camera1(video_path, with_camera_motion: bool = True) -> dict:
    import cv2, mediapipe as mp
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                 enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    nums, lms, full, vis, cam, inl = [], [], [], [], [], []
    prev_g = prev_box = None; total = 0; dec_wh = None
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]; dec_wh = (w, h)
            res = det.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks and len(res.pose_landmarks.landmark) == 33:
                L = res.pose_landmarks.landmark
                v = []
                for lm in L: v.extend([lm.x, lm.y, lm.z])
                nums.append(total); lms.append(v)
                full.append([[l.x, l.y, l.z] for l in L]); vis.append([l.visibility for l in L])
            else:
                full.append([[np.nan] * 3] * 33); vis.append([np.nan] * 33)
            if with_camera_motion:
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
            total += 1
    finally:
        cap.release(); det.close()
    pose_tuple = (np.asarray(nums, np.int32), np.asarray(lms, np.float32), total, fps, (W, H))
    return dict(pose_tuple=pose_tuple, pose_full=np.asarray(full, np.float32), vis=np.asarray(vis, np.float32),
                cam=cam if with_camera_motion else None, inliers=np.asarray(inl, float), fps=fps, W=W, H=H, decoded_wh=dec_wh)


def stabilise(pose_full, cam, W, H):
    """Map every frame's landmarks into frame-0 image coordinates with the accumulated background transform."""
    T = len(pose_full); acc = np.eye(3); out = pose_full.copy()
    for t in range(T):
        if t > 0 and cam[t] is not None:
            acc = acc @ np.linalg.inv(cam[t])
        xy = np.stack([pose_full[t, :, 0] * W, pose_full[t, :, 1] * H, np.ones(33)])
        m = acc @ xy; out[t, :, 0], out[t, :, 1] = m[0] / W, m[1] / H
    return out


def camera_speed_torso_s(cam, W, H, fps, torso_px):
    c = np.array([W / 2, H / 2, 1.0]); v = np.full(len(cam), np.nan)
    for t, A in enumerate(cam):
        if t > 0 and A is not None:
            v[t] = float(np.linalg.norm((A @ c)[:2] - c[:2])) * fps / torso_px
    return v
