"""Single-camera capture from the laptop camera (Camera 1 only; no second camera or extra hardware).

Flow: live preview with a framing check -> SPACE starts a 3-second countdown -> recording -> SPACE (or the time limit) stops
-> the clip is written with its MEASURED frame rate (webcams often deliver fewer frames than they report, and the timing
analysis converts frames to milliseconds, so the nominal rate must not be trusted) -> the normal analysis runs on the file.

Keys in the preview window: SPACE = start / stop, Q or ESC = quit without recording.
If OpenCV has no window support (headless build) the preview is skipped: a console countdown is shown and a fixed-length
clip (--seconds, default 6) is recorded. `source` may also be a video file (used by the tests and for dry runs).
"""
from __future__ import annotations
import datetime as dt, time
from pathlib import Path
import numpy as np

FULL_BODY = (0, 11, 12, 23, 24, 27, 28)        # nose, shoulders, hips, ankles must be visible for a usable batting clip
MAX_SECONDS = 15.0


def framing_check(rgb, pose_detector) -> tuple[bool, str]:
    """Is the whole body (head to ankles) inside the frame? Used only to guide the user before recording."""
    res = pose_detector.process(rgb)
    if not res.pose_landmarks:
        return False, "no person detected"
    L = res.pose_landmarks.landmark
    bad = [i for i in FULL_BODY if L[i].visibility < 0.5 or not (0.0 <= L[i].x <= 1.0 and 0.0 <= L[i].y <= 1.0)]
    if bad:
        return False, "step back: head-to-ankles must be in view"
    h = max(L[i].y for i in (27, 28)) - L[0].y
    if h < 0.35:
        return False, "move closer: body is small in the frame"
    return True, "framing OK"


def _open(source, width, height):
    import cv2, sys
    if isinstance(source, (str, Path)):
        cap = cv2.VideoCapture(str(source))
    else:
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(int(source))
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(source))
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"camera/video source {source!r} could not be opened (is another program using the camera?)")
    return cap


def measured_fps(timestamps) -> float:
    t = np.asarray(timestamps, float)
    if len(t) < 2 or t[-1] <= t[0]:
        raise ValueError("not enough frames to measure the frame rate")
    return float((len(t) - 1) / (t[-1] - t[0]))


def write_clip(frames, fps, path) -> Path:
    import cv2
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"could not create {path}")
    for f in frames: vw.write(f)
    vw.release()
    chk = cv2.VideoCapture(str(path)); n = int(chk.get(cv2.CAP_PROP_FRAME_COUNT)); chk.release()
    if n <= 0:
        raise RuntimeError(f"{path} was written but cannot be read back")
    return path


def record(out_dir, source=0, seconds=None, width=1280, height=720, preview=True, countdown=3, framing=True, clock=None):
    """Record one batting clip. Returns (path, info). `clock` lets tests supply timestamps for file sources."""
    import cv2
    clock = clock or time.perf_counter
    cap = _open(source, width, height); nominal = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    pose = None
    if framing and preview:
        try:
            import mediapipe as mp
            pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0, min_detection_confidence=0.5)
        except Exception:
            pose = None
    win = "AI Cricket Coach - Camera 1 (SPACE start/stop, Q quit)"
    if preview:
        try:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        except cv2.error:
            preview = False; print("NOTE: this OpenCV build has no window support - recording without preview.")
    if not preview and seconds is None:
        seconds = 6.0
    seconds = min(float(seconds), MAX_SECONDS) if seconds is not None else MAX_SECONDS
    frames, stamps = [], []; state = "preview" if preview else "countdown"; t_state = clock(); msg = ""; k = 0
    if not preview:
        print(f"Recording starts in {countdown} s and lasts {seconds:.0f} s - get into your stance.")
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                if state == "recording": break
                raise RuntimeError("the camera stopped delivering frames")
            now = clock(); k += 1
            if state == "countdown" and now - t_state >= countdown:
                state = "recording"; t_state = now; print("Recording...")
            if state == "recording":
                frames.append(fr); stamps.append(now)
                if now - t_state >= seconds: break
            if preview:
                show = cv2.flip(fr, 1)                                             # mirror view for the user only; the file is not mirrored
                if pose is not None and state == "preview" and k % 5 == 0:
                    ok_f, msg = framing_check(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), pose)
                col = (0, 160, 0) if msg == "framing OK" else (0, 0, 200)
                if state == "preview":
                    cv2.putText(show, "SPACE: record   Q: quit", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
                    if msg: cv2.putText(show, msg, (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
                elif state == "countdown":
                    cv2.putText(show, f"{countdown - (now - t_state):.0f}", (show.shape[1] // 2 - 40, show.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 200, 255), 8)
                else:
                    cv2.circle(show, (40, 40), 14, (0, 0, 255), -1)
                    cv2.putText(show, f"REC {now - t_state:4.1f}s  (SPACE to stop)", (65, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.imshow(win, show); key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return None, dict(status="cancelled")
                if key == 32:
                    if state == "preview": state = "countdown"; t_state = clock()
                    elif state == "recording": break
    finally:
        cap.release()
        if pose is not None: pose.close()
        if preview:
            try: cv2.destroyWindow(win)
            except Exception: pass
    if len(frames) < 15:
        raise RuntimeError(f"only {len(frames)} frames were recorded - too short for analysis")
    fps = measured_fps(stamps); gaps = np.diff(stamps); dropped = int(np.sum(gaps > 1.5 * np.median(gaps)))
    path = write_clip(frames, round(fps, 3), Path(out_dir) / f"capture_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
    info = dict(status="ok", path=str(path), frames=len(frames), seconds=round(stamps[-1] - stamps[0], 3), measured_fps=round(fps, 2),
                nominal_fps=round(nominal, 2), frame_size=list(frames[0].shape[1::-1]), long_gaps=dropped, source=str(source))
    return path, info
