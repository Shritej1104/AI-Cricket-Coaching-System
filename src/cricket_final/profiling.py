"""Stage-by-stage profiling of the analysis pipeline (measurement only; it changes no result).

Two kinds of measurement:
  * profile_analysis(): runs the REAL pipeline.analyse() with every stage function wrapped by a timer (wall-clock time and
    process CPU time). If wall time is much larger than CPU time, the process was waiting (disk, another program using the
    CPU, power saving) rather than computing.
  * profile_decode_pose(): the decode -> colour conversion -> (optional resize) -> MediaPipe -> camera-motion loop of
    video_analysis.analyse_camera1, re-implemented with a timer around each operation, so the cost of decoding, resizing
    and pose estimation can be separated. With max_side=None it does exactly what analyse_camera1 does.
"""
from __future__ import annotations
import time, os, platform, contextlib
from pathlib import Path
import numpy as np


class StageTimer:
    def __init__(self):
        self.rows = []          # (stage, wall_s, cpu_s, calls)
        self._acc = {}

    @contextlib.contextmanager
    def stage(self, name):
        w0, c0 = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            w, c = time.perf_counter() - w0, time.process_time() - c0
            a = self._acc.setdefault(name, [0.0, 0.0, 0]); a[0] += w; a[1] += c; a[2] += 1

    def wrap(self, name, fn):
        def inner(*a, **k):
            with self.stage(name):
                return fn(*a, **k)
        inner.__wrapped__ = fn
        return inner

    def table(self):
        return [dict(stage=k, wall_s=round(v[0], 3), cpu_s=round(v[1], 3), calls=v[2]) for k, v in self._acc.items()]


def system_info():
    info = dict(platform=platform.platform(), python=platform.python_version(), cpu_count=os.cpu_count(), processor=platform.processor())
    try:
        import cv2; info["opencv"] = cv2.__version__; info["opencv_threads"] = cv2.getNumThreads()
    except Exception as e:
        info["opencv"] = f"n/a {e}"
    try:
        import mediapipe as mp; info["mediapipe"] = mp.__version__
    except Exception:
        pass
    try:
        import tensorflow as tf; info["tensorflow"] = tf.__version__
    except Exception:
        pass
    if platform.system() == "Windows":         # CPU name, RAM, power source: helps explain slow runs (laptop on battery, etc.)
        import subprocess
        ps = ("$c=Get-CimInstance Win32_Processor | Select-Object -First 1; $m=Get-CimInstance Win32_ComputerSystem; "
              "$b=Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1; "
              "$p=(powercfg /getactivescheme) -join ' '; "
              "Write-Output ($c.Name + '|' + $c.NumberOfCores + '|' + $c.NumberOfLogicalProcessors + '|' + $c.MaxClockSpeed + '|' + "
              "[math]::Round($m.TotalPhysicalMemory/1GB,1) + '|' + $(if($b){$b.BatteryStatus}else{'none'}) + '|' + $p)")
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, text=True, timeout=60)
            parts = r.stdout.strip().split("|")
            if len(parts) >= 7:
                info.update(cpu_name=parts[0].strip(), cores=parts[1], logical=parts[2], max_mhz=parts[3], ram_gb=parts[4],
                            battery_status=parts[5] + " (1=on battery, 2=on AC power)", power_plan=parts[6].strip()[:120])
        except Exception as e:
            info["windows_info_error"] = str(e)
    return info


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    four = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    d = dict(file=Path(path).name, bytes=Path(path).stat().st_size, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
             height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), fps=float(cap.get(cv2.CAP_PROP_FPS) or 0),
             frames_header=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
             codec="".join(chr((four >> 8 * i) & 255) for i in range(4)).strip("\x00 "))
    cap.release(); return d


def profile_decode_pose(video, max_side=None, with_camera_motion=True, pose=True):
    """Timed copy of video_analysis.analyse_camera1's loop. max_side: if set, the frame is resized (INTER_AREA) so its longer
    side is at most max_side BEFORE MediaPipe; landmarks are normalised coordinates, so they stay comparable."""
    import cv2, mediapipe as mp
    T = StageTimer(); FLOW_WIDTH = 360
    with T.stage("open video"):
        cap = cv2.VideoCapture(str(video))
    det = None
    if pose:
        with T.stage("MediaPipe initialisation"):
            det = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                         enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    full = []; n = 0; prev_g = prev_box = None
    t_all = time.perf_counter()
    while True:
        with T.stage("decode frame (cap.read)"):
            ok, fr = cap.read()
        if not ok: break
        h, w = fr.shape[:2]
        if pose:
            img = fr
            if max_side and max(h, w) > max_side:
                with T.stage("resize before pose"):
                    s = max_side / max(h, w); img = cv2.resize(fr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            with T.stage("BGR->RGB conversion"):
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            with T.stage("MediaPipe pose (process)"):
                res = det.process(rgb)
            if res.pose_landmarks and len(res.pose_landmarks.landmark) == 33:
                full.append([[l.x, l.y, l.z] for l in res.pose_landmarks.landmark])
            else:
                full.append([[np.nan] * 3] * 33)
        if with_camera_motion:
            with T.stage("camera motion (resize + optical flow + RANSAC)"):
                s = FLOW_WIDTH / w
                g = cv2.cvtColor(cv2.resize(fr, (FLOW_WIDTH, int(round(h * s))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                if prev_g is not None:
                    pts = cv2.goodFeaturesToTrack(prev_g, maxCorners=400, qualityLevel=0.01, minDistance=6)
                    if pts is not None and len(pts) >= 12:
                        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, g, pts, None, winSize=(21, 21), maxLevel=3)
                        good = st.reshape(-1) == 1
                        if good.sum() >= 12:
                            cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                prev_g = g
        n += 1
    total = time.perf_counter() - t_all
    cap.release()
    if det is not None: det.close()
    return dict(frames=n, total_loop_s=round(total, 3), per_frame_ms=round(1000 * total / max(n, 1), 1), stages=T.table(),
                pose=np.asarray(full, np.float32) if pose else None, max_side=max_side)


def profile_analysis(video, recognizer, out_dir, footage_is_camera1=True, model_label="", fast=True, hw_accel=False):
    """Runs pipeline.analyse() unchanged, with a timer around each stage function. Returns (R, stage table, total seconds)."""
    from . import pipeline, coach, charts, video_pass
    from cricket_v2 import video_analysis as va, technique
    T = StageTimer()
    patches = [(va, "analyse_camera1", "1 decode + pose + camera motion (analyse_camera1)"),
               (video_pass, "analyse_video", "1 decode + pose + camera motion (single pass)"),
               (pipeline, "clean_pose", "2 stabilise + identity filter"),
               (pipeline, "compute_timing", "4 timing events"),
               (technique, "compute", "5 technique / balance"),
               (coach, "assess", "6 coach rules"),
               (pipeline, "overlay_frames", "7 key frames (draw; re-decodes only in the old path)"),
               (pipeline, "skeleton_gif", "8 skeleton GIF (draw + encode; re-decodes the video only in the old path)"),
               (charts, "timing_chart", "9 timing graph"),
               (charts, "balance_chart", "9 balance graph"),
               (pipeline, "render_report", "10 HTML report")]
    saved = []
    for mod, name, label in patches:
        orig = getattr(mod, name); saved.append((mod, name, orig)); setattr(mod, name, T.wrap(label, orig))
    pv = recognizer.predict_video; recognizer.predict_video = T.wrap("3 shot recognition (windows + 3 seeds)", pv)
    try:
        w0, c0 = time.perf_counter(), time.process_time()
        R, page, frames, gif = pipeline.analyse(video, recognizer, out_dir, model_label=model_label, footage_is_camera1=footage_is_camera1,
                                                fast=fast, hw_accel=hw_accel)
        total, cpu = time.perf_counter() - w0, time.process_time() - c0
    finally:
        for mod, name, orig in saved: setattr(mod, name, orig)
        recognizer.predict_video = pv
    rows = T.table(); known = sum(r["wall_s"] for r in rows)
    rows.append(dict(stage="other (statements, JSON, bookkeeping)", wall_s=round(total - known, 3), cpu_s=None, calls=1))
    return R, rows, round(total, 3), round(cpu, 3)


def landmark_difference(a, b):
    """Mean / 95th-percentile absolute difference of x,y between two (T,33,3) pose arrays (normalised units), on frames where
    both found a pose; also how many frames each found."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 3 or b.ndim != 3:
        return dict(frames_a=int(len(a)) if a.ndim == 3 else 0, frames_b=int(len(b)) if b.ndim == 3 else 0, both=0,
                    note="one of the runs returned no frames")
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    va_, vb = np.isfinite(a[:, 0, 0]), np.isfinite(b[:, 0, 0]); both = va_ & vb
    if not both.any(): return dict(frames_a=int(va_.sum()), frames_b=int(vb.sum()), both=0)
    d = np.abs(a[both, :, :2] - b[both, :, :2])
    return dict(frames_a=int(va_.sum()), frames_b=int(vb.sum()), both=int(both.sum()), mean_abs=float(np.nanmean(d)),
                p95_abs=float(np.nanpercentile(d, 95)), max_abs=float(np.nanmax(d)))


def decode_only(video, hw_accel=False, max_frames=None):
    """Decode every frame and nothing else (to separate decoder cost from everything else)."""
    from .video_pass import open_capture
    cap, kind = open_capture(video, hw_accel); n = 0; t0 = time.perf_counter(); c0 = time.process_time(); first = None
    while True:
        ok, fr = cap.read()
        if not ok or (max_frames and n >= max_frames): break
        if first is None: first = fr.copy()
        n += 1
    w, c = time.perf_counter() - t0, time.process_time() - c0; cap.release()
    return dict(decoder=kind, frames=n, wall_s=round(w, 3), cpu_s=round(c, 3), ms_per_frame=round(1000 * w / max(n, 1), 1)), first
