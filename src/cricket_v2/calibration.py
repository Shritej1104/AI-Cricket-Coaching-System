"""Camera-specific pitch calibration (homography image px -> pitch plane in metres). No borrowed pixel coordinates.

Pitch-plane frame (metres): origin = middle-stump base at the BATTER's end; +y toward the bowler along the pitch
(bowler's stumps at y = 20.12); x across the pitch. Which sign of x is the OFF side depends on the batter in that clip,
so it is supplied separately (off_side_sign) when classifying.
Standard dimensions used (Laws of Cricket): pitch length 20.12 m (22 yd), stumps 0.2286 m wide, popping crease 1.22 m
in front of the stumps, return crease 1.32 m either side of the middle stump, pitch width 3.05 m.
You click >= 4 of these landmarks in one frame of THIS camera; the homography is fitted (DLT, least squares) and its
reprojection error is stored. If the error is large the output is labelled 'approximate'.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
import numpy as np

PITCH_LENGTH_M = 20.12
LANDMARKS = {   # name -> (x_m, y_m)
    "batter_stump_base": (0.0, 0.0),
    "batter_popping_crease_left": (-1.32, 1.22), "batter_popping_crease_right": (1.32, 1.22),
    "bowler_stump_base": (0.0, PITCH_LENGTH_M),
    "bowler_popping_crease_left": (-1.32, PITCH_LENGTH_M - 1.22), "bowler_popping_crease_right": (1.32, PITCH_LENGTH_M - 1.22),
    "batter_stump_off_edge": (0.1143, 0.0), "batter_stump_leg_edge": (-0.1143, 0.0),
}


def _norm(pts):
    c = pts.mean(axis=0); s = np.sqrt(2) / max(1e-12, np.mean(np.linalg.norm(pts - c, axis=1)))
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]]); return T, (np.c_[pts, np.ones(len(pts))] @ T.T)[:, :2]


def fit_homography(px_pts, world_pts) -> np.ndarray:
    px, wd = np.asarray(px_pts, float), np.asarray(world_pts, float)
    if len(px) < 4 or len(px) != len(wd): raise ValueError("need >= 4 matching points")
    Tp, p = _norm(px); Tw, w = _norm(wd); A = []
    for (x, y), (u, v) in zip(p, w):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u]); A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A)); Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tw) @ Hn @ Tp
    return H / H[2, 2]


def apply_h(H, pts):
    pts = np.atleast_2d(np.asarray(pts, float)); q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


@dataclass
class Calibration:
    H: list                 # 3x3, px -> metres
    landmarks: dict         # name -> {"px":[x,y], "world":[x,y]}
    rms_world_m: float
    rms_px: float
    camera: str = ""
    frame_size: tuple = (0, 0)
    quality: str = "unknown"

    def save(self, path):
        from .safe_io import safe_write_json
        safe_write_json(path, asdict(self))

    @staticmethod
    def load(path):
        d = json.load(open(path)); d["frame_size"] = tuple(d["frame_size"]); return Calibration(**d)

    def to_world(self, px_xy): return apply_h(np.asarray(self.H), px_xy)


def calibrate(clicked: dict, camera: str = "", frame_size=(0, 0), max_ok_rms_m: float = 0.25) -> Calibration:
    """clicked: {landmark_name: (px_x, px_y)} (names from LANDMARKS)."""
    names = [n for n in clicked if n in LANDMARKS]
    px = np.array([clicked[n] for n in names], float); wd = np.array([LANDMARKS[n] for n in names], float)
    H = fit_homography(px, wd); back = apply_h(H, px)
    rms_w = float(np.sqrt(np.mean(np.sum((back - wd) ** 2, axis=1))))
    Hi = np.linalg.inv(H); pback = apply_h(Hi, wd); rms_p = float(np.sqrt(np.mean(np.sum((pback - px) ** 2, axis=1))))
    q = "ok" if (len(names) >= 5 and rms_w <= max_ok_rms_m) else ("minimal_4pt_exact_fit_no_redundancy" if len(names) == 4 else "approximate")
    return Calibration(H=H.tolist(), landmarks={n: dict(px=list(map(float, clicked[n])), world=list(LANDMARKS[n])) for n in names},
                       rms_world_m=rms_w, rms_px=rms_p, camera=camera, frame_size=tuple(frame_size), quality=q)


def interactive_calibrate(video_path, frame_idx, landmark_names, out_json, camera=""):
    """Opens an OpenCV window; click each requested landmark in order (ESC to abort). Run locally, not headless."""
    import cv2
    cap = cv2.VideoCapture(str(video_path)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx)); ok, fr = cap.read(); cap.release()
    if not ok: raise RuntimeError("cannot read calibration frame")
    H0, W0 = fr.shape[:2]; scale = min(1.0, 1000 / max(H0, W0)); show = cv2.resize(fr, None, fx=scale, fy=scale)
    pts = {}; state = {"i": 0}
    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and state["i"] < len(landmark_names):
            pts[landmark_names[state["i"]]] = (x / scale, y / scale); cv2.circle(show, (x, y), 5, (0, 255, 0), -1); state["i"] += 1
    cv2.namedWindow("calibrate"); cv2.setMouseCallback("calibrate", cb)
    while state["i"] < len(landmark_names):
        t = show.copy(); cv2.putText(t, f"click: {landmark_names[state['i']]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("calibrate", t)
        if cv2.waitKey(30) == 27: cv2.destroyAllWindows(); raise KeyboardInterrupt("aborted")
    cv2.destroyAllWindows()
    cal = calibrate(pts, camera=camera, frame_size=(W0, H0)); cal.save(out_json); return cal
