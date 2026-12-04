"""End-to-end v2 pipeline for one paired recording.

  python -m cricket_v2.run_coaching_system --cam1 <cam1.mp4> --cam2 <cam2.mp4> [--calibration cal.json]
         [--sync-offset-s 0.17] [--off-side-sign 1] [--out results/coaching/<clip>] [--skip-ball] [--manual-ball length,line]
  python -m cricket_v2.run_coaching_system --cam1 <cam1.mp4> --skip-ball          (one-camera batting analysis)

--cam2 is required unless --skip-ball is given. Without Camera 2 (or if its video cannot be opened) the ball stages are
skipped and recorded as skipped; the Camera 1 batting pipeline (pose, shot recognition, timing, coaching) is unchanged.

Each stage runs independently; a failed stage is recorded as such and its outputs are left empty - nothing is fabricated.
Run in the `cricket_inference` environment. Needs ROBOFLOW_API_KEY (or prompts) unless --skip-ball.
--sync-offset-s is the Camera 2 time minus Camera 1 time for THIS clip (see sync.py). If omitted, the bounce cannot be placed on
the Camera 1 clock and no timing relationship / bounce plausibility check is produced (no default offset is assumed).
"""
from __future__ import annotations
import argparse, traceback
from pathlib import Path
import numpy as np, pandas as pd
from .safe_io import V2_ROOT, safe_mkdir, safe_write_json, safe_to_csv, safe_write_text


def video_meta(path):
    import cv2
    c = cv2.VideoCapture(str(path)); m = dict(path=str(path), fps=float(c.get(cv2.CAP_PROP_FPS)), frames=int(c.get(cv2.CAP_PROP_FRAME_COUNT)),
                                              width=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))); c.release()
    if not (m["fps"] > 0): raise RuntimeError(f"invalid FPS read from {path}")
    return m


def run(cam1, cam2, out_dir, calibration=None, sync_offset_s=None, off_side_sign=1, skip_ball=False, manual_ball=None, timing_reference=None):
    from . import shot_inference as si, timing_events as te
    from .coaching_engine import generate_feedback
    out = safe_mkdir(out_dir); stem = Path(cam1).stem
    R = dict(clip=stem, stages={}, limitations=[]); stage = R["stages"]
    def guard(name, fn):
        try: r = fn(); stage[name] = "ok"; return r
        except Exception as e: stage[name] = f"FAILED: {type(e).__name__}: {e}"; R.setdefault("tracebacks", {})[name] = traceback.format_exc(); return None

    m1 = guard("meta_cam1", lambda: video_meta(cam1))
    if cam2 is None:
        m2 = None; stage["meta_cam2"] = "skipped: no Camera 2 video supplied"
    else:
        m2 = guard("meta_cam2", lambda: video_meta(cam2))
    R["cam1"], R["cam2"] = m1, m2
    # ---- Camera 1: pose, shot, timing ----
    pose = guard("pose_cam1", lambda: si.extract_pose(cam1))
    shot = None
    if pose is not None:
        def _shot(): return si.ShotRecognizer().predict_video(cam1, pose=pose)
        shot = guard("shot_recognition", _shot)
    events_s = events_ms = None; warnings = []
    if pose is not None:
        def _timing():
            nums, lms, total, fps, (W, H) = pose; full = si.pose_to_full(nums, lms, total)
            return te.compute_timing_events(full, W, H, fps), fps
        r = guard("timing_cam1", _timing)
        if r:
            ev, fps1 = r; R["timing_raw"] = {k: ev[k] for k in ("front_foot", "stride_init", "stride_complete", "downswing_onset", "peak_hand_speed", "notes")}
            events_s = {k: (ev[k] / fps1 if ev[k] is not None else None) for k in ("stride_init", "stride_complete", "downswing_onset", "peak_hand_speed")}
            events_ms = {k: (1000 * v if v is not None else None) for k, v in events_s.items()}; warnings += ev["notes"]
    # ---- Camera 2: ball ----
    ball = dict(length=None, line=None, bounce_frame=None, status="not_run"); bounce = None; track_df = None
    if not skip_ball and m2 is None:            # Camera 2 missing or unreadable: never call the detector / API-key prompt
        R["ball_skipped_reason"] = "Camera 2 video not supplied" if cam2 is None else "Camera 2 video could not be opened (see meta_cam2)"
        stage["ball_analysis"] = "skipped: " + R["ball_skipped_reason"]; R["limitations"].append("ball analysis skipped: " + R["ball_skipped_reason"])
    elif skip_ball:
        R["ball_skipped_reason"] = "--skip-ball"
    ball_mods = None
    if not skip_ball and m2 is not None:        # import ball modules only when they are used; a failure is recorded, not fatal
        try: ball_mods = _import_ball_modules()
        except Exception as e: stage["ball_modules"] = f"FAILED: {type(e).__name__}: {e}"; R.setdefault("tracebacks", {})["ball_modules"] = traceback.format_exc()
    if ball_mods is not None:
        rd, tk, bn = ball_mods
        client = guard("rfdetr_client", lambda: rd.make_client())
        if client is not None:
            det = guard("ball_detection", lambda: rd.detect_video(client, cam2, out / f"{stem}_cam2_detections.csv"))
            if det is not None:
                R["ball_detection_coverage"] = rd.coverage_summary(det, m2["frames"] if m2 else int(det["frame"].max() + 1))
                try: rd.contact_sheet(cam2, det, sorted(det[det.cand >= 0]["frame"].unique())[:: max(1, det[det.cand >= 0]["frame"].nunique() // 12)][:12], out / f"{stem}_cam2_detection_grid.png")
                except Exception as e: R["limitations"].append(f"detection grid failed: {e}")
                params = tk.TrackParams(max_speed_px=0.10 * float(np.hypot(m2["width"], m2["height"])) if m2 else 300.0)
                tr = guard("tracking", lambda: tk.track(det, params))
                if tr:
                    dec, track_df, summ = tr; tk.write_tracking_outputs(dec, track_df, summ, out, stem); R["tracking_summary"] = summ
                    bounce = guard("bounce", lambda: bn.estimate_bounce(track_df)); R["bounce_raw"] = bounce
                    guard("trajectory_plot", lambda: tk.plot_trajectory(track_df, out / f"{stem}_trajectory.png", bounce))
    elif skip_ball and manual_ball:             # unchanged rule: the manual fallback applies only with --skip-ball
        ball.update(length=manual_ball[0], line=manual_ball[1], source="manual", status="manual_fallback")
    # ---- calibration -> length/line ----
    if bounce and bounce.get("frame") is not None:
        from .calibration import Calibration; from .length_line import classify_bounce, LengthLineConfig
        cal = Calibration.load(calibration) if calibration else None
        if cal is None: R["limitations"].append("no calibration file: length/line not computed")
        ll = classify_bounce((bounce["x"], bounce["y"]), cal, LengthLineConfig(off_side_sign=off_side_sign))
        ball = dict(**ll, bounce_frame=bounce["frame"], bounce_status=bounce["status"])
        R["ball_length_line"] = ll
    # ---- sync + timing relationship ----
    relationship = {}; R["synchronisation"] = dict(offset_s=sync_offset_s, validated=False,
                                                    note="user-supplied/estimated per clip; NOT validated" if sync_offset_s is not None else "no offset supplied: bounce not placed on Camera 1 clock")
    if bounce and bounce.get("frame") is not None and sync_offset_s is not None and events_s and m2:
        from .sync import cam1_time_from_cam2_frame
        bt = cam1_time_from_cam2_frame(bounce["frame"], m2["fps"], sync_offset_s); R["bounce_time_cam1_s"] = bt
        pl = bn.check_plausibility(bt, events_s); R["bounce_plausibility"] = pl; warnings += pl["warnings"]
        if pl["ok"]:
            for k, nm in (("stride_init", "bounce_to_stride_init_ms"), ("stride_complete", "bounce_to_stride_complete_ms"), ("peak_hand_speed", "bounce_to_peak_hand_speed_ms")):
                if events_s.get(k) is not None: relationship[nm] = 1000 * (events_s[k] - bt)
        else:
            warnings += ["bounce rejected: " + r for r in pl["rejected_reasons"]]; ball.update(length=None, line=None, status="bounce_rejected")
    # ---- coaching ----
    inp = dict(shot=shot, ball=ball, timing=dict(events_ms=events_ms, relationship=relationship, warnings=warnings), mode="fallback" if ball.get("source") == "manual" else "live")
    C = generate_feedback(inp, timing_reference); R["coaching"] = C; R["coaching_input"] = inp
    safe_write_json(out / f"{stem}_result.json", R)
    if track_df is not None: safe_to_csv(track_df, out / f"{stem}_track_final.csv")
    safe_write_text(out / f"{stem}_summary.txt", summary_text(R)); print(summary_text(R)); return R


def _import_ball_modules():
    from . import rfdetr_detect as rd, tracking as tk, bounce as bn
    return rd, tk, bn


def summary_text(R):
    s = R.get("coaching_input", {}); shot = (s.get("shot") or {}).get("shot", "NOT AVAILABLE"); b = s.get("ball") or {}
    tr = R.get("timing_raw") or {}
    f = lambda k: ("Frame %s" % tr[k]) if tr.get(k) is not None else "not detected"
    lines = ["=" * 60, "AI CRICKET COACHING SYSTEM - v2", "=" * 60, f"SHOT: {shot}", "BALL:",
             f"  length: {b.get('length') or 'not available'}", f"  line:   {b.get('line') or 'not available'}",
             f"  bounce: {('frame %s (%s)' % (b.get('bounce_frame'), b.get('bounce_status'))) if b.get('bounce_frame') is not None else 'not determined'}",
             *(["CAMERA 2: not used - " + R["ball_skipped_reason"]] if R.get("ball_skipped_reason") else []),
             "TIMING (Camera 1 frames, estimates - not validated):", f"  stride initiation: {f('stride_init')}", f"  stride completion: {f('stride_complete')}",
             f"  downswing onset:   {f('downswing_onset')}", f"  peak hand speed:   {f('peak_hand_speed')}",
             "STAGES: " + "; ".join(f"{k}={v}" for k, v in R["stages"].items()), "COACHING:", R["coaching"]["feedback"],
             "NOTES: " + ("; ".join(R["coaching"]["notes"]) or "none"), "=" * 60]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cam1", required=True)
    ap.add_argument("--cam2", default=None, help="Camera 2 (ball) video; required unless --skip-ball")
    ap.add_argument("--out", default=None); ap.add_argument("--calibration"); ap.add_argument("--sync-offset-s", type=float)
    ap.add_argument("--off-side-sign", type=int, default=1, choices=[-1, 1]); ap.add_argument("--skip-ball", action="store_true")
    ap.add_argument("--manual-ball", help="FALLBACK/TEST ONLY: length,line e.g. good_length,off")
    a = ap.parse_args()
    if a.cam2 is None and not a.skip_ball:
        ap.error("--cam2 is required unless --skip-ball is given (one-camera batting analysis)")
    out = a.out or (V2_ROOT / "results" / "coaching" / Path(a.cam1).stem)
    run(a.cam1, a.cam2, out, a.calibration, a.sync_offset_s, a.off_side_sign, a.skip_ball, a.manual_ball.split(",") if a.manual_ball else None)


if __name__ == "__main__":
    main()
