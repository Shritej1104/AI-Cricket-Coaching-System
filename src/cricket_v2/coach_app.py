"""AI Cricket Coaching System v2.2 - application entry point (one clip or a whole folder) with an HTML report.

  run_demo.bat --cam1 C:\\...\\rec\\camera1\\cover1.mp4                       one-camera batting analysis
  run_demo.bat --cam1 ...\\camera1\\cover1.mp4 --cam2 ...\\camera2\\cover1.mp4    + ball (needs ROBOFLOW_API_KEY)
  run_demo.bat --batch <folder of Camera 1 clips>          every clip in a folder + index.html
  run_demo.bat --record --shot-model experimental --compare    record from the LAPTOP CAMERA, then analyse (single camera)
  run_demo.bat --cam1 ...\\cover1.mp4 --shot-model experimental --compare   EXPERIMENTAL own_domain_v2 + production side by side
Options: --calibration cal.json  --sync-offset-s S  --off-side-sign 1|-1  --annotations annotations\\timing_annotations.csv
         --out <folder>  (default results\\app\\<timestamp>)

What it reuses unchanged: shot_inference.ShotRecognizer (production CNN + LSTM, 0.5/0.5 probability fusion), the production
timing detector (called by timing_v2 on cleaned input), rfdetr_detect / tracking / bounce / calibration / length_line / sync,
coaching_engine rules. What is new: one decoding pass with camera-motion estimation (video_analysis), camera-robust timing
input (timing_v2), evidence-based reliability statements, the HTML report and batch mode. run_coaching_system.py is untouched.
"""
from __future__ import annotations
import argparse, datetime as dt, json, traceback
from pathlib import Path
import numpy as np
from .safe_io import V2_ROOT, safe_mkdir, safe_write_json, safe_write_text, safe_to_csv
from .shot_candidate import own_training_clips

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv")
EVIDENCE = V2_ROOT / "models" / "evaluation" / "shot_reliability.json"
REFERENCE_DIR = V2_ROOT / "models" / "evaluation"
REFERENCE_PROFILES = {"phone": REFERENCE_DIR / "technique_reference_phone.json", "laptop": REFERENCE_DIR / "technique_reference_laptop.json"}
STRIDE_PLAUSIBLE_MS = (150, 1200)  # plausibility window for a front-foot stride; outside it the detected events are not reported as a stride
SHOT_RELIABLE_MIN_BAL_ACC = 0.60     # below this (measured on labelled clips of the same camera setup) shot-specific advice is withheld


def label_from_name(stem):
    s = stem.lower()
    return "square_cut" if s.startswith(("squarecut", "square")) else "pull" if s.startswith("pull") else "cover" if s.startswith("cover") else None


def shot_reliability(candidate=None):
    """Evidence about the shot model on this camera setup (written by the evaluation, never guessed)."""
    try:
        if candidate is not None:
            meta = candidate.meta; ev = dict(meta["evaluation"]["fused"]); ev["summary"] = meta["evaluation"].get("summary", "")
            ba = ev.get("balanced_accuracy"); ok = ba is not None and ba >= SHOT_RELIABLE_MIN_BAL_ACC
            ens = len(getattr(candidate, "members", [])) > 1
            return dict(ok=ok, css="warn", evidence=ev, model=meta["name"],
                        text=(f"EXPERIMENTAL candidate '{meta['name']}' (not deployed{', average of %d seed models' % len(candidate.members) if ens else ''}). "
                              f"Leave-one-clip-out on {ev.get('n')} labelled phone clips: balanced accuracy {ba:.2f} (chance = 0.33). "
                              f"All clips are one batter and one session, and no laptop-webcam footage was tested, so accuracy "
                              f"for other batters, cameras or days is unknown. {ev['summary']}"))
        ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    except Exception:
        return dict(ok=False, css="warn", text="No evaluation of the shot model on this camera setup was found, so its accuracy here is unknown.")
    ba = ev.get("balanced_accuracy"); n = ev.get("n")
    ok = ba is not None and ba >= SHOT_RELIABLE_MIN_BAL_ACC
    txt = (f"Measured on {n} labelled clips from this camera setup: balanced accuracy {ba:.2f} "
           f"(chance = 0.33). {ev.get('summary', '')}")
    return dict(ok=ok, css="ok" if ok else "bad", text=txt, evidence=ev)


def ball_stage(cam2, m2, out, stem, calibration, off_side_sign, sync_offset_s, events_s, R, guard):
    """Camera 2 ball analysis - the same calls and rules as run_coaching_system.run()."""
    ball = dict(status="not run", length=None, line=None, bounce_frame=None)
    if cam2 is None:
        ball["reason"] = "no Camera 2 video supplied"; return ball, {}, None
    if m2 is None:
        ball["reason"] = "Camera 2 video could not be opened"; return ball, {}, None
    from . import rfdetr_detect as rd, tracking as tk, bounce as bn
    client = guard("rfdetr_client", lambda: rd.make_client())
    if client is None:
        ball["reason"] = "Roboflow client unavailable (API key?)"; return ball, {}, None
    det = guard("ball_detection", lambda: rd.detect_video(client, cam2, out / f"{stem}_cam2_detections.csv"))
    if det is None:
        ball["reason"] = "ball detection failed"; return ball, {}, None
    R["ball_detection_coverage"] = rd.coverage_summary(det, m2["frames"])
    params = tk.TrackParams(max_speed_px=0.10 * float(np.hypot(m2["width"], m2["height"])))
    tr = guard("tracking", lambda: tk.track(det, params)); img = None
    if not tr:
        ball["reason"] = "tracking failed"; return ball, {}, None
    dec, track_df, summ = tr; tk.write_tracking_outputs(dec, track_df, summ, out, stem); R["tracking_summary"] = summ
    bounce = guard("bounce", lambda: bn.estimate_bounce(track_df)) or {}
    R["bounce_raw"] = bounce
    png = out / f"{stem}_trajectory.png"
    if guard("trajectory_plot", lambda: tk.plot_trajectory(track_df, png, bounce)) is not None or png.exists():
        img = png
    ball.update(status=f"track {summ.get('status')}, {summ.get('n_points')} points", reason=bounce.get("reason", ""))
    rel = {}
    if bounce.get("frame") is not None:
        from .calibration import Calibration; from .length_line import classify_bounce, LengthLineConfig
        cal = Calibration.load(calibration) if calibration else None
        if cal is None:
            R["limitations"].append("no pitch calibration supplied: length/line not computed (physical position unknown)")
        ll = classify_bounce((bounce["x"], bounce["y"]), cal, LengthLineConfig(off_side_sign=off_side_sign))
        ball.update(**ll, bounce_frame=bounce["frame"], bounce_status=bounce.get("status"))
        if sync_offset_s is not None and events_s:
            from .sync import cam1_time_from_cam2_frame
            bt = cam1_time_from_cam2_frame(bounce["frame"], m2["fps"], sync_offset_s); pl = bn.check_plausibility(bt, events_s)
            R["bounce_plausibility"] = pl
            if pl["ok"]:
                for k, nm in (("stride_init", "bounce_to_stride_init_ms"), ("stride_complete", "bounce_to_stride_complete_ms"), ("peak_hand_speed", "bounce_to_peak_hand_speed_ms")):
                    if events_s.get(k) is not None: rel[nm] = 1000 * (events_s[k] - bt)
            else:
                ball.update(length=None, line=None, status="bounce rejected by plausibility check")
        else:
            R["limitations"].append("no per-clip camera offset supplied: the bounce cannot be related to the batting timing")
    return ball, rel, img


def shot_comparison(exp, prod, prod_rel):
    """Side-by-side record of the experimental and the deployed model on the same clip (no winner is declared per clip)."""
    def brief(s):
        if not s: return None
        return dict(shot=s["shot"], score=round(float(max(s["probabilities"])), 3), probabilities=[round(float(x), 3) for x in s["probabilities"]],
                    uncertain=s.get("uncertain"), members=s.get("member_predictions"))
    e, p = brief(exp), brief(prod)
    return dict(experimental=e, production=p, agree=(None if not (e and p) else e["shot"] == p["shot"]),
                production_reliability=prod_rel.get("text", ""))


def technique_paragraphs(tech, shot, camera_view="front_on"):
    """Technique feedback: only values compared with YOUR OWN clips of the same shot from the same camera position; a coaching
    convention is added only where one exists and is labelled as such."""
    if not tech or not tech.get("values"):
        return []
    from .technique import HEURISTICS
    comp = (tech.get("comparison") or {}); cm = comp.get("metrics", {}); out = []
    flagged = [(k, cm[k]) for k in cm if cm[k]["status"] in ("above_your_range", "below_your_range")]
    if comp.get("n_reference_clips", 0) == 0:
        out.append("Technique measurements are shown in the report, but there are no reference clips of yours from this camera position yet, "
                   "so they are not compared or judged.")
    elif not flagged and any(c["status"] == "context_only" for c in cm.values()):
        out.append(f"Technique: compared with your {comp['n_reference_clips']} reference clip(s) of this shot for context only - at least "
                   f"5 are needed before a difference is reported, so no technique judgement is made.")
    elif not flagged:
        out.append(f"Technique: all comparable measurements are within the range of your {comp['n_reference_clips']} reference clip(s) "
                   f"({comp.get('shot_source')}).")
    for k, c in flagged:
        m = tech["values"][k]; word = "higher" if c["status"] == "above_your_range" else "lower"
        out.append(f"{m['label']}: {m['value']:.2f} {m['unit']}, {word} than in all {c['n']} of your reference clips "
                   f"({c['ref_min']:.2f} to {c['ref_max']:.2f}). [measured, compared with your own clips]")
    hv = tech["values"].get("head_vs_front_foot")
    if (hv and camera_view == "side_on" and shot and shot.get("shot") == "cover" and not shot.get("uncertain")
            and cm.get("head_vs_front_foot", {}).get("status") != "unstable"):
        if hv["value"] < -(hv.get("sensitivity") or 0):
            out.append(f"Your head was {abs(hv['value']):.2f} torso lengths behind your front foot at the hand-speed peak. "
                       + HEURISTICS["head_over_front_foot"] + " [coaching convention]")
    return out


def coaching(R, rel_shot, ball, relationship):
    """Coaching text built only from measured values; shot-specific advice only when the shot model is reliable here."""
    from .coaching_engine import generate_feedback, SHOT_LABEL
    paras = []; shot = R.get("shot"); tim = R.get("timing") or {}
    if shot and rel_shot["ok"] and shot.get("uncertain"):
        nm = SHOT_LABEL.get(shot["shot"], shot["shot"])
        paras.append(f"The shot model's best guess is '{nm}' (score {max(shot['probabilities']):.2f}), but it is uncertain "
                     f"({'; '.join(shot.get('uncertain_reasons', []))}), so shot-specific advice is withheld.")
        rel_shot = dict(rel_shot, ok=False)
    elif shot:
        nm = SHOT_LABEL.get(shot["shot"], shot["shot"])
        if rel_shot["ok"]:
            paras.append(f"Shot: {nm} (fused model score {max(shot['probabilities']):.2f}).")
        else:
            paras.append(f"The shot model says '{nm}' (score {max(shot['probabilities']):.2f}), but this answer is not trustworthy on this "
                         f"camera setup: {rel_shot['text']} Shot-specific advice is therefore withheld.")
    else:
        paras.append("No shot could be recognised (pose or model stage failed).")
    inp = dict(shot=shot if rel_shot["ok"] else None, ball=ball, timing=dict(events_ms=tim.get("events_ms"), relationship=relationship,
               warnings=tim.get("notes", [])), mode="live")
    fb = generate_feedback(inp) if rel_shot["ok"] else dict(feedback="", statements=[], notes=[])
    if rel_shot["ok"] and fb["feedback"]:
        paras.append(fb["feedback"])
    ev = tim.get("events_ms") or {}; U = tim.get("uncertainty") or {}
    if ev.get("peak_hand_speed") is not None:
        p = ev["peak_hand_speed"]
        txt = f"Your hands reached their peak speed {p:.0f} ms into the clip (typical error of this measurement: about {U['peak_hand_speed']['mae_ms']} ms)."
        if ev.get("downswing_onset") is not None and ev["downswing_onset"] < p:
            txt += (f" The downswing appears to start about {p - ev['downswing_onset']:.0f} ms before that, but the downswing estimate is "
                    f"approximate (typical error about {U['downswing_onset']['mae_ms']} ms).")
        paras.append(txt)
    else:
        paras.append("Peak hand speed could not be measured in this clip.")
    if ev.get("stride_init") is not None and ev.get("stride_complete") is not None:
        d = ev["stride_complete"] - ev["stride_init"]
        if STRIDE_PLAUSIBLE_MS[0] <= d <= STRIDE_PLAUSIBLE_MS[1]:
            paras.append(f"Front-foot stride: about {d:.0f} ms from lift to plant. This is approximate "
                         f"(stride start is the least accurate event: typical error about {U['stride_init']['mae_ms']} ms).")
        else:
            paras.append(f"The detected stride events are {d:.0f} ms apart, outside the plausible range for a front-foot stride "
                         f"({STRIDE_PLAUSIBLE_MS[0]}-{STRIDE_PLAUSIBLE_MS[1]} ms), so no stride duration is reported.")
    elif tim:
        paras.append("The front-foot stride could not be measured reliably in this clip.")
    if relationship:
        for k, v in relationship.items():
            paras.append(f"{k.replace('_', ' ')}: {v:.0f} ms (camera offset supplied by you, not validated).")
    paras += technique_paragraphs(R.get("technique"), shot if rel_shot["ok"] else None, R.get("camera_view", "front_on"))
    paras.append("No judgement of 'early' or 'late' timing is made: that needs a reference set of your own good shots (at least 5).")
    return dict(paragraphs=paras, engine_feedback=fb)


def analyse_clip(cam1, cam2=None, out_root=None, recognizer=None, calibration=None, sync_offset_s=None, off_side_sign=1, candidate=None,
                 compare_recognizer=None, capture_info=None, reference_profile="phone", camera_view="front_on"):
    from . import shot_inference as si, video_analysis as va, timing_v2, report
    from .run_coaching_system import video_meta
    cam1 = Path(cam1); stem = cam1.stem; out = safe_mkdir(Path(out_root) / stem)
    R = dict(clip=stem, created=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), stages={}, limitations=[], version="2.2", camera_view=camera_view)
    def guard(name, fn):
        try: r = fn(); R["stages"][name] = "ok"; return r
        except Exception as e: R["stages"][name] = f"FAILED: {type(e).__name__}: {e}"; R.setdefault("tracebacks", {})[name] = traceback.format_exc(); return None
    R["cam1"] = guard("meta_cam1", lambda: video_meta(cam1))
    if capture_info:
        R["capture"] = capture_info
        if capture_info.get("measured_fps", 30) < 20:
            R["limitations"].append(f"the camera delivered only {capture_info['measured_fps']} frames/s: timing resolution is coarse")
        R["limitations"].append("laptop-camera footage: no shot model has been evaluated on this camera (models were evaluated on phone clips)")
    A = guard("pose_and_camera_motion", lambda: va.analyse_camera1(cam1))
    shot = None
    if A is not None:
        if candidate is not None:
            shot = guard("shot_recognition_candidate", lambda: candidate.predict_video(cam1, A["pose_full"], A["fps"], A["W"], A["H"], A["pose_tuple"]))
        else:
            rec = recognizer or si.ShotRecognizer()
            shot = guard("shot_recognition", lambda: rec.predict_video(cam1, pose=A["pose_tuple"]))
    R["shot"] = shot
    if candidate is not None and compare_recognizer is not None and A is not None:      # production model on the same pose, for comparison only
        prod = guard("shot_recognition_production_compare", lambda: compare_recognizer.predict_video(cam1, pose=A["pose_tuple"]))
        R["shot_comparison"] = shot_comparison(shot, prod, shot_reliability(None))
    rel_shot = shot_reliability(candidate); R["shot_reliability"] = rel_shot
    if candidate is not None and stem in own_training_clips(candidate.meta):
        rel_shot["text"] += f" NOTE: '{stem}' was one of the candidate's training clips, so this prediction is NOT a test result."
        R["limitations"].append(f"'{stem}' is in the candidate model's training data - its shot prediction here is in-sample")
    if not rel_shot["ok"]:
        R["limitations"].append("shot recognition is not validated for this camera setup (see Shot section)")
    tim = guard("timing", lambda: timing_v2.compute(A)) if A is not None else None
    R["timing"] = tim
    if A is not None and tim is not None:
        from . import technique
        tech = guard("technique", lambda: technique.from_analysis(A, tim))
        if tech is not None:
            lab = label_from_name(stem)
            shot_for_ref = lab or ((shot or {}).get("shot") if rel_shot["ok"] and shot and not shot.get("uncertain") else None)
            ref_path = REFERENCE_PROFILES.get(reference_profile, Path(str(reference_profile)))
            tech["comparison"] = technique.compare(tech, technique.load_reference(ref_path), shot_for_ref, stem)
            tech["comparison"]["shot_source"] = "file name label" if lab else ("model prediction" if shot_for_ref else "all shots (shot unknown/uncertain)")
            tech["comparison"]["reference_file"] = str(ref_path)
        R["technique"] = tech
    m2 = None
    if cam2 is not None:
        m2 = guard("meta_cam2", lambda: video_meta(cam2))
    else:
        R["stages"]["ball"] = "skipped: no Camera 2 video"
    events_s = {k: (v / 1000.0 if v is not None else None) for k, v in (tim or {}).get("events_ms", {}).items()} if tim else None
    ball, relationship, traj_png = ball_stage(cam2, m2, out, stem, calibration, off_side_sign, sync_offset_s, events_s, R, guard)
    R["ball"] = ball
    R["limitations"] += ["timing events are estimates: accuracy measured on only 7 manually annotated clips of one batter",
                         "technique values are 2-D image measurements from one camera position; they are not validated against expert labels or motion capture",
                         "bat-ball contact is not detected; peak hand speed is a proxy, not contact"]
    R["coaching"] = coaching(R, rel_shot, ball, relationship)
    from . import voice
    R["voice_script"] = guard("voice_script", lambda: voice.script(R))
    images = {}
    images["shot"] = guard("chart_shot", lambda: report.shot_chart(shot)) if shot else None
    images["timing"] = guard("chart_timing", lambda: report.timing_chart(tim)) if tim else None
    images["frames"] = guard("key_frames", lambda: report.key_frames(cam1, tim, A["pose_full"] if A else None)) if tim else None
    if traj_png is not None and Path(traj_png).exists():
        import base64; images["trajectory"] = "data:image/png;base64," + base64.b64encode(Path(traj_png).read_bytes()).decode()
    slim = {k: v for k, v in R.items() if k != "timing"}; slim["timing"] = {k: v for k, v in (tim or {}).items() if k != "signals"}
    safe_write_json(out / f"{stem}_result.json", slim)
    report.render(R, out / f"{stem}_report.html", images)
    txt = "\n".join([f"CLIP {stem}", *R["coaching"]["paragraphs"], "STAGES: " + "; ".join(f"{k}={v}" for k, v in R["stages"].items())])
    safe_write_text(out / f"{stem}_summary.txt", txt); print(txt)
    return R, out / f"{stem}_report.html"


def _say(R, enabled):
    if not enabled or not R.get("voice_script"): return
    from .voice import speak
    st = speak(R["voice_script"]); print("Voice:", "spoken" if st["ok"] else f"not available ({st['reason']})")


def batch_eval(y, p, model):
    classes = ["cover", "pull", "square_cut"]; cm = [[sum(1 for a_, b_ in zip(y, p) if a_ == r and b_ == c_) for c_ in classes] for r in classes]
    rec_ = [cm[i][i] / sum(cm[i]) if sum(cm[i]) else None for i in range(3)]
    return dict(n=len(y), confusion_rows_true_cols_pred=dict(zip(classes, cm)), recall=dict(zip(classes, rec_)),
                balanced_accuracy=float(np.mean([r for r in rec_ if r is not None])), accuracy=float(np.mean([a_ == b_ for a_, b_ in zip(y, p)])), model=model)


def main(argv=None):
    ap = argparse.ArgumentParser(description="AI Cricket Coaching System v2.2")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cam1"); g.add_argument("--batch", help="folder of Camera 1 clips")
    g.add_argument("--record", action="store_true", help="record one clip from the laptop camera (Camera 1), then analyse it")
    ap.add_argument("--camera", default="0", help="camera index (default 0 = built-in laptop camera) or a video file for a dry run")
    ap.add_argument("--seconds", type=float, help="recording length limit in seconds (default: until SPACE, max 15)")
    ap.add_argument("--no-preview", action="store_true", help="record without a preview window (fixed length, default 6 s)")
    ap.add_argument("--camera-view", default="front_on", choices=["front_on", "side_on"],
                    help="where Camera 1 stands: front_on (facing the batter, like your phone clips) or side_on; side-on enables side-view coaching conventions")
    ap.add_argument("--voice", action="store_true", help="speak the coaching summary when a single clip / recording is analysed (Windows speech)")
    ap.add_argument("--reference-profile", default=None, help="technique reference: phone (default for files), laptop (default for --record), or a JSON path")
    ap.add_argument("--cam2"); ap.add_argument("--cam2-dir", help="batch: folder with Camera 2 clips of the same names")
    ap.add_argument("--calibration"); ap.add_argument("--sync-offset-s", type=float); ap.add_argument("--off-side-sign", type=int, default=1, choices=[-1, 1])
    ap.add_argument("--annotations", help="timing annotations CSV (clip, stride_init, stride_complete, downswing_onset, peak_hand_speed)")
    ap.add_argument("--out")
    ap.add_argument("--shot-model", default="production", choices=["production", "candidate", "experimental"],
                    help="production = deployed CNN+LSTM (default); experimental = EXPERIMENTAL own_domain_v2 (3-seed average); "
                         "candidate = EXPERIMENTAL model from --candidate-dir. Experimental models are not deployed.")
    ap.add_argument("--candidate-dir", default=None, help="default: models\\candidates\\own_domain_v1 (candidate) or own_domain_v2 (experimental)")
    ap.add_argument("--compare", action="store_true", help="with an experimental model: also run the deployed model and show both")
    a = ap.parse_args(argv)
    out_root = safe_mkdir(a.out or V2_ROOT / "results" / "app" / dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    from . import shot_inference as si, report
    cand = None; cmp_rec = None
    if a.shot_model in ("candidate", "experimental"):
        from .shot_candidate import CandidateShotRecognizer
        a.candidate_dir = a.candidate_dir or str(V2_ROOT / "models" / "candidates" / ("own_domain_v2" if a.shot_model == "experimental" else "own_domain_v1"))
        cand = CandidateShotRecognizer(a.candidate_dir); rec = None
        print(f"NOTE: using the EXPERIMENTAL shot model {a.candidate_dir} ({len(cand.members)} member model(s); not the deployed model)")
        if a.compare:
            cmp_rec = si.ShotRecognizer()
    else:
        rec = si.ShotRecognizer()
        if a.compare: print("NOTE: --compare has no effect with the production model alone; add --shot-model experimental")
    if a.record:
        from .capture import record
        src = int(a.camera) if str(a.camera).isdigit() else a.camera
        path, info = record(out_root / "recordings", source=src, seconds=a.seconds, preview=not a.no_preview)
        if path is None:
            print("Recording cancelled."); return 0
        print(f"Recorded {info['frames']} frames in {info['seconds']} s (measured {info['measured_fps']} fps; camera reports {info['nominal_fps']}): {path}")
        R, page = analyse_clip(path, None, out_root, rec, None, None, a.off_side_sign, cand, cmp_rec, capture_info=info,
                               reference_profile=a.reference_profile or "laptop", camera_view=a.camera_view)
        print(f"\nReport: {page}"); _say(R, a.voice); return 0
    if a.cam1:
        R, page = analyse_clip(a.cam1, a.cam2, out_root, rec, a.calibration, a.sync_offset_s, a.off_side_sign, cand, cmp_rec,
                               reference_profile=a.reference_profile or "phone", camera_view=a.camera_view)
        print(f"\nReport: {page}"); _say(R, a.voice); return 0
    clips = sorted(p for p in Path(a.batch).iterdir() if p.suffix.lower() in VIDEO_EXT)
    rows, y, p, yp, pp = [], [], [], [], []
    for c in clips:
        c2 = None
        if a.cam2_dir:
            c2 = next((q for q in Path(a.cam2_dir).glob(c.stem + ".*") if q.suffix.lower() in VIDEO_EXT), None)
        R, page = analyse_clip(c, c2, out_root, rec, a.calibration, None, a.off_side_sign, cand, cmp_rec, reference_profile=a.reference_profile or "phone",
                               camera_view=a.camera_view)
        lab = label_from_name(c.stem); pred = (R.get("shot") or {}).get("shot")
        prod_pred = (((R.get("shot_comparison") or {}).get("production")) or {}).get("shot")
        rows.append(dict(clip=c.stem, href=f"{c.stem}/{page.name}", label=lab, shot=pred, correct=(None if lab is None or pred is None else lab == pred),
                         peak=(R.get("timing") or {}).get("peak_hand_speed"), status="; ".join(f"{k}={v}" for k, v in R["stages"].items() if v != "ok") or "all ok",
                         events={k: (R.get("timing") or {}).get(k) for k in ("stride_init", "stride_complete", "downswing_onset", "peak_hand_speed")},
                         production_shot=prod_pred, uncertain=(R.get("shot") or {}).get("uncertain")))
        if lab and pred: y.append(lab); p.append(pred)
        if lab and prod_pred: yp.append(lab); pp.append(prod_pred)
    evaluation = None
    in_sample = [r["clip"] for r in rows if cand is not None and r["clip"] in own_training_clips(cand.meta)]
    if y:
        evaluation = batch_eval(y, p, ("EXPERIMENTAL candidate " + Path(a.candidate_dir).name) if cand is not None else "production (deployed)")
        if yp: evaluation["production_same_clips"] = batch_eval(yp, pp, "production (deployed), run for comparison")
        if in_sample:
            evaluation["WARNING"] = (f"{len(in_sample)} of these clips were used to TRAIN the candidate - this is NOT an accuracy measure. "
                                     f"Its held-out (leave-one-clip-out) result is in its candidate folder (candidate.json / app_evaluation.json).")
    if a.annotations:
        from .timing_eval import evaluate
        import pandas as pd
        ann = pd.read_csv(a.annotations); ann = ann.dropna(subset=["stride_init"]) if "stride_init" in ann else ann
        ann = ann[ann["clip"].isin([r["clip"] for r in rows])]          # score only the clips analysed in this run
        long = [dict(clip=r["clip"], event=k, frame=int(r[k]), fps=float(r["fps"]), annotator=str(r.get("annotator", "")))
                for _, r in ann.iterrows() for k in ("stride_init", "stride_complete", "downswing_onset", "peak_hand_speed")
                if str(r.get(k, "")).strip() not in ("", "nan", "none")]
        pred = pd.DataFrame([dict(clip=r["clip"], **{k: (np.nan if v is None else v) for k, v in r["events"].items()}) for r in rows])
        per, summ = evaluate(pred, pd.DataFrame(long)); safe_to_csv(per, out_root / "timing_eval_per_event.csv"); safe_to_csv(summ, out_root / "timing_eval_summary.csv")
        print(summ.to_string())
    safe_write_json(out_root / "batch_summary.json", dict(rows=rows, shot_evaluation=evaluation))
    page = report.render_index(rows, out_root / "index.html", evaluation); print(f"\nIndex: {page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
