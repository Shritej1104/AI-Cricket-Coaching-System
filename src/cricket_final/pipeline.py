"""Final demonstration pipeline (Camera 1 only). New module: it calls the v2.2 modules unchanged
(video_analysis, timing_v2, technique, voice.speak) and adds the finalisation rules:
  * every statement carries its basis: MODEL PREDICTION / MEASURED / ESTIMATE / COACHING CONVENTION;
  * shot-specific advice only when the prediction is not uncertain AND the predicted class has been tested on this kind of
    footage (own-camera leave-one-clip-out for cover/pull/square_cut; nothing exists for straight/defense on your camera);
  * camera-angle-sensitive or unrepeatable technique measurements are disabled (listed with the reason, never coached on);
  * only peak hand speed is used from timing (stride start error ~307 ms is larger than a stride, so no stride duration).
"""
from __future__ import annotations
import base64, datetime as dt, html, io, json, traceback
from pathlib import Path
import numpy as np
from .shot_models import DISPLAY

KEEP_TECHNIQUE = {   # measurement -> why it is kept
    "stance_stillness": "sideways hip movement before the stride, camera-stabilised; a relative measure",
    "follow_through_sway": "sideways hip movement in the 0.5 s after the hand-speed peak, camera-stabilised; a relative measure",
}
DISABLED_TECHNIQUE = {
    "stance_width": "camera-angle sensitive: in a side-on batting stance the feet are spread along the pitch, i.e. towards a front-on camera, so the image shows only a small sideways offset (corrected on 13 Nov; earlier versions listed it as usable)",
    "stance_knee_angle": "unrepeatable: changes strongly when the stance window shifts by its timing error",
    "head_drop": "unrepeatable: depends on the hand-speed peak (error ~167 ms) and vertical camera angle",
    "front_knee_plant": "camera-angle sensitive: a 2-D knee angle from a front-on camera is not the true knee flexion",
    "front_knee_contact": "camera-angle sensitive (2-D projection) and anchored to an estimated event",
    "shoulder_tilt_stance": "camera-angle sensitive: depends on camera height and roll",
    "stride_length": "camera-angle sensitive: from a front-on camera the forward stride is mostly invisible",
    "head_vs_front_foot": "camera-angle sensitive: front-on view measures a sideways offset, not head-over-foot",
}
CONVENTIONS = {   # generic coaching conventions (not measured facts about the player)
    "cover": "Cover drive: step towards the pitch of the ball with the front shoulder leading, keep the head over the front knee and play with a full face of the bat close to the pad.",
    "pull": "Pull shot: pick the short ball early, move back and across, hit the ball in front of the body and roll the wrists to keep it down.",
    "square_cut": "Square cut: it needs width and a short length; move back and across, extend the arms and hit down on the ball square of the wicket.",
    "straight": "Straight drive: play along the line of the ball with a full face and the head over the ball; when lofting, commit fully and keep the bat path straight.",
    "defense": "Defensive shot: soft hands, bat close to the pad and angled down, head over the ball so it drops at your feet.",
}
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 31), (28, 32), (0, 11), (0, 12)]


def _label_from_name(stem):
    s = stem.lower()
    for pre, lab in (("squarecut", "square_cut"), ("square", "square_cut"), ("pull", "pull"), ("cover", "cover"),
                     ("straight", "straight"), ("defense", "defense"), ("defence", "defense")):
        if s.startswith(pre): return lab
    return None


SKELETON_BGR = (255, 255, 255)        # one solid colour for every frame: no colour changes, glow or blinking
OUTLINE_BGR = (40, 40, 40)            # 1-px dark edge (not a glow) so the white lines stay visible against white clothing


def draw_pose(frame, pts, W=None, H=None, bad=False, thickness=2):
    """Solid white skeleton drawn at the DISPLAY resolution (frame is already resized), so line width is constant on screen.
    Rejected frames (identity filter) get no skeleton; they are marked with a small red 'pose rejected' tag instead."""
    import cv2
    h, w = frame.shape[:2]
    if bad:
        cv2.rectangle(frame, (4, h - 26), (150, h - 6), (0, 0, 200), -1)
        cv2.putText(frame, "pose rejected", (9, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return frame
    if pts is None or not np.isfinite(pts[:, 0]).any(): return frame
    xy = np.stack([pts[:, 0] * w, pts[:, 1] * h], 1)
    J = [i for i in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28) if np.isfinite(xy[i]).all()]
    E_ = [(a, b) for a, b in EDGES if np.isfinite(xy[[a, b]]).all()]
    for col, extra in ((OUTLINE_BGR, 2), (SKELETON_BGR, 0)):      # thin dark edge first so white stays visible on white kit
        for a, b in E_: cv2.line(frame, tuple(map(int, xy[a])), tuple(map(int, xy[b])), col, thickness + extra, cv2.LINE_AA)
        for i in J: cv2.circle(frame, tuple(map(int, xy[i])), thickness + 1 + extra // 2, col, -1, cv2.LINE_AA)
    return frame


def _rejected(pose_full, pose_filtered, f):
    return bool(np.isfinite(pose_full[f][:, 0]).any() and not np.isfinite(pose_filtered[f][:, 0]).any())


def overlay_frames(video, pose_full, pose_filtered, picks, max_h=360, store=None):
    """Key frames, cropped to the batter, with the white skeleton; rejected frames carry a red 'pose rejected' tag.
    store: video_pass.FrameStore with the frames kept from the single decoding pass (no re-decoding / seeking)."""
    import cv2
    cap = None if store is not None else cv2.VideoCapture(str(video)); out = []
    for f, name in picks:
        if store is not None:
            fr = store.get(int(f)); ok = fr is not None
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, fr = cap.read()
        if not ok: continue
        H, W = fr.shape[:2]; p = pose_full[f].copy(); rej = _rejected(pose_full, pose_filtered, f)
        if np.isfinite(p[:, 0]).any():
            x0, x1 = np.nanmin(p[:, 0]) * W, np.nanmax(p[:, 0]) * W; y0, y1 = np.nanmin(p[:, 1]) * H, np.nanmax(p[:, 1]) * H
            side = int(max(2.2 * (y1 - y0), 2.2 * (x1 - x0), 96)); cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
            X0, Y0 = max(0, cx - side // 2), max(0, cy - side // 2); fr = fr[Y0:cy + side // 2, X0:cx + side // 2]
            p[:, 0] = (p[:, 0] * W - X0) / fr.shape[1]; p[:, 1] = (p[:, 1] * H - Y0) / fr.shape[0]      # re-normalise to the crop
        sc = max_h / fr.shape[0]; fr = cv2.resize(fr, (max(1, int(fr.shape[1] * sc)), max_h), interpolation=cv2.INTER_AREA)
        draw_pose(fr, p, bad=rej)
        out.append((cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), f"{name} (frame {f})" + (" - pose rejected" if rej else "")))
    if cap is not None: cap.release()
    return out


def _batter_box(pose_full, W, H, pad=0.6):
    """One fixed crop for the whole clip around where the batter is (robust percentiles of the pose extent), so the skeleton is
    large enough to see and the view does not jump between frames."""
    v = np.isfinite(pose_full[:, 0, 0])
    if not v.any(): return 0, 0, int(W), int(H)
    P = pose_full[v][:, :, :2]
    x0, x1 = np.nanpercentile(P[:, :, 0], 2) * W, np.nanpercentile(P[:, :, 0], 98) * W
    y0, y1 = np.nanpercentile(P[:, :, 1], 2) * H, np.nanpercentile(P[:, :, 1], 98) * H
    bw, bh = x1 - x0, y1 - y0; side_h = bh * (1 + 2 * pad); side_w = max(bw * (1 + 2 * pad), side_h * 0.75)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0, X1 = int(max(0, cx - side_w / 2)), int(min(W, cx + side_w / 2)); Y0, Y1 = int(max(0, cy - side_h / 2)), int(min(H, cy + side_h / 2))
    return X0, Y0, X1, Y1


def skeleton_gif(video, pose_full, pose_filtered, path, max_frames=110, out_h=380, store=None, fps=None):
    """Animated GIF cropped to the batter, with the white skeleton. Every k-th frame at its real-time pace, one shared colour
    palette (per-frame palettes made colours shimmer from frame to frame) and no dithering.
    store: frames kept from the single decoding pass (video_pass.FrameStore), so the video is not decoded again."""
    import cv2, math
    from PIL import Image
    cap = None
    if store is None:
        cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps or 30.0; T = len(pose_full)
    k = max(1, math.ceil(T / max_frames)); ims, n = [], 0; box = None
    while True:
        if store is not None:
            if n >= len(store): break
            if n % k != 0: n += 1; continue
            fr = store.get(n); ok = fr is not None
        else:
            ok, fr = cap.read()
        if not ok: break
        if n % k == 0 and n < T:
            H, W = fr.shape[:2]
            if box is None: box = _batter_box(pose_full, W, H)
            X0, Y0, X1, Y1 = box; crop = fr[Y0:Y1, X0:X1]; sc = out_h / crop.shape[0]
            crop = cv2.resize(crop, (max(1, int(round(crop.shape[1] * sc))), out_h), interpolation=cv2.INTER_AREA)
            p = pose_full[n].copy(); p[:, 0] = (p[:, 0] * W - X0) / (X1 - X0); p[:, 1] = (p[:, 1] * H - Y0) / (Y1 - Y0)
            draw_pose(crop, p, bad=_rejected(pose_full, pose_filtered, n))
            ims.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        n += 1
    if cap is not None: cap.release()
    if not ims: return None
    width = ims[0].width; sample = ims[::max(1, len(ims) // 6)][:6]
    board = Image.new("RGB", (width * len(sample), ims[0].height))
    for i, im in enumerate(sample): board.paste(im, (i * width, 0))
    pal = board.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=max(40, int(round(1000 * k / fps))), loop=0, optimize=False, disposal=1)
    return path


def _b64(rgb):
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def evidence_for(model_meta: dict, shot_class: str | None) -> dict:
    """What has been measured about this model, per class, on which footage (from candidate.json; never guessed)."""
    ev = model_meta.get("evidence") or {}
    own = ev.get("own_camera_loco") or {}; pub = ev.get("public_test") or {}
    tested_own = shot_class in (own.get("classes") or [])
    return dict(own=own, public=pub, tested_on_own_camera=tested_own,
                own_ok=bool(own.get("balanced_accuracy") is not None and own["balanced_accuracy"] >= 0.60))


def clean_pose(A):
    """Pose fix (final version): camera-stabilise FIRST, then the identity filter (v2.1 did it the other way round, so camera
    motion made correct frames look like jumps - e.g. cover1 frames 3-8). Checked on the 7 annotated clips: all four event
    accuracies are identical to v2.1 (posefix/filter_order_result.json); rejected frames fall from 13 to 7 - the 6 no longer
    rejected are cover1's frames, which the visual check showed are on the batter."""
    from cricket_v2 import timing_v2
    from cricket_v2.video_analysis import stabilise
    pose = A["pose_full"]
    if A.get("cam") is not None:
        pose = stabilise(pose, A["cam"], A["W"], A["H"])
    return timing_v2.identity_filter(pose, A["W"], A["H"], A["fps"])


def compute_timing(A, pose_clean, n_rej):
    """Production event detector (unchanged) through timing_v3: real frame timing (decoder timestamps; variable-frame-rate
    clips resampled to an even grid first) and per-clip quality warnings for the hand-speed peak."""
    from cricket_v2 import timing_v2
    from . import timing_v3
    W, H, fps = A["W"], A["H"], A["fps"]
    r = timing_v3.compute(pose_clean, W, H, fps, frame_ms=A.get("frame_ms"))
    ev = r["detector"]
    out = dict(r["frames"]); out["front_foot"] = ev.get("front_foot")
    out.update(notes=list(ev.get("notes", [])), identity_rejected_frames=n_rej, fps=fps,
               method="final: camera stabilisation + identity filter + production detector; " + r["method"],
               uncertainty={k: dict(timing_v2.VALIDATION[k]) for k in timing_v2.EVENTS})
    out["events_ms"] = r["events_ms"]; out["peak_quality"] = r["peak_quality"]
    hand = (ev.get("signals") or {}).get("hand")             # hand-speed proxy (torso lengths / s) used by the detector itself
    out["hand_speed"] = [None if not np.isfinite(x) else round(float(x), 4) for x in hand] if hand is not None else None
    out["hand_speed_t_ms"] = [round(float(x), 2) for x in r["signal_times_ms"]] if hand is not None else None
    return out


def analyse(video, recognizer, out_dir, model_label="", voice=False, progress=None, footage_is_camera1=True, source_notes=(),
            fast=True, hw_accel=False, pose_filter_cfg=None, signal_plan=None, skeleton=None):
    """progress: optional callback(stage_text) called as each stage starts (the interface shows it).
    footage_is_camera1: the balance check is only applied to your own front-on Camera 1 set-up.
    fast: single decoding pass (video_pass.analyse_video; identical pose, no re-decoding for the key frames and GIF).
          fast=False runs the previous path (cricket_v2.video_analysis.analyse_camera1 + re-decoding) for comparison.
    hw_accel: ask OpenCV/FFmpeg for hardware video decoding (only if validated on the PC; off by default).
    signal_plan: pose_filter.SignalPlan - which measurements read the Kalman-filtered pose (default: pose_filter.SignalPlan(),
          i.e. RTS smoothing for the joint-angle and hand-path trajectories, raw for hand speed / timing / balance / technique;
          see pose_filter.DEFAULT_SOURCES). The environment variable CRICKET_POSE_FILTER=off gives an all-raw plan.
          The shot classifier always reads the raw pose; the raw arrays are never modified.
    skeleton: "raw" (default) or "filtered" - landmarks used for the skeleton drawings (filtered = display only).
    pose_filter_cfg: legacy (before the signal plan): an enabled KalmanConfig makes every planned measurement read the filtered
          pose with that filter mode."""
    import time as _time
    from cricket_v2 import video_analysis as va, technique
    from . import coach
    step = (lambda t: progress(t)) if progress else (lambda t: None)
    video = Path(video); stem = video.stem; out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    R = dict(clip=stem, created=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), stages={}, statements=[], limitations=[], version="final-1",
             model=model_label or getattr(recognizer, "meta", {}).get("name", "?"))
    R["perf"] = {}                                   # wall-clock seconds per stage (shown in the report and benchmarks)
    def guard(name, fn):
        t0 = _time.perf_counter()
        try: r = fn(); R["stages"][name] = "ok"; return r
        except Exception as e:
            R["stages"][name] = f"FAILED: {type(e).__name__}: {e}"; R.setdefault("tracebacks", {})[name] = traceback.format_exc(); return None
        finally:
            R["perf"][name] = round(_time.perf_counter() - t0, 3)
    def say(text, basis): R["statements"].append(dict(text=text, basis=basis))
    for note in source_notes:                      # e.g. Quick Capture: webcam footage the models were never tested on
        say(note, "LIMITATION"); R["limitations"].append(note)
    R["source"] = "quick_capture" if source_notes else "video"
    step("Step 1 of 5 - finding the batter's pose in every frame")
    t_start = _time.perf_counter()
    if fast:
        from . import video_pass
        A = guard("pose", lambda: video_pass.analyse_video(
            video, hw_accel=hw_accel, progress=lambda f: step(f"Step 1 of 5 - finding the batter's pose in every frame ({f:.0%} of the frames done)")))
    else:
        A = guard("pose", lambda: va.analyse_camera1(video))
    if A is not None:
        R["perf_pose_detail"] = A.get("stage_seconds"); R["decode_info"] = A.get("decode_info")
    if A is None:
        say("Pose estimation failed, so nothing could be analysed.", "SYSTEM"); return R, None, [], None
    pf = A["pose_full"]; clean, n_rej = clean_pose(A)
    filt = np.where(np.isfinite(clean[:, :1, :1]), pf, np.nan)          # raw coordinates of the frames that passed the filter (for drawing)
    # ---- Kalman filter (pose_filter.py): a filtered COPY; each measurement reads raw or filtered according to the signal plan
    from . import pose_filter
    if signal_plan is None and pose_filter_cfg is not None and pose_filter_cfg.enabled:      # legacy switch: everything filtered
        signal_plan = pose_filter.SignalPlan(workflow="live" if pose_filter_cfg.mode == "forward" else "offline", q=pose_filter_cfg.q,
                                             sources={k: "filtered" for k in pose_filter.DEFAULT_SOURCES})
    plan = signal_plan or pose_filter.plan_from_env()
    if skeleton is not None:
        plan = pose_filter.SignalPlan(workflow=plan.workflow, q=plan.q, sources=dict(plan.sources), skeleton_display=skeleton)
    R["signal_plan"] = plan.as_dict(); clean_f = None; R["pose_filter"] = dict(enabled=False)
    if plan.needs_filter():
        res_f = guard("pose_filter", lambda: pose_filter.smooth_pose(clean, A["fps"], A["W"], A["H"], plan.kalman()))
        if res_f and not res_f[1].get("skipped"):
            clean_f, R["pose_filter"] = res_f
        else:
            R["pose_filter"] = dict(enabled=False, failed=True, info=(res_f or [None, None])[1])
            say("The Kalman filter could not be applied to this clip, so every measurement uses the unfiltered pose.", "SYSTEM")
    def pose_for(measurement):
        return clean_f if (clean_f is not None and plan.source(measurement) == "filtered") else clean
    R["signal_sources"] = {m: ("filtered" if pose_for(m) is clean_f and clean_f is not None else "raw") for m in pose_filter.DEFAULT_SOURCES}
    R["signal_sources"]["shot_classifier"] = "raw (fixed)"
    if clean_f is not None:
        filt_names = [m for m, v in R["signal_sources"].items() if v == "filtered"]
        say(f"Kalman filter ({plan.mode.upper()}, {'offline smoother, no time lag' if plan.mode == 'rts' else 'causal filter'}) used for: "
            + ", ".join(m.replace("_", " ") for m in filt_names) + ". Unfiltered pose used for the shot model, hand speed, timing and balance "
            "(see the signal sources in the report).", "SYSTEM")
    valid = int(np.isfinite(pf[:, 0, 0]).sum())
    R["pose"] = dict(frames=len(pf), valid=valid, rejected_identity_filter=n_rej, fps=A["fps"], size=[A["W"], A["H"]])
    say(f"Pose found in {valid} of {len(pf)} frames; {n_rej} frame(s) rejected as inconsistent with the batter's body (marked 'pose rejected').", "MEASURED")
    # ---- shot
    step("Step 2 of 5 - recognising the shot")
    shot = guard("shot", lambda: recognizer.predict_video(video, pf, A["fps"], A["W"], A["H"], A["pose_tuple"]))
    R["shot"] = shot; meta = getattr(recognizer, "meta", {}) or {}
    lab = _label_from_name(stem)
    in_training = stem in set(meta.get("own_training_clips") or [])
    if shot:
        k = shot["shot"]; sc = max(shot["probabilities"]); nm = DISPLAY.get(k, k); ev = evidence_for(meta, k)
        R["shot_evidence"] = ev
        say(f"Shot model ({R['model']}): '{nm}', score {sc:.2f}. The score is the model's output, not a calibrated probability.", "MODEL PREDICTION")
        if shot.get("uncertain"):
            say("The prediction is UNCERTAIN (" + "; ".join(shot.get("uncertain_reasons", [])) + "), so no shot-specific advice is given.", "MODEL PREDICTION")
        if in_training:
            say(f"'{stem}' was used to train this model, so this prediction is in-sample and is NOT evidence of accuracy.", "LIMITATION")
        if lab:
            say(f"File-name label: {DISPLAY.get(lab, lab)} ({'agrees' if lab == k else 'DISAGREES'} with the model).", "FILE NAME")
        advice_ok = (not shot.get("uncertain")) and ev["tested_on_own_camera"] and ev["own_ok"] and not in_training
        if not ev["tested_on_own_camera"]:
            say(f"'{nm}' has never been tested on Camera 1 footage (no such clips exist); it was evaluated on broadcast clips only.", "LIMITATION")
        R["shot_advice_given"] = bool(advice_ok)
    else:
        say("No shot could be recognised (too few pose frames).", "SYSTEM")
    # ---- timing (estimate; only peak hand speed is used)
    step("Step 3 of 5 - timing the movement and measuring balance")
    tim = guard("timing", lambda: compute_timing(A, pose_for("hand_speed_timing"), n_rej)); R["timing"] = tim
    pk = (tim or {}).get("events_ms", {}).get("peak_hand_speed")
    if pk is not None:
        say(f"Peak hand speed about {pk / 1000:.2f} s into the clip (typical error about 167 ms on 7 annotated clips). It is a movement-timing proxy, "
            "not the moment of bat-ball contact, so no early/late judgement is made.", "ESTIMATE")
    else:
        say("Peak hand speed could not be found in this clip.", "ESTIMATE")
    R["limitations"].append("stride start/finish are not reported: their typical error (307 ms / 92 ms, 7 annotated clips) is too large for a stride duration")
    # ---- technique (kept measurements only)
    tev = {k: tim.get(k) for k in ("stride_init", "stride_complete", "downswing_onset", "peak_hand_speed")} if tim is not None else {}
    tech = guard("technique", lambda: technique.compute(pose_for("technique_other"), A["W"], A["H"], A["fps"], tev, tim.get("front_foot"))) if tim is not None else None
    if tech and pose_for("balance_sway") is not pose_for("technique_other"):     # balance reads its own planned signal
        tb = guard("technique_balance", lambda: technique.compute(pose_for("balance_sway"), A["W"], A["H"], A["fps"], tev, tim.get("front_foot")))
        if tb is not None:
            if "follow_through_sway" in tb["values"]: tech["values"]["follow_through_sway"] = tb["values"]["follow_through_sway"]
            else: tech["values"].pop("follow_through_sway", None)
    # ---- movement trajectories (2-D joint angles, hand path): descriptive only, planned raw/filtered per measurement
    from . import movement
    R["movement"] = guard("movement", lambda: movement.compute(clean, clean_f, A["W"], A["H"], A["fps"], (tim or {}).get("front_foot"),
                                                               plan, frame_ms=A.get("frame_ms"))) or dict(available=False)
    kept = {}
    if tech:
        for key, why in KEEP_TECHNIQUE.items():
            v = tech["values"].get(key)
            if not v: continue
            sens = v.get("sensitivity") or 0.0
            if sens > 0.5 * abs(v["value"]):          # the value changes too much if its anchor event is off by its typical error
                R.setdefault("technique_unstable_here", {})[key] = v
                say(f"{v['label']}: not reported for this clip - it would change by up to {sens:.2f} {v['unit']} if the anchor event "
                    f"is off by its typical error, which is more than half of the value ({v['value']:.2f}).", "MEASURED")
                continue
            kept[key] = dict(v, why_kept=why)
            if key == "follow_through_sway": continue          # reported by the coach section with its comparison (no duplicate line)
            say(f"{v['label']}: {v['value']:.2f} {v['unit']} (would change by up to {sens:.2f} if the anchor event is off by its typical error). "
                f"Used by the coach only as described under Coach's feedback.", "MEASURED")
    R["technique_kept"] = kept; R["technique_disabled"] = DISABLED_TECHNIQUE
    R["limitations"] += ["technique values are 2-D image measurements from one camera position, not validated against expert labels or motion capture",
                         "all own-camera evidence comes from 13 clips of one batter in one session",
                         "Camera 2 (ball) is not used in this demonstration"]
    # ---- coach's feedback (coach.py: only what is measured; otherwise says it cannot assess)
    # ---- balance: leave-one-out personalised baseline (balance.py)
    def _balance():
        from . import balance
        from cricket_v2.safe_io import V2_ROOT
        raw = ((tech or {}).get("values") or {}).get("follow_through_sway")
        try: R["clip_sha256"] = balance.file_sha256(video)
        except Exception: R["clip_sha256"] = None
        return balance.compare(raw["value"] if raw else None, (raw.get("sensitivity") or 0.0) if raw else None, balance.load_baseline(V2_ROOT),
                               clip_sha=R["clip_sha256"], clip_name=stem, footage_is_camera1=footage_is_camera1)
    R["balance"] = guard("balance", _balance) or dict(status="cannot_assess", reasons=["the balance baseline could not be loaded"])
    if R["balance"].get("excluded"):
        say(f"This clip ({', '.join(R['balance']['excluded'])}) is one of your baseline clips; it was left out of its own reference "
            "(leave-one-out), so it is compared only with your other recorded shots.", "LIMITATION")
    C = coach.assess(R, footage_is_camera1=footage_is_camera1); R["coach"] = C
    for basis, text in C["evidence"]: say(text, basis)
    # ---- visuals
    step("Step 4 of 5 - drawing the skeleton")
    events = [(tim.get(k), k.replace("_", " ") + " (est.)") for k in ("stride_init", "stride_complete", "peak_hand_speed") if tim and tim.get(k) is not None]
    picks = events or [(int(i), "frame") for i in np.linspace(0, len(pf) - 1, 4).astype(int)]
    store = A.get("display")
    disp = pf                                          # skeleton landmarks: raw unless a filtered display was selected
    if plan.skeleton_display == "filtered":
        sm = guard("skeleton_filter", lambda: pose_filter.smooth_pose(filt, A["fps"], A["W"], A["H"], plan.kalman())[0])
        if sm is not None:
            disp = pf.copy(); ok = np.isfinite(filt[:, 0, 0]); disp[ok] = sm[ok]
            say("Skeleton drawn from Kalman-smoothed landmarks (display only; the measurements are unaffected by this choice).", "SYSTEM")
    R["skeleton_display"] = "filtered" if disp is not pf else "raw"
    frames = guard("overlay", lambda: overlay_frames(video, disp, filt, picks, store=store)) or []
    gif = guard("skeleton_gif", lambda: skeleton_gif(video, disp, filt, out / f"{stem}_skeleton.gif", store=store, fps=A["fps"]))
    R["voice_script"] = C["spoken"]                  # the voice says exactly the written coach's feedback
    step("Step 5 of 5 - drawing the graphs and writing the report")
    from . import charts
    R["charts"] = {}
    for name, fn in (("timing", charts.timing_chart), ("balance", charts.balance_chart), ("movement", charts.movement_chart)):
        f = guard(f"chart_{name}", lambda fn=fn, name=name: fn(R, out / f"{stem}_{name}.png"))
        if f: R["charts"][name] = str(f)
    R["perf"]["total_before_report"] = round(_time.perf_counter() - t_start, 3)
    page = guard("report", lambda: render_report(R, out / f"{stem}_report.html", frames))
    (out / f"{stem}_result.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    if voice:
        from .voice_coach import speak
        R["voice_status"] = speak(R["voice_script"])
    return R, page, frames, gif


def load_score_reliability(model_name):
    """Empirical accuracy by output level, from the held-out evaluation (only exists for five_class_v1)."""
    try:
        from cricket_v2.safe_io import V2_ROOT
        f = V2_ROOT / "results" / "diagnostics" / "coach_baseline_20261113" / f"score_reliability_{model_name}.json"
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None


def score_panel_html(R):
    """Shot-recognition panel. Deliberately NOT a pie/donut and NOT percentages: the outputs are uncalibrated (on held-out clips a
    top output of 0.90-1.00 was right only 83 % of the time), so drawing them as shares of a whole would present them as
    probabilities. Shown instead: the outputs as separate 0-1 bars, the pre-registered confident/uncertain call, seed agreement,
    and how often the model was actually right at this output level on held-out clips."""
    e = html.escape; shot = R.get("shot")
    if not shot:
        return "<div class='sp'><b>No shot recognised</b> - not enough pose frames.</div>"
    k = shot["shot"]; probs = shot["probabilities"]; top = max(probs); unc = shot.get("uncertain")
    mp = shot.get("member_predictions") or {}; agree = sum(v == k for v in mp.values())
    chip = ("<span class='sp-chip sp-warn'>Uncertain call</span>" if unc else "<span class='sp-chip'>Confident call</span>")
    seeds = f" · {agree} of {len(mp)} seed models agree" if mp else ""
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    rows = "".join(f"<div class='sp-row{' sp-top' if i == order[0] else ''}'><span class='sp-name'>{e(DISPLAY.get(shot['classes'][i], shot['classes'][i]))}</span>"
                   f"<span class='sp-bar'><span style='width:{max(1, int(round(100 * probs[i])))}%'></span></span><span class='sp-val'>{probs[i]:.2f}</span></div>"
                   for i in order)
    rel = load_score_reliability(R.get("model", "")); note = ""
    if rel:
        b = next((x for x in rel["bins"] if x["lo"] <= top < x["hi"] + (1e-9 if x["hi"] >= 1 else 0)), None)
        if b and b["n"]:
            note = (f"On {sum(x['n'] for x in rel['bins'])} held-out broadcast clips, when the top output was {b['lo']:.2f}-{b['hi']:.2f} "
                    f"the model was right {b['correct']} of {b['n']} times.")
        o = rel.get("own_camera_loco")
        if o: note += f" On your 13 Camera 1 clips (each left out of training in turn) it was right {o['correct']} of 13 (cover, pull and square cut only)."
    else:
        note = "No held-out analysis of output levels exists for this model."
    return (f"<div class='sp'><div class='sp-head'><b>{e(DISPLAY.get(k, k))}</b> {chip}<span class='sp-sub'>{seeds}</span></div>"
            f"<div class='sp-cap'>Model output for each shot, 0 to 1 - not a probability</div>{rows}"
            f"<div class='sp-note'>{e(note)} Shown as separate bars rather than a pie chart because the outputs are not shares of a whole.</div></div>")


SP_CSS = """.sp{font-size:14px;line-height:1.35}.sp-head{font-size:18px;margin-bottom:6px}.sp-sub{opacity:.75;font-size:13px}
.sp-chip{font-size:12px;padding:2px 8px;border-radius:10px;margin-left:8px;border:1px solid rgba(120,200,140,.7);color:inherit}
.sp-warn{border-color:rgba(230,160,60,.9)}.sp-cap{opacity:.75;font-size:12px;margin:4px 0 6px}
.sp-row{display:grid;grid-template-columns:190px 1fr 44px;gap:8px;align-items:center;margin:3px 0}.sp-top .sp-name{font-weight:600}
.sp-bar{height:10px;background:rgba(127,127,127,.18);border-radius:5px;overflow:hidden}.sp-bar span{display:block;height:100%;background:rgba(100,150,230,.9)}
.sp-val{text-align:right;font-variant-numeric:tabular-nums}.sp-note{opacity:.75;font-size:12px;margin-top:8px}"""


def coach_html(R, heading="h2"):
    e = html.escape; C = R.get("coach") or {}
    if not C: return ""
    tags = C.get("section_basis") or [""] * len(C["sections"])
    secs = "".join(f"<p><b>{e(lbl)}:</b> {e(txt)} <span class='muted' style='font-size:11px'>[{e(t)}]</span></p>" if t else
                   f"<p><b>{e(lbl)}:</b> {e(txt)}</p>" for (lbl, txt), t in zip(C["sections"], tags))
    said = (f"<blockquote style='margin:0 0 10px;padding:8px 12px;border-left:3px solid #2f6fdb;background:#f5f8fd'>"
            f"<b>What the coach says</b> <span class='muted' style='font-size:11px'>(spoken by the voice; wording varies, the assessment does not)</span>"
            f"<br>{e(C['spoken'])}</blockquote><p><b>Detailed feedback with evidence tags</b></p>") if C.get("spoken") else ""
    return f"{said}<p>{e(C['shot_line'])}</p>{secs}"


def capability_html(R):
    e = html.escape; C = R.get("coach") or {}
    if not C: return ""
    can = "".join(f"<li>{e(x)}</li>" for x in C["detectable"]); cannot = "".join(f"<li>{e(x)}</li>" for x in C["not_detectable"])
    return f"<h3>What this system can assess from Camera 1</h3><ul>{can}</ul><h3>What it cannot assess</h3><ul>{cannot}</ul>"


def _png_b64(path):
    try: return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()
    except Exception: return None


SUM_CSS = """.sm{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;font-size:13px;line-height:1.35}
.sm-t{border:1px solid rgba(127,127,127,.35);border-left:4px solid rgba(127,127,127,.6);border-radius:6px;padding:8px 10px}
.sm-t b{display:block;font-size:15px;margin:2px 0}.sm-k{opacity:.7;font-size:11px;text-transform:uppercase;letter-spacing:.04em}
.sm-ok{border-left-color:#3aa55c}.sm-warn{border-left-color:#d9822b}.sm-na{border-left-color:#8a8f98}.sm-info{border-left-color:#3b6fd1}
.tm{font-size:13px;line-height:1.4}.tm table{border-collapse:collapse;width:100%;margin-top:6px}.tm td,.tm th{padding:4px 6px;border-bottom:1px solid rgba(127,127,127,.25);text-align:left}
.tm-ind{display:flex;flex-wrap:wrap;gap:8px;margin:6px 0}.tm-pill{border:1px solid rgba(127,127,127,.5);border-radius:12px;padding:3px 10px}
.tm-pill.on{border-color:#3b6fd1}.tm-pill.off{border-style:dashed;opacity:.85}"""


def summary_html(R):
    """Four tiles: what the shot model said, the balance result, the timing estimate, and pose quality. Words, not scores."""
    e = html.escape; shot = R.get("shot") or {}; C = R.get("coach") or {}; tf = C.get("timing") or {}; P = R.get("pose") or {}
    if shot:
        nm = DISPLAY.get(shot["shot"], shot["shot"]); unc = shot.get("uncertain")
        t1 = ("sm-warn" if unc else "sm-info", "Shot (model prediction)", nm, "uncertain call - treat as a guess" if unc else "confident call (model output, not a probability)")
    else:
        t1 = ("sm-na", "Shot (model prediction)", "Not recognised", "too few pose frames")
    bs = (R.get("balance") or {}).get("status"); nref = (R.get("balance") or {}).get("n_ref")
    if C.get("mistake"):
        t2 = ("sm-warn", "Balance after the shot (measured)", "Off-balance finish", f"more than all {nref} of your other recorded shots")
    elif bs == "higher_than_usual":
        t2 = ("sm-info", "Balance after the shot (measured)", "A little higher than usual", f"still within the range of your {nref} other shots - not a mistake")
    elif C.get("balance_assessed"):
        t2 = ("sm-ok", "Balance after the shot (measured)", "Within your usual range", f"compared with {nref} of your other recorded shots")
    else:
        t2 = ("sm-na", "Balance after the shot", "Not assessed", "; ".join(C.get("reasons") or ["not measurable here"])[:120])
    pk = next((i for i in tf.get("items", []) if i["key"] == "peak_hand_speed"), None)
    if pk and pk["found"]:
        t3 = ("sm-info", "Movement timing (estimate)", f"Hands fastest at {pk['time_s']:.2f} s", f"±{pk['typical_error_s']:.2f} s · early / late not assessed")
    else:
        t3 = ("sm-na", "Movement timing (estimate)", "Not found", "early / late not assessed")
    t4 = ("sm-info" if P.get("valid", 0) >= 0.8 * max(1, P.get("frames", 1)) else "sm-warn", "Pose tracking (measured)",
          f"{P.get('valid', 0)} of {P.get('frames', 0)} frames", f"{P.get('rejected_identity_filter', 0)} frame(s) rejected by the identity check")
    return "<div class='sm'>" + "".join(f"<div class='sm-t {c}'><span class='sm-k'>{e(k)}</span><b>{e(v)}</b>{e(d)}</div>" for c, k, v, d in (t1, t2, t3, t4)) + "</div>"


def timing_html(R, img=True):
    """Timing Feedback: an indicator, the graph, the validated accuracy of each event and the explanation."""
    e = html.escape; tf = (R.get("coach") or {}).get("timing") or {}
    if not tf: return ""
    pk = tf["items"][0]
    pills = (f"<span class='tm-pill {'on' if pk['found'] else 'off'}'>Fastest part of the swing: {'found' if pk['found'] else 'not found'}</span>"
             "<span class='tm-pill off'>Bat-ball contact: not detected</span><span class='tm-pill off'>Early / late: not assessed</span>")
    g = _png_b64((R.get("charts") or {}).get("timing")) if img else None
    graph = f"<img src='{g}' style='max-width:100%' alt='hand speed over time'>" if g else ""
    rows = "".join(f"<tr><td>{e(i['name'])}</td><td>{'%.2f s' % i['time_s'] if i['found'] else 'not found'}</td>"
                   f"<td>±{i['typical_error_s']:.2f} s</td><td>{e(i['validated'])}</td><td>{e(i['use'])}</td></tr>" for i in tf["items"])
    return (f"<div class='tm'><p><b>{e(tf['indicator'])}</b></p><div class='tm-ind'>{pills}</div>{graph}"
            f"<table><tr><th>Event</th><th>Time in clip</th><th>Typical error</th><th>Validation</th><th>Use</th></tr>{rows}</table>"
            f"<p>{e(tf['explanation'])}</p></div>")


def balance_html(R, img=True):
    e = html.escape; C = R.get("coach") or {}
    chart = (R.get("charts") or {}).get("balance")
    if not chart:
        return "<p>Balance was not assessed for this clip: " + e("; ".join(C.get("reasons") or ["no reliable measurement"])) + ".</p>"
    g = _png_b64(chart) if img else None
    return ((f"<img src='{g}' style='max-width:100%' alt='balance compared with your recorded shots'>" if g else "") +
            balance_method_html(R))


def perf_html(R):
    """Measured wall-clock seconds per stage of this analysis (what the time was spent on)."""
    P = R.get("perf") or {}; D = R.get("perf_pose_detail") or {}
    if not P: return ""
    names = dict(pose="Decoding + pose + camera motion", shot="Shot recognition", timing="Timing events", technique="Technique measurements",
                 balance="Balance comparison", overlay="Key frames", skeleton_gif="Skeleton GIF", chart_timing="Timing graph",
                 chart_balance="Balance graph", report="Report")
    rows = "".join(f"<tr><td>{html.escape(names.get(k, k))}</td><td>{v:.2f} s</td></tr>" for k, v in P.items() if k in names)
    det = (" (of which: decoding " + f"{D.get('decode', 0):.1f} s, pose {D.get('pose', 0):.1f} s, camera motion {D.get('camera_motion', 0):.1f} s, "
           f"display copies {D.get('display_copy', 0):.1f} s)") if D else ""
    return (f"<h3>Processing time on this computer</h3><table>{rows}</table>"
            f"<p class='muted'>Total before the report: {P.get('total_before_report', 0):.1f} s{det}.</p>")


def balance_method_html(R):
    """Plain explanation of the baseline and the comparison (shown under the balance graph)."""
    e = html.escape; B = R.get("balance") or {}
    excl = (f" This clip ({e(', '.join(B['excluded']))}) is itself one of your baseline clips, so it was left out of its own reference."
            if B.get("excluded") else "")
    left = (f" {e(', '.join(B['left_out_as_off_balance']))} is left out of the reference because it is itself clearly off balance."
            if B.get("left_out_as_off_balance") else "")
    return ("<p class='muted'><b>How this is judged.</b> Measured quantity: how far your hips move sideways in the 0.5 s after your "
            "hands are fastest, in torso lengths, after removing camera movement. Reference: your own stable Camera 1 clips "
            f"({B.get('n_ref', 0)} used here; at least 8 are required).{excl}{left} The bar on the diamond is the range the value could "
            "take if the moment of the shot is off by its typical error (0.17 s). <b>Off-balance finish</b> is reported only if even the "
            "lower end of that bar is above every reference shot; <b>higher than usual</b> (above the upper quartile, within your recorded "
            "range) is mentioned but not called a mistake. This is a comparison with your own shots, not with an expert norm, and it has "
            "not been checked against a coach's judgement.</p>")



BASIS_CSS = {"MEASURED": "#1b7f3b", "ESTIMATE": "#a86b00", "MODEL PREDICTION": "#1f5fbf", "COACHING CONVENTION": "#7a3fb0",
             "LIMITATION": "#b3261e", "FILE NAME": "#555", "SYSTEM": "#555"}


SOURCE_WHY = {   # one line per measurement for the report (full evidence: results/diagnostics/kalman_integration_20261124)
    "angle_lead_elbow": "Kalman RTS: lower angle error on 13 of 13 clips in the accuracy test, fastest movement kept",
    "angle_front_knee": "Kalman RTS: lower angle error on 13 of 13 clips",
    "angle_back_knee": "Kalman RTS: lower angle error on 12 of 13 clips (worst clip +4 %)",
    "angle_back_elbow": "unfiltered: filtering made it worse on 4 of 13 clips (up to +18 %)",
    "hand_path": "Kalman RTS: lower position error on 11 of 13 clips; positions only - no speed is taken from it",
    "hand_speed_timing": "unfiltered: timing accuracy was the same with the filter, and the peak choice changed on one unannotated clip - kept until annotated",
    "balance_sway": "unfiltered: filtering changed sway by at most 0.009 torso lengths (no gain); the personal baseline was built from unfiltered values",
    "technique_other": "unfiltered: not evaluated with the filter",
    "shot_classifier": "unfiltered (fixed): the model keeps the preprocessing it was trained with",
}


def movement_html(R, img=True):
    """Movement trajectories section: chart + which signal each series used."""
    e = html.escape; M = R.get("movement") or {}
    if not M.get("available"):
        return "<p class='muted'>Movement trajectories not available for this clip.</p>"
    ch = (R.get("charts") or {}).get("movement"); pic = f"<img src='{_png_b64(ch)}' style='max-width:100%'>" if (img and ch) else ""
    ff = "front foot " + M["front_foot"] + (" (assumed: front foot not detected)" if M.get("front_foot_assumed") else " (detected)")
    return (pic + f"<p class='muted'>2-D image angles and hand path from one front-on camera; descriptive only - the coach does not use them. "
            f"Lead/back and front/back sides follow the {e(ff)}.</p>")


def signal_sources_html(R):
    e = html.escape; S = R.get("signal_sources") or {}; P = R.get("signal_plan") or {}
    if not S: return ""
    rows = "".join(f"<tr><td>{e(m.replace('_', ' '))}</td><td><b>{e(v)}</b></td><td class='muted'>{e(SOURCE_WHY.get(m, ''))}</td></tr>" for m, v in S.items())
    f = R.get("pose_filter") or {}
    mode = (f"Kalman {P.get('mode', '').upper()} ({'offline smoother, no time lag' if P.get('mode') == 'rts' else 'causal filter'}), q = {P.get('q')}"
            if f.get("enabled") else "Kalman filter not used for this clip")
    return (f"<p>{e(mode)}. Skeleton drawn from {e(R.get('skeleton_display', 'raw'))} landmarks. The raw landmarks are always kept.</p>"
            f"<table><tr><th align=left>Measurement</th><th align=left>Signal</th><th align=left>Why</th></tr>{rows}</table>")


def render_report(R, path, frames):
    e = html.escape; shot = R.get("shot") or {}
    rows = "".join(f'<tr><td><span class="tag" style="background:{BASIS_CSS.get(s["basis"], "#555")}">{e(s["basis"])}</span></td><td>{e(s["text"])}</td></tr>'
                   for s in R["statements"])
    probs = ""
    if shot:
        probs = "".join(f"<tr><td>{e(DISPLAY.get(c, c))}</td><td>{p:.3f}</td><td><div class='bar' style='width:{int(300 * p)}px'></div></td></tr>"
                        for c, p in zip(shot["classes"], shot["probabilities"]))
        probs = f"<table>{probs}</table><p class='muted'>Seeds: {e(json.dumps(shot.get('member_predictions', {})))}</p>"
    tk = "".join(f"<tr><td>{e(v['label'])}</td><td>{v['value']:.2f} {e(v['unit'])}</td><td>{e(v['why_kept'])}</td></tr>" for v in R.get("technique_kept", {}).values())
    td = "".join(f"<tr><td>{e(k.replace('_', ' '))}</td><td>{e(w)}</td></tr>" for k, w in R.get("technique_disabled", {}).items())
    imgs = "".join(f'<figure><img src="{_b64(im)}"><figcaption>{e(n)}</figcaption></figure>' for im, n in frames)
    ev = R.get("shot_evidence") or {}; own = ev.get("own") or {}; pub = ev.get("public") or {}
    evid = (f"<p>Own Camera 1 clips (leave-one-clip-out, classes {e(', '.join(own.get('classes', [])))}): {e(str(own.get('summary', 'not available')))}</p>"
            f"<p>Broadcast held-out test clips: {e(str(pub.get('summary', 'not available')))}</p>")
    import json as _j
    vs = R.get("voice_script", "")
    voice_btn = ('<p><button type="button" onclick="(function(){if(!window.speechSynthesis){return;}speechSynthesis.cancel();'
                 'var u=new SpeechSynthesisUtterance(' + e(_j.dumps(vs)) + ');u.rate=0.85;speechSynthesis.speak(u);})()">&#9654; Play the feedback</button> '
                 '<button type="button" onclick="window.speechSynthesis&&speechSynthesis.cancel()">Stop</button></p>') if vs else ""
    lim = "".join(f"<li>{e(x)}</li>" for x in R["limitations"]); st = "".join(f"<li>{e(k)}: {e(str(v))}</li>" for k, v in R["stages"].items())
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Batting report {e(R['clip'])}</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f6f7f9;color:#1d1d1f}} main{{max-width:980px;margin:auto;padding:16px}}
section{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:12px 0}} td{{padding:4px 8px;vertical-align:top}}
.tag{{color:#fff;border-radius:4px;padding:2px 6px;font-size:11px;white-space:nowrap}} .muted{{color:#666;font-size:13px}}
.bar{{height:12px;background:#1f5fbf;border-radius:3px}} figure{{display:inline-block;margin:4px}} img{{max-height:300px;border-radius:4px}}
figcaption{{font-size:12px;color:#555}}</style><style>{SP_CSS}{SUM_CSS}</style></head><body><main>
<h1>Batting analysis: {e(R['clip'])}</h1><p class="muted">{e(R['created'])} · model: {e(R['model'])} · Camera 1 only · AI Cricket Coaching System (final demo)</p>
<section><h2>Summary</h2>{summary_html(R)}</section>
<section><h2>Coach's feedback</h2>{coach_html(R)}{voice_btn}</section>
<section><h2>Shot classification (model prediction)</h2>{score_panel_html(R)}<h3>What is known about this model's accuracy</h3>{evid}</section>
<section><h2>Balance after the shot (measured)</h2>{balance_html(R)}</section>
<section><h2>Timing feedback (movement-timing estimate)</h2>{timing_html(R)}</section>
<section><h2>Evidence behind the feedback</h2><table>{rows}</table>
<p class="muted">MEASURED = computed from pose in this clip; ESTIMATE = detected event with known typical error; MODEL PREDICTION = classifier output;
COACHING CONVENTION = general rule of thumb, not a measurement of you; LIMITATION = what the evidence cannot support.</p></section>
<section>{capability_html(R)}</section>
<section><h2>Movement trajectories (descriptive)</h2>{movement_html(R)}</section>
<section><h2>Pose (skeleton) at key moments</h2>{imgs}<p class="muted">White = pose used; frames rejected by the identity filter are tagged "pose rejected".</p></section>
<section><h2>Technique measurements used</h2><table>{tk or '<tr><td>none available</td></tr>'}</table>
<h3>Measurements disabled in this version</h3><table>{td}</table></section>
<section><h2>Signal sources (raw or Kalman-filtered pose)</h2>{signal_sources_html(R)}</section>
<section><h2>Limitations</h2><ul>{lim}</ul><h3>Processing stages</h3><ul>{st}</ul>{perf_html(R)}</section>
</main></body></html>"""
    Path(path).write_text(doc, encoding="utf-8"); return Path(path)
