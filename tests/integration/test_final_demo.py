"""Windows tests for the final demonstration (run with run_final_tests.bat). Read-only on models and data; writes only to
results\\demo\\pc_test_<time>\\. Every test records PASS/FAIL with its evidence; nothing is hidden."""
import os, re, sys, json, time, hashlib, platform, traceback, datetime as dt
from pathlib import Path
ROOT = Path(os.environ.get("CRICKET_V2_ROOT", Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "demo" / ("pc_test_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")); OUT.mkdir(parents=True, exist_ok=True)
REC = Path(os.environ.get("CRICKET_REC", ROOT.parent / "rec" / "camera1"))
PUB = ROOT.parent / "cricketshot" / "cricketshot" / "cricketshot" / "test"
results = []
DATA = ROOT / "tests" / "data"


def _save(partial=False):
    summary = dict(when=dt.datetime.now().isoformat(timespec="seconds"), root=str(ROOT), complete=not partial,
                   passed=sum(r["status"] == "PASS" for r in results), failed=sum(r["status"] == "FAIL" for r in results), results=results)
    (OUT / "pc_test_results.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return summary


def test(name):
    def deco(fn):
        t0 = time.time()
        try:
            ev = fn(); results.append(dict(test=name, status="PASS", evidence=ev, secs=round(time.time() - t0, 1)))
        except Exception as e:
            results.append(dict(test=name, status="FAIL", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2500:], secs=round(time.time() - t0, 1)))
        print(f"[{results[-1]['status']}] {name} ({results[-1]['secs']} s)", flush=True)
        _save(partial=True)            # written after every test, so an interrupted run still leaves its evidence
        return fn
    return deco


@test("T1 environment")
def _():
    import numpy as np, cv2, mediapipe as mp, tensorflow as tf
    ev = dict(python=platform.python_version(), executable=sys.executable, numpy=np.__version__, opencv=cv2.__version__,
              mediapipe=mp.__version__, tensorflow=tf.__version__)
    try:
        import gradio; ev["gradio"] = gradio.__version__
    except Exception as e:
        ev["gradio"] = f"not available: {e}"
    assert mp.__version__ == "0.10.9" and tf.__version__.startswith("2.15"), ev
    return ev


@test("T2 model files unchanged (sha256 vs candidate.json)")
def _():
    ev = {}
    for name in ("own_domain_v2", "five_class_v1"):
        f = ROOT / "models" / "candidates" / name; meta = json.loads((f / "candidate.json").read_text(encoding="utf-8"))
        for rel, h in meta["files_sha256"].items():
            ev[f"{name}/{rel}"] = hashlib.sha256((f / rel).read_bytes()).hexdigest() == h
    assert all(ev.values()), ev
    return ev


MODELS = {}


@test("T3 load models")
def _():
    from cricket_final import shot_models
    ev = {}
    for name in ("five_class_v1", "own_domain_v2", "production"):     # each loaded separately: one failure does not hide the others
        try:
            MODELS[name] = shot_models.load(name, ROOT); ev[name] = dict(classes=getattr(MODELS[name], "classes", None),
                                                                            members=len(getattr(MODELS[name], "members", []) or []))
        except Exception as e:
            ev[name] = f"FAILED: {type(e).__name__}: {e}"
    assert all(isinstance(v, dict) for v in ev.values()), ev
    assert ev["five_class_v1"]["classes"] == ["cover", "pull", "square_cut", "straight", "defense"] and ev["five_class_v1"]["members"] == 3, ev
    return ev


@test("T4 fixed-input predictions identical to the recorded cloud outputs (all seeds, both candidates)")
def _():
    import numpy as np
    from cricket_final import shot_models
    ev = {}
    z = np.load(ROOT / "models" / "candidates" / "five_class_v1" / "parity_inputs.npz")
    for name, m in MODELS["five_class_v1"].members:
        ev[f"five_class_v1/{name}"] = float(np.abs(m.predict(z["X"], verbose=0) - z[f"P_{name}"]).max())
    C = ROOT / "models" / "compat_windows_h5" / "own_domain_v2"
    for name, l, h in MODELS["own_domain_v2"].members:
        for part, m in (("lstm", l), ("cnn_head", h)):
            c = np.load(C / name / f"{part}.check.npz"); ev[f"own_domain_v2/{name}/{part}"] = float(np.abs(m.predict(c["X"], verbose=0) - c["P"]).max())
    ev["loaded_from"] = {x["file"].split("candidates")[-1]: x["loaded_from"].split("models")[-1] for x in shot_models.LOAD_LOG}
    assert max(v for k, v in ev.items() if k != "loaded_from") < 1e-4, ev
    return ev


def run_clip(path, model):
    from cricket_final import pipeline
    out = OUT / f"{Path(path).stem}_{model}"
    R, page, frames, gif = pipeline.analyse(path, MODELS[model], out, model_label=model)
    bad = {k: v for k, v in R["stages"].items() if v != "ok"}
    shot = R.get("shot") or {}
    return dict(stages_failed=bad, shot=shot.get("shot"), score=round(max(shot.get("probabilities") or [0]), 3), uncertain=shot.get("uncertain"),
                members=shot.get("member_predictions"), report=str(page), report_bytes=(Path(page).stat().st_size if page else 0),
                gif=bool(gif), n_frames=len(frames), statements=[f"[{s['basis']}] {s['text']}" for s in R["statements"]],
                pose=R.get("pose"), timing_ms=(R.get("timing") or {}).get("events_ms"))


for clip in ("pull1.mp4", "cover3.mp4", "squarecut4.MOV"):
    for model in ("five_class_v1", "own_domain_v2"):
        @test(f"T5 end-to-end {clip} with {model}")
        def _(clip=clip, model=model):
            ev = run_clip(REC / clip, model)
            assert not ev["stages_failed"] and ev["report_bytes"] > 10000, ev
            return ev

for clip in ("straight/straight_0001.avi", "defense/defense_0001.avi"):
    @test(f"T6 public test clip {clip} with five_class_v1")
    def _(clip=clip):
        ev = run_clip(PUB / clip, "five_class_v1")
        assert not {k: v for k, v in ev["stages_failed"].items() if k not in ("technique",)}, ev
        return ev


@test("T7 Gradio interface builds and serves a page; Video Analysis returns every result")
def _():
    import urllib.request
    from cricket_final import gradio_app
    demo = gradio_app.build(); demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7861, prevent_thread_lock=True, inbrowser=False, share=False)
    try:
        html = urllib.request.urlopen("http://127.0.0.1:7861/", timeout=30).read().decode("utf-8", "ignore")
        ok = "gradio" in html.lower()
        outs = list(gradio_app.run(str(REC / "pull1.mp4"), gradio_app.available_models()[0], False))
    finally:
        demo.close()
    statuses = [o[0] for o in outs]; last = outs[-1]
    assert len(last) == gradio_app.N_OUT, len(last)
    summary, panel, coach, bal, balnote, tim, timinfo, evid, gallery, gif, rep, movement, spoken = last[1:]
    ev = dict(page_ok=ok, report=rep, status_updates=len(statuses), statuses=sorted(set(x.split(" (")[0] for x in statuses))[:8],
              final_status=statuses[-1], coach=coach[:400], balance_graph=bal.get("value") if isinstance(bal, dict) else bal,
              timing_graph=tim.get("value") if isinstance(tim, dict) else tim, panel_text_has_percent="%" in re.sub(r"<[^>]+>", "", panel))
    assert ok and rep and Path(rep).exists() and "Analysis finished" in statuses[-1] and not ev["panel_text_has_percent"], ev
    assert ev["timing_graph"] and Path(ev["timing_graph"]).exists() and ev["balance_graph"] and Path(ev["balance_graph"]).exists(), ev
    assert "Early / late: not assessed" in timinfo and "Observation:" in coach and "Coaching cue:" in coach, ev
    return ev


@test("T8 voice (Windows speech engine available; nothing is spoken)")
def _():
    import shutil
    from cricket_v2.voice import windows_command
    ps = shutil.which("powershell"); assert ps, "powershell not found"
    return dict(powershell=ps, command_preview=" ".join(windows_command("test"))[:120])


@test("T9 upload check: phone HEVC clip and H.264 clip are received and decoded")
def _():
    from cricket_final import gradio_app
    ev = {}
    for clip in ("pull1.mp4", "cover1.mp4"):
        msg, prev = gradio_app.check_video(str(REC / clip)); ev[clip] = msg[:160]
        assert msg.startswith("**Video received") and prev is not None, ev
    return ev


@test("T10 coach feedback: Observation-Mistake-Why-Correction-Cue, honesty rules, no numbers spoken, spoken wording matches the assessment")
def _():
    from cricket_final import pipeline
    ev = {}
    for clip, expect in (("cover1.mp4", "fault_found"), ("pull1.mp4", "no_measurable_fault")):
        R, page, frames, gif = pipeline.analyse(REC / clip, MODELS["five_class_v1"], OUT / f"coach_{Path(clip).stem}", model_label="five_class_v1")
        C = R["coach"]; labels = [l for l, _ in C["sections"]]
        if C["status"] == "fault_found":
            assert labels == ["Observation", "Mistake", "Why it matters", "Correction", "Coaching cue"], labels
        else:
            assert labels == ["Observation", "Mistake", "General coaching point (not measured)", "Coaching cue"], labels
        # 24 Nov 2026: the spoken script is worded naturally and varies (coach_phrasing); it must follow the same assessment
        from cricket_final import coach_phrasing as cp
        bal = C["spoken_facts"]["balance"]
        assert (bal == "off_balance") == (C["status"] == "fault_found"), (bal, C["status"])
        if C["status"] == "fault_found":
            assert any(f in C["spoken"] for f in cp.FIX[C["spoken_facts"]["key"]]), ("no correction for the detected fault", C["spoken"])
        else:
            assert not any(f in C["spoken"] for k in cp.FIX for f in cp.FIX[k]), ("correction spoken without a fault", C["spoken"])
        banned = ("knee angle", "knee bend", "stride length", "stride duration", "shoulder tilt", "stance width", "head position", "probability", "%",
                  "good timing", "bad timing", "well timed", "mistimed", "torso length")
        assert not any(b in C["spoken"].lower() for b in banned), C["spoken"]
        assert not re.search(r"(?<!whether )you were (too )?(early|late)", C["spoken"].lower()), ("timing judgement", C["spoken"])
        assert not re.search(r"\d", C["spoken"]), ("numbers read aloud", C["spoken"])
        ev[clip] = dict(status=C["status"], expected=expect, labels=labels, spoken=C["spoken"][:600])
    assert all(v["status"] == v["expected"] for v in ev.values()), ev
    return ev


@test("T11 skeleton GIF: one colour palette for all frames, white skeleton visible in every frame with pose")
def _():
    import numpy as np
    from PIL import Image, ImageSequence
    gif = OUT / "coach_pull1" / "pull1_skeleton.gif"
    im = Image.open(gif); pals, white = set(), []
    for f in ImageSequence.Iterator(im):
        if f.getpalette(): pals.add(bytes(f.getpalette()))          # frames without a local table use the global palette
        a = np.asarray(f.convert("RGB")); white.append(int(np.all(a >= 250, axis=2).sum()))
    assert len(pals) == 1 and min(white) > 50, dict(palettes=len(pals), min_white=min(white))
    return dict(frames=len(white), palettes=len(pals), white_pixels_min=min(white), white_pixels_median=int(np.median(white)),
                bytes=gif.stat().st_size)


@test("T12 voice replay: Windows speech engine renders the coach's feedback at the slower rate (to a WAV file, nothing is played)")
def _():
    import subprocess
    from cricket_final import voice_coach
    from cricket_v2.voice import _ps_quote
    text = "This is a voice test. Next ball, remember: hit it, then hold your finish."
    wav = OUT / "voice_test.wav"
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.Rate = {voice_coach.RATE}; $s.SetOutputToWaveFile({_ps_quote(str(wav))}); $s.Speak({_ps_quote(text)}); $s.Dispose()")
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and wav.exists() and wav.stat().st_size > 20000, dict(rc=r.returncode, err=r.stderr[-300:])
    return dict(rate=voice_coach.RATE, wav_bytes=wav.stat().st_size, seconds_approx=round((wav.stat().st_size - 44) / 32000, 1))


@test("T13 graphs, timing feedback and report sections (cover1 = off-balance finish, pull1 = no measurable fault)")
def _():
    ev = {}
    for clip in ("cover1", "pull1"):
        d = OUT / f"coach_{clip}"; R = json.loads((d / f"{clip}_result.json").read_text(encoding="utf-8"))
        page = (d / f"{clip}_report.html").read_text(encoding="utf-8")
        ch = R.get("charts") or {}
        need = ["Summary", "Coach's feedback", "Shot classification (model prediction)", "Balance after the shot (measured)",
                "Timing feedback (movement-timing estimate)", "Early / late: not assessed", "Evidence behind the feedback", "Limitations",
                "not the same as, the moment the bat met the ball", "How this is judged"]
        missing = [x for x in need if x not in page]
        tf = R["coach"]["timing"]
        claims = [x["text"] for x in R["statements"] if "contact" in x["text"].lower() and "not" not in x["text"].lower()]
        ev[clip] = dict(charts={k: Path(v).stat().st_size for k, v in ch.items()}, png_in_report=page.count("data:image/png"),
                        missing_sections=missing, indicator=tf["indicator"], early_late=tf["early_late"], contact_claims=claims)
        assert set(ch) == {"timing", "balance", "movement"} and min(ev[clip]["charts"].values()) > 5000, ev   # movement: 24 Nov 2026
        assert not missing and ev[clip]["png_in_report"] >= 2 and tf["early_late"] == "not assessed" and not claims, ev
    return ev


@test("T14 Quick Capture conversion: browser WebM recording -> constant-frame-rate clip; too-short recording rejected")
def _():
    import cv2
    from cricket_final import quick_capture
    src = DATA / "webcam_test_recording.webm"
    out, info = quick_capture.prepare(src, OUT / "qc_convert")
    cap = cv2.VideoCapture(str(out)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS); ok, fr = cap.read(); cap.release()
    ev = dict(info=info, read_back=dict(frames=n, fps=fps, first_frame_ok=bool(ok)))
    assert ok and 25 <= fps <= 31 and 2.0 <= info["kept_seconds"] <= 8.05 and n >= 60, ev
    short = OUT / "qc_convert" / "short.avi"; c = cv2.VideoCapture(str(src)); wr = None
    for i in range(20):
        ok, f = c.read()
        if not ok: break
        if wr is None: wr = cv2.VideoWriter(str(short), cv2.VideoWriter_fourcc(*"MJPG"), 30, (f.shape[1], f.shape[0]))
        wr.write(f)
    c.release(); wr.release()
    try:
        quick_capture.prepare(short, OUT / "qc_convert"); ev["short_rejected"] = False
    except quick_capture.CaptureError as e:
        ev["short_rejected"] = str(e)
    assert ev["short_rejected"], ev
    return ev


@test("T15 Quick Capture end to end (recorded browser WebM -> analysis, graphs, coach, report; balance assessment off)")
def _():
    from cricket_final import gradio_app
    outs = list(gradio_app.run_capture(str(DATA / "webcam_test_recording.webm"), gradio_app.available_models()[0], False))
    last = outs[-1]; status = last[0]; rep = last[11]; coach = last[3]
    R = json.loads(next(Path(rep).parent.glob("*_result.json")).read_text(encoding="utf-8")) if rep else {}
    ev = dict(status=status, report=rep, coach=coach[:500], source=R.get("source"), stages=R.get("stages"),
              balance_assessed=(R.get("coach") or {}).get("balance_assessed"), shot=(R.get("shot") or {}).get("shot"),
              notes=[x["text"] for x in R.get("statements", []) if x["basis"] == "LIMITATION"][:4], pose=R.get("pose"))
    assert "Analysis finished" in status and rep and Path(rep).exists(), ev
    assert R["source"] == "quick_capture" and ev["balance_assessed"] is False and "not live coaching" in " ".join(ev["notes"]), ev
    assert all(v == "ok" for v in R["stages"].values()), ev
    return ev


@test("T16 webcam component hands the recording over without ffmpeg (same file path back)")
def _():
    import gradio as gr
    from gradio.data_classes import FileData
    from gradio.components.video import VideoData
    from cricket_final import gradio_app
    comp = gradio_app._webcam_component(gr, sources=["webcam"], format=None, mirror_webcam=False, include_audio=False, render=False)
    src = str(DATA / "webcam_test_recording.webm")
    got = comp.preprocess(VideoData(video=FileData(path=src)))
    ev = dict(block_name=comp.get_block_name(), returned=got)
    assert ev["block_name"] == "video" and Path(got) == Path(src), ev
    return ev


@test("T17 optimised video processing: single decoding pass gives identical pose, camera motion, prediction, timing and balance")
def _():
    import numpy as np
    from cricket_final import video_pass, pipeline
    from cricket_v2 import video_analysis as va
    ev = {}
    for clip in ("cover3.mp4", "pull2.mp4"):
        A = va.analyse_camera1(REC / clip); B = video_pass.analyse_video(REC / clip)
        same_pose = bool(np.array_equal(np.isnan(A["pose_full"]), np.isnan(B["pose_full"])) and np.nanmax(np.abs(A["pose_full"] - B["pose_full"])) == 0)
        cam = max((0.0 if (x is None and y is None) else float(np.abs(np.asarray(x, float) - np.asarray(y, float)).max())) for x, y in zip(A["cam"], B["cam"]))
        runs = {}
        for fast in (False, True):
            R, page, frames, gif = pipeline.analyse(REC / clip, MODELS["five_class_v1"], OUT / f"opt_{Path(clip).stem}_{fast}", model_label="five_class_v1", fast=fast)
            runs[fast] = R
        a, b = runs[False], runs[True]
        ev[clip] = dict(same_pose=same_pose, camera_motion_max_diff=cam, same_scores=a["shot"]["probabilities"] == b["shot"]["probabilities"],
                        same_timing=all(a["timing"][k] == b["timing"][k] for k in ("stride_init", "stride_complete", "downswing_onset", "peak_hand_speed")),
                        same_balance=(a.get("balance") or {}).get("value") == (b.get("balance") or {}).get("value"),
                        same_coach=(a["coach"]["status"], a["coach"]["sections"]) == (b["coach"]["status"], b["coach"]["sections"]),
                        seconds_before=a["perf"].get("total_before_report"), seconds_after=b["perf"].get("total_before_report"),
                        perf_after=b["perf"], decode_detail_after=b.get("perf_pose_detail"))
        assert same_pose and cam == 0 and all(v for k, v in ev[clip].items() if k.startswith("same_")), ev
    return ev


@test("T18 balance: clip left out of its own baseline (leave-one-out), minimum reference size, footage rule")
def _():
    from cricket_final import balance
    from cricket_v2.safe_io import V2_ROOT
    B = balance.load_baseline(V2_ROOT); ev = {}
    for clip in ("cover1", "pull1"):
        R = json.loads((OUT / f"coach_{clip}" / f"{clip}_result.json").read_text(encoding="utf-8")); b = R["balance"]
        ev[clip] = dict(status=b["status"], excluded=b.get("excluded"), n_ref=b.get("n_ref"), reference=b.get("reference_clips"),
                        lower=b.get("lower"), ref_max=b.get("max"))
        assert b.get("excluded") == [clip] and clip not in (b.get("reference_clips") or []) and b["n_ref"] >= balance.N_MIN_REF, ev
    assert ev["cover1"]["status"] == "off_balance" and ev["pull1"]["status"] == "within_usual", ev
    small = dict(B, clips=B["clips"][:5]); r = balance.compare(0.6, 0.01, small, clip_sha="x", clip_name="new")
    ev["too_small_reference"] = r["status"]; assert r["status"] == "cannot_assess", r
    r = balance.compare(0.6, 0.01, B, clip_sha="x", clip_name="new", footage_is_camera1=False); ev["other_footage"] = r["status"]
    assert r["status"] == "cannot_assess", r
    r = balance.compare(0.3, 0.2, B, clip_sha="x", clip_name="new"); ev["unstable_value"] = r["status"]; assert r["status"] == "cannot_assess", r
    return ev


@test("T19 timing: real frame timestamps, frame-rate consistency and variable-frame-rate resampling")
def _():
    import numpy as np
    from cricket_final import video_pass, pipeline, timing_v3
    from cricket_v2 import timing_events as te
    A = video_pass.analyse_video(REC / "pull1.mp4", keep_display=False); pc, _ = pipeline.clean_pose(A)
    W, H, fps = A["W"], A["H"], A["fps"]
    r = timing_v3.compute(pc, W, H, fps, frame_ms=A["frame_ms"]); ref = te.compute_timing_events(pc, W, H, fps)
    ev = dict(uniform=timing_v3.is_uniform(A["frame_ms"], fps), method=r["method"], peak_frame=r["frames"]["peak_hand_speed"], detector_peak=ref["peak_hand_speed"])
    assert ev["uniform"] and r["frames"]["peak_hand_speed"] == ref["peak_hand_speed"], ev
    half = te.compute_timing_events(pc[::2], W, H, fps / 2)
    ev["peak_60fps_ms"] = round(ref["peak_hand_speed"] * 1000 / fps, 1); ev["peak_30fps_ms"] = round(half["peak_hand_speed"] * 2000 / fps, 1)
    assert abs(ev["peak_60fps_ms"] - ev["peak_30fps_ms"]) <= 50, ev
    t = np.arange(len(pc)) * 1000 / fps; keep = np.sort(np.random.default_rng(1).choice(len(pc), int(0.85 * len(pc)), replace=False))
    naive = te.compute_timing_events(pc[keep], W, H, fps)["peak_hand_speed"] * 1000 / fps
    rs = timing_v3.compute(pc[keep], W, H, fps, frame_ms=t[keep])["events_ms"]["peak_hand_speed"]
    ev["vfr_naive_error_ms"] = round(naive - ev["peak_60fps_ms"], 1); ev["vfr_resampled_error_ms"] = round(rs - ev["peak_60fps_ms"], 1)
    assert abs(ev["vfr_resampled_error_ms"]) <= 50 and abs(ev["vfr_resampled_error_ms"]) < abs(ev["vfr_naive_error_ms"]), ev
    return ev


@test("T20 missing pose: a clip with no person is handled without a crash and nothing is invented")
def _():
    import numpy as np, cv2
    from cricket_final import pipeline
    p = OUT / "no_person.avi"; wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(45): wr.write(np.full((240, 320, 3), 40 + i, np.uint8))
    wr.release()
    R, page, frames, gif = pipeline.analyse(p, MODELS["five_class_v1"], OUT / "no_person", model_label="five_class_v1")
    ev = dict(stages=R["stages"], shot=R.get("shot"), coach=(R.get("coach") or {}).get("status"), balance=(R.get("balance") or {}).get("status"),
              statements=[s["text"] for s in R["statements"]][:4], report=bool(page))
    assert not R.get("shot") and ev["coach"] == "insufficient_evidence" and ev["balance"] == "cannot_assess", ev
    return ev


@test("T21 uncertainty and abstention: uncertain shot gives no shot-specific advice; uncertain + fault uses general wording")
def _():
    from cricket_final import coach
    base = dict(shot=dict(shot="pull", classes=["cover", "pull", "square_cut", "straight", "defense"], probabilities=[0.38, 0.42, 0.1, 0.05, 0.05],
                          uncertain=True), shot_evidence=dict(tested_on_own_camera=True), timing=dict(events_ms={}, uncertainty={}))
    C1 = coach.assess(dict(base, balance=dict(status="within_usual", value=0.2, sensitivity=0.02, n_ref=10, reasons=[], lower=0.18, upper=0.22,
                                              median=0.2, p75=0.26, max=0.31, n_below_lower=3, excluded=[])))
    from cricket_final import balance
    from cricket_v2.safe_io import V2_ROOT
    Bfull = balance.load_baseline(V2_ROOT)                     # the real comparison with a too-small reference (5 clips)
    C0 = coach.assess(dict(base, balance=balance.compare(0.6, 0.01, dict(Bfull, clips=Bfull["clips"][:5]), clip_sha="x", clip_name="new")))
    assert C0["status"] == "insufficient_evidence" and not re.search(r"\d", C0["spoken"]), C0
    C2 = coach.assess(dict(base, balance=dict(status="off_balance", value=0.6, sensitivity=0.02, n_ref=10, reasons=[], lower=0.58, upper=0.62,
                                              median=0.2, p75=0.26, max=0.31, n_below_lower=10, excluded=[])))
    ev = dict(shot_line=C1["shot_line"], general_point=C1["sections"][2][1], fault_status=C2["status"], fault_why=C2["sections"][2][1])
    assert "not sure" in C1["shot_line"] and C1["sections"][2][1] == coach.FOCUS[None][0], ev
    assert C2["status"] == "fault_found" and C2["sections"][2][1] == coach.SWAY[None][0], ev
    return ev


@test("T22 session analytics: prediction distribution (pie), uncertainty, tracking failures, balance and timing summary")
def _():
    from cricket_final import session
    rs = [json.loads((OUT / f"coach_{c}" / f"{c}_result.json").read_text(encoding="utf-8")) for c in ("cover1", "pull1")]
    rs.append(json.loads(next((OUT / "no_person").glob("*_result.json")).read_text(encoding="utf-8")))
    S = session.summarise(rs); pie = session.distribution_pie(S, OUT / "session_pie.png"); h = session.session_html(S)
    ev = dict(n=S["n"], predicted=S["n_predicted"], tracking_failed=S["n_tracking_failed"], dist={k: v["total"] for k, v in S["distribution"].items()},
              balance=S["balance"], pie=str(pie), pie_bytes=pie.stat().st_size if pie else 0)
    assert S["n"] == 3 and S["n_predicted"] == 2 and S["n_tracking_failed"] == 1 and pie and "MODEL PREDICTIONS" in h and "trend" in h, ev
    return ev


@test("T23 interface: three tabs build; Session Analytics summarises the clips analysed in this window")
def _():
    from cricket_final import gradio_app
    demo = gradio_app.build()
    cfg = demo.get_config_file(); tabs = [c.get("props", {}).get("label") for c in cfg["components"] if c.get("type") == "tabitem"]
    status, html_, pie = gradio_app.summarise_history()
    ev = dict(tabs=tabs, history=len(gradio_app.HISTORY), status=status[:120], pie=pie)
    assert {"Video Analysis", "Quick Capture (webcam)", "Session Analytics"} <= set(tabs) and gradio_app.HISTORY and pie, ev
    return ev


summary = _save(partial=False)
print(f"\n{summary['passed']} passed, {summary['failed']} failed. Results: {OUT / 'pc_test_results.json'}")
