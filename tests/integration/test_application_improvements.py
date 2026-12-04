"""Tests for the 24 Nov 2026 application improvements (varied coaching voice, optional Kalman filter, restyled graphs).
Read-only on models and data; writes only to results\\demo\\app_improve_test_<time>\\. Run with run_final_tests.bat
(after test_final_demo.py) or on its own. Every test records PASS/FAIL with its evidence; nothing is hidden."""
import os, re, sys, json, time, copy, platform, traceback, itertools, datetime as dt
from pathlib import Path
ROOT = Path(os.environ.get("CRICKET_V2_ROOT", Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "demo" / ("app_improve_test_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")); OUT.mkdir(parents=True, exist_ok=True)
REC = Path(os.environ.get("CRICKET_REC", ROOT.parent / "rec" / "camera1"))
BEFORE = ROOT / "backups" / "application_improvements_20261124_before" / "src"      # code as it was before these changes
results = []


def _save(partial=False):
    summary = dict(when=dt.datetime.now().isoformat(timespec="seconds"), root=str(ROOT), python=platform.python_version(), complete=not partial,
                   passed=sum(r["status"] == "PASS" for r in results), failed=sum(r["status"] == "FAIL" for r in results), results=results)
    (OUT / "app_improve_test_results.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return summary


def test(name):
    def deco(fn):
        t0 = time.time()
        try:
            ev = fn(); results.append(dict(test=name, status="PASS", evidence=ev, secs=round(time.time() - t0, 1)))
        except Exception as e:
            results.append(dict(test=name, status="FAIL", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2500:], secs=round(time.time() - t0, 1)))
        print(f"[{results[-1]['status']}] {name} ({results[-1]['secs']} s)", flush=True)
        _save(partial=True)
        return fn
    return deco


SHOTS = ["cover", "pull", "square_cut", "straight", "defense"]
NAMES = {"cover": "cover drive", "pull": "pull shot", "square_cut": "square cut", "straight": "straight drive", "defense": "defensive shot"}


def fake_R(shot_key, uncertain, bstat, peak=True, tested=True, reduced=False):
    """Synthetic analysis result with exactly the fields coach.assess reads."""
    import numpy as np
    probs = [0.05] * 5
    if shot_key:
        i = SHOTS.index(shot_key); probs[i] = 0.45 if uncertain else 0.9; probs[(i + 1) % 5] = 0.35 if uncertain else 0.02
    B = dict(status=bstat, value=0.3, sensitivity=0.05, reasons=[] if bstat != "cannot_assess" else ["the measurement depends too much on the exact moment of the shot"])
    if bstat in ("off_balance", "higher_than_usual", "within_usual"):
        B.update(lower=0.25, upper=0.35, n_ref=9, median=0.2, p75=0.27, max=0.32, n_below_lower=9, excluded=[], reference_values=[0.1] * 9)
    R = dict(shot=(dict(shot=shot_key, probabilities=probs, classes=SHOTS, uncertain=uncertain) if shot_key else None),
             shot_evidence=dict(tested_on_own_camera=tested), balance=B,
             timing=dict(events_ms=dict(peak_hand_speed=1500.0 if peak else None), uncertainty=dict(peak_hand_speed=dict(mae_ms=167, within=4), n_clips=7),
                         peak_quality=dict(level="reduced" if reduced else "ok", warnings=["x"] if reduced else [])))
    return R


# ------------------------------------------------------------------------------------------------ voice / coaching wording
@test("A1 wording never contradicts the assessment (every fact combination x 40 draws)")
def _():
    from cricket_final import coach_phrasing as cp
    n = 0; states = ["confident", "untested", "uncertain_alt", "uncertain", "none"]
    for state, key, bal, tim in itertools.product(states, SHOTS + [None], ["off_balance", "higher_than_usual", "within_usual", "cannot_assess"],
                                                  ["found", "found_reduced", "not_found"]):
        if state != "confident" and key is not None: continue          # coach.assess gives shot-specific advice only for a confident call
        ph = cp.Phraser(seed=n)
        for _ in range(40):
            r = cp.compose(dict(shot_state=state, name="pull shot", alt="cover drive", key=key, balance=bal,
                                reasons=["the balance baseline comes from your front-on Camera 1 set-up"], timing=tim), ph)
            sc = r["script"]; low = sc.lower(); n += 1
            assert not re.search(r"\d", sc), sc
            assert not any(w in low for w in cp.FORBIDDEN[bal]), (bal, sc)
            assert not re.search(r"(?<!whether )you were (too )?(early|late)", low), sc
            fixes = [f for k in cp.FIX for f in cp.FIX[k] if f in sc]
            if bal == "off_balance":
                assert fixes and all(f in cp.FIX[key] for f in fixes), ("correction must be the one for this shot / fault", sc)
                assert any(w in sc for w in cp.WHY[key]), sc
            else:
                assert not fixes, ("a balance correction was spoken without a detected fault", sc)
                assert any(f in sc for f in cp.FOCUS[key]) and ("not measured" in low or "not something i measured" in low or "not from this clip" in low), sc
            if key is None:          # no shot-specific advice for an unsure call
                assert not any(f in sc for k in SHOTS for f in cp.FIX[k] + cp.FOCUS[k] + cp.WHY[k]), sc
    return dict(scripts_checked=n)


@test("A1b every phrase in every bank is free of banned wording and digits (exhaustive, not random)")
def _():
    from cricket_final import coach_phrasing as cp
    bad, n = [], 0
    def walk(o, path):
        nonlocal n
        if isinstance(o, str):
            n += 1; low = o.lower()
            bad.extend(f"{path}: '{b}' in {o!r}" for b in cp.BANNED if b in low)
            if re.search(r"\d", o): bad.append(f"{path}: digit in {o!r}")
        elif isinstance(o, dict):
            for k, v in o.items(): walk(v, f"{path}[{k}]")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o): walk(v, f"{path}[{i}]")
    for name in ("SHOT", "OPEN", "ISSUE", "LIMIT_SHORT", "WHY", "FIX", "GEN_LEAD", "FOCUS", "CUE_LEAD", "CUE", "CLOSE", "TIMING"):
        walk(getattr(cp, name), name)
    assert not bad, bad
    return dict(phrases_checked=n)


@test("A2 coach.assess: same clip -> identical assessment and written sections, varied spoken wording")
def _():
    from cricket_final import coach, coach_phrasing as cp
    ev = {}
    for shot, unc, bal in (("cover", False, "off_balance"), ("pull", False, "within_usual"), ("square_cut", False, "higher_than_usual"),
                           ("cover", False, "cannot_assess"), ("pull", True, "off_balance"), (None, True, "cannot_assess")):
        R = fake_R(shot, unc, bal); ph = cp.Phraser(seed=7)
        Cs = [coach.assess(R, phraser=ph) for _ in range(6)]
        same = all((c["status"], c["sections"], c["section_basis"], c["shot_line"]) == (Cs[0]["status"], Cs[0]["sections"], Cs[0]["section_basis"], Cs[0]["shot_line"]) for c in Cs)
        distinct = len({c["spoken"] for c in Cs}); consecutive_repeat = any(Cs[i]["spoken"] == Cs[i + 1]["spoken"] for i in range(5))
        ev[f"{shot}/{'unsure' if unc else 'sure'}/{bal}"] = dict(status=Cs[0]["status"], same_assessment=same, distinct_scripts_of_6=distinct,
                                                               consecutive_repeat=consecutive_repeat, spoken_balance=Cs[0]["spoken_facts"]["balance"],
                                                               spoken_key=Cs[0]["spoken_facts"]["key"], example=Cs[0]["spoken"])
        assert same and distinct >= 4 and not consecutive_repeat, ev
        if unc or not shot: assert Cs[0]["spoken_facts"]["key"] is None, ev
        assert (Cs[0]["spoken_facts"]["balance"] == "off_balance") == (Cs[0]["status"] == "fault_found"), ev
    return ev


@test("A3 written coach sections unchanged against the code before 24 Nov (if the backup is present)")
def _():
    import importlib.util
    f = BEFORE / "cricket_final" / "coach.py"
    if not f.exists():
        return dict(skipped=f"no backup at {f}")
    spec = importlib.util.spec_from_file_location("coach_before", f); old = importlib.util.module_from_spec(spec)
    sys.modules["coach_before"] = old; spec.loader.exec_module(old)
    from cricket_final import coach
    ev = {}
    for shot, unc, bal, tested, peak, red in itertools.product(SHOTS + [None], (False, True), ("off_balance", "higher_than_usual", "within_usual", "cannot_assess"),
                                                            (True, False), (True, False), (False, True)):
        R = fake_R(shot, unc, bal, peak=peak, tested=tested, reduced=red)
        a, b = old.assess(copy.deepcopy(R)), coach.assess(copy.deepcopy(R))
        k = f"{shot}/{unc}/{bal}/{tested}/{peak}/{red}"
        ok = all(a[x] == b[x] for x in ("status", "shot_line", "sections", "section_basis", "evidence", "mistake"))
        ev[k] = ok
        assert ok, (k, a["sections"], b["sections"])
    return dict(cases=len(ev), all_identical=all(ev.values()))


@test("A4 voice: the script goes to the Windows speech engine unchanged (nothing is spoken by this test)")
def _():
    from cricket_final import coach, voice_coach
    from cricket_v2.voice import windows_command
    C = coach.assess(fake_R("cover", False, "off_balance"))
    cmd = windows_command(C["spoken"], rate=voice_coach.RATE)
    ok = C["spoken"].replace("'", "''") in cmd[-1]
    assert ok and cmd[0] == "powershell" and voice_coach.RATE == -2, cmd
    return dict(rate=voice_coach.RATE, words=len(C["spoken"].split()), script=C["spoken"])


# ------------------------------------------------------------------------------------------------ Kalman filter
@test("A5 Kalman module: a bare KalmanConfig is off, raw pose untouched, gaps kept, less noise on a known signal, RTS has no lag")
def _():
    import numpy as np
    from cricket_final import pose_filter as pfm
    rng = np.random.default_rng(0); T, fps, W, H = 240, 60.0, 1000, 1000
    t = np.arange(T) / fps
    truth = np.zeros((T, 33, 3), np.float32) + 0.5
    truth[:, 11, 1] = truth[:, 12, 1] = 0.3; truth[:, 23, 1] = truth[:, 24, 1] = 0.5          # torso 0.2 of the image
    truth[:, 16, 0] = 0.5 + 0.1 * np.exp(-((t - 2.0) / 0.12) ** 2)                            # fast wrist movement peaking at 2.0 s
    truth[:, 15, 0] = 0.45 + 0.03 * np.sin(2 * np.pi * 1.0 * t)
    noisy = truth + rng.normal(0, 0.003, truth.shape).astype(np.float32); noisy[100:103] = np.nan
    keep = noisy.copy()
    off, info_off = pfm.smooth_pose(noisy, fps, W, H)
    assert off is noisy and info_off["enabled"] is False
    rts, info = pfm.smooth_pose(noisy, fps, W, H, pfm.KalmanConfig(enabled=True, mode="rts"))
    fwd, _ = pfm.smooth_pose(noisy, fps, W, H, pfm.KalmanConfig(enabled=True, mode="forward"))
    assert np.array_equal(np.isnan(keep), np.isnan(noisy)) and np.nanmax(np.abs(keep - noisy)) == 0, "input array was modified"
    assert np.array_equal(np.isnan(rts), np.isnan(noisy)), "missing frames must stay missing"
    others = [l for l in range(33) if l not in pfm.BODY_JOINTS]
    assert np.nanmax(np.abs(rts[:, others] - noisy[:, others])) == 0 and np.nanmax(np.abs(rts[:, :, 2] - noisy[:, :, 2])) == 0
    err = lambda p: float(np.sqrt(np.nanmean((p[:, list(pfm.BODY_JOINTS), :2] - truth[:, list(pfm.BODY_JOINTS), :2]) ** 2)))
    sp = lambda p: np.abs(np.gradient(p[:, 16, 0])) * fps
    pk_true = int(np.argmax(sp(truth))); pk_rts = int(np.nanargmax(sp(rts))); pk_fwd = int(np.nanargmax(sp(fwd)))
    ev = dict(rmse_raw=err(noisy), rmse_rts=err(rts), rmse_forward=err(fwd), peak_speed_frame_true=pk_true, rts=pk_rts, forward=pk_fwd,
              forward_lag_ms=round((pk_fwd - pk_true) * 1000 / fps, 1), rts_lag_ms=round((pk_rts - pk_true) * 1000 / fps, 1))
    assert ev["rmse_rts"] < ev["rmse_raw"] and ev["rmse_forward"] < ev["rmse_raw"], ev
    assert abs(pk_rts - pk_true) <= 2, ev
    return ev


class _Spy:
    """Wraps a shot model and records the pose array the pipeline hands to it."""
    def __init__(self, m): self.m = m; self.meta = getattr(m, "meta", {}); self.seen = None
    def predict_video(self, video, pf, *a, **k):
        import numpy as np
        self.seen = np.array(pf, copy=True); return self.m.predict_video(video, pf, *a, **k)


@test("A6 default signal plan vs all-raw (pull1): classifier input, timing and balance identical; trajectories planned; skeleton raw")
def _():
    import numpy as np
    from cricket_final import shot_models, pipeline, pose_filter as pfm
    m = shot_models.load("five_class_v1", ROOT); runs = {}; seen = {}
    for name, plan in (("default", None), ("all_raw", pfm.all_raw())):
        spy = _Spy(m)
        R, page, frames, gif = pipeline.analyse(REC / "pull1.mp4", spy, OUT / f"plan_{name}", model_label="five_class_v1", signal_plan=plan)
        runs[name] = R; seen[name] = spy.seen
    a, b = runs["default"], runs["all_raw"]
    ev = dict(stages_default={k: v for k, v in a["stages"].items() if v != "ok"}, stages_raw={k: v for k, v in b["stages"].items() if v != "ok"},
              plan=a["signal_plan"], sources=a["signal_sources"], filter_used=a["pose_filter"].get("enabled"), filter_used_all_raw=b["pose_filter"].get("enabled"),
              classifier_input_identical=bool(np.array_equal(seen["default"], seen["all_raw"], equal_nan=True)),
              same_scores=a["shot"]["probabilities"] == b["shot"]["probabilities"],
              same_timing=a["timing"]["events_ms"] == b["timing"]["events_ms"] and a["timing"]["hand_speed"] == b["timing"]["hand_speed"],
              same_balance=(a["balance"]["status"], a["balance"].get("value"), a["balance"].get("sensitivity")) == (b["balance"]["status"], b["balance"].get("value"), b["balance"].get("sensitivity")),
              same_technique=a["technique_kept"] == b["technique_kept"], same_coach=(a["coach"]["status"], a["coach"]["sections"]) == (b["coach"]["status"], b["coach"]["sections"]),
              movement_sources={k: v["source"] for k, v in a["movement"].items() if isinstance(v, dict) and "source" in v},
              movement_sources_all_raw={k: v["source"] for k, v in b["movement"].items() if isinstance(v, dict) and "source" in v},
              skeleton=(a["skeleton_display"], b["skeleton_display"]), charts=sorted(a["charts"]))
    assert not ev["stages_default"] and not ev["stages_raw"], ev
    assert ev["filter_used"] is True and ev["filter_used_all_raw"] is False, ev
    assert ev["classifier_input_identical"] and ev["same_scores"] and ev["same_timing"] and ev["same_balance"] and ev["same_technique"] and ev["same_coach"], ev
    assert ev["movement_sources"] == {k: pfm.DEFAULT_SOURCES[k] for k in ev["movement_sources"]}, ev
    assert set(ev["movement_sources_all_raw"].values()) == {"raw"} and ev["skeleton"] == ("raw", "raw") and "movement" in ev["charts"], ev
    # the raw series is kept next to every filtered series, and differs from it
    M = a["movement"]; diff = {k: float(np.nanmax(np.abs(np.array(M[k]["values"], float) - np.array(M[k]["raw"], float))))
                               for k in M if isinstance(M.get(k), dict) and M[k].get("source") == "filtered" and "values" in M[k]}
    ev["max_change_filtered_vs_raw_deg"] = diff
    assert diff and all(v > 0 for v in diff.values()), ev
    return ev


@test("A6b skeleton display: filtered only when selected, measurements and classifier unchanged by that choice")
def _():
    import numpy as np
    from cricket_final import shot_models, pipeline
    m = shot_models.load("five_class_v1", ROOT); spy = _Spy(m)
    R, page, frames, gif = pipeline.analyse(REC / "cover3.mp4", spy, OUT / "skeleton_filtered", model_label="five_class_v1", skeleton="filtered")
    spy2 = _Spy(m)
    R2, *_ = pipeline.analyse(REC / "cover3.mp4", spy2, OUT / "skeleton_raw", model_label="five_class_v1")
    ev = dict(stages={k: v for k, v in R["stages"].items() if v != "ok"}, skeleton=(R["skeleton_display"], R2["skeleton_display"]),
              gif=bool(gif and Path(gif).exists()), frames=len(frames),
              same_classifier_input=bool(np.array_equal(spy.seen, spy2.seen, equal_nan=True)),
              same_results=(R["timing"]["events_ms"], R["balance"]["status"], R["movement"]["angle_lead_elbow"]["values"]) ==
                           (R2["timing"]["events_ms"], R2["balance"]["status"], R2["movement"]["angle_lead_elbow"]["values"]))
    assert not ev["stages"] and ev["skeleton"] == ("filtered", "raw") and ev["gif"] and ev["frames"] > 0, ev
    assert ev["same_classifier_input"] and ev["same_results"], ev
    return ev


@test("A9 signal plan: documented defaults, per-measurement switching, offline = RTS and live = forward, bad settings rejected")
def _():
    import numpy as np
    from cricket_final import pose_filter as pfm, movement
    P = pfm.SignalPlan()
    expected = dict(angle_lead_elbow="filtered", angle_front_knee="filtered", angle_back_knee="filtered", angle_back_elbow="raw", hand_path="filtered",
                    hand_speed_timing="raw", balance_sway="raw", technique_other="raw")
    assert P.sources == expected and P.mode == "rts" and P.q == 800 and P.skeleton_display == "raw", P.as_dict()
    assert pfm.SignalPlan(workflow="live").mode == "forward" and pfm.mode_for("offline") == "rts"
    assert not pfm.all_raw().needs_filter() and P.needs_filter()
    for bad in (dict(workflow="realtime"), dict(sources={"angle_lead_elbow": "smooth"}), dict(sources={"made_up": "raw"}), dict(skeleton_display="x")):
        try: pfm.SignalPlan(**bad); raise AssertionError(f"accepted {bad}")
        except ValueError: pass
    # switching one measurement changes only that series
    rng = np.random.default_rng(1); T = 200; fps = 60.0
    pose = np.full((T, 33, 3), 0.5, np.float32); pose[:, 11, 1] = pose[:, 12, 1] = 0.3; pose[:, 23, 1] = pose[:, 24, 1] = 0.5
    for l in pfm.BODY_JOINTS: pose[:, l, 0] += 0.02 * (l % 5) + 0.01 * np.sin(np.arange(T) / 9 + l)
    pose[:, :, :2] += rng.normal(0, 0.002, (T, 33, 2)).astype(np.float32)
    fpose = pfm.smooth_pose(pose, fps, 1000, 1000, P.kalman())[0]
    only = pfm.SignalPlan(sources=dict(pfm.all_raw().sources, angle_front_knee="filtered"))
    M = movement.compute(pose, fpose, 1000, 1000, fps, "left", only)
    src = {k: v["source"] for k, v in M.items() if isinstance(v, dict) and "source" in v}
    assert src == dict(angle_lead_elbow="raw", angle_back_elbow="raw", angle_front_knee="filtered", angle_back_knee="raw", hand_path="raw"), src
    assert M["angle_lead_elbow"]["values"] == M["angle_lead_elbow"]["raw"] and M["angle_front_knee"]["values"] != M["angle_front_knee"]["raw"]
    return dict(default=P.as_dict(), single_switch=src)


# ------------------------------------------------------------------------------------------------ graphs
@test("A7 every graph renders (timing, balance in all three states, movement, session distribution, validation curve) without changing its input")
def _():
    from cricket_final import charts, session
    ev = {}
    R0 = json.loads(next((OUT / "plan_default").glob("*_result.json")).read_text(encoding="utf-8"))
    for name, fn in (("timing", charts.timing_chart), ("balance", charts.balance_chart), ("movement", charts.movement_chart)):
        R = copy.deepcopy(R0); f = fn(R, OUT / f"g_{name}.png"); ev[name] = f.stat().st_size if f else None
        assert R == R0, f"{name} chart changed its input"
    for st in ("off_balance", "higher_than_usual", "within_usual"):
        R = copy.deepcopy(R0); R["balance"] = dict(R0["balance"], status=st) if R0["balance"].get("reference_values") else dict(fake_R("cover", False, st)["balance"])
        f = charts.balance_chart(R, OUT / f"g_balance_{st}.png"); ev[f"balance_{st}"] = f.stat().st_size if f else None
    S = session.summarise([R0, R0]); f = session.distribution_chart(S, OUT / "g_session.png"); ev["session"] = f.stat().st_size if f else None
    assert session.distribution_pie is session.distribution_chart
    cv = json.loads((ROOT / "results" / "diagnostics" / "five_class_v1_20261105" / "cv_epochs.json").read_text(encoding="utf-8"))
    f = charts.validation_curve_chart(cv, OUT / "g_validation_curve.png"); ev["validation_curve"] = f.stat().st_size if f else None
    assert all(v and v > 5000 for v in ev.values()), ev
    return ev


@test("A8 interface: Video Analysis shows the spoken script and the movement chart; Session Analytics returns the distribution chart")
def _():
    from cricket_final import gradio_app
    demo = gradio_app.build()
    outs = list(gradio_app.run_video(str(REC / "cover3.mp4"), gradio_app.available_models()[0], False)); last = outs[-1]
    assert len(last) == gradio_app.N_OUT, len(last)
    coach_md, spoken, mov = last[3], last[-1], last[-2]
    status, html_, chart = gradio_app.summarise_history()
    ev = dict(final_status=last[0][:120], spoken=spoken, coach_md_has_script=("What the coach says" in coach_md and spoken in coach_md),
              session_chart=chart, history=len(gradio_app.HISTORY), movement_chart=(mov or {}).get("value") if isinstance(mov, dict) else mov)
    assert "Analysis finished" in last[0] and ev["coach_md_has_script"] and spoken and not re.search(r"\d", spoken), ev
    assert chart and Path(chart).exists() and ev["movement_chart"] and Path(ev["movement_chart"]).exists(), ev
    return ev


summary = _save(partial=False)
print(f"\n{summary['passed']} passed, {summary['failed']} failed. Results: {OUT / 'app_improve_test_results.json'}")
