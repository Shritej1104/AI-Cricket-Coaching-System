"""Unit tests on SYNTHETIC data. They check that the logic behaves as designed. They say NOTHING about accuracy on real
cricket footage. Run:  python tests/test_synthetic.py   (from the v2 folder)"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np, pandas as pd
from cricket_v2 import safe_io, shot_inference as si, rfdetr_detect as rd, tracking as tk, bounce as bn, calibration as cb, length_line as ll
from cricket_v2 import sync, timing_eval as tev, coaching_engine as ce, timing_events as te

results = []
def test(f):
    try: f(); results.append((f.__name__, "PASS", ""))
    except Exception as e: results.append((f.__name__, "FAIL", repr(e)))
    return f

@test
def safe_io_blocks_outside():
    safe_io.safe_path(safe_io.V2_ROOT / "results" / "x.csv")
    for bad in (Path(tempfile.gettempdir()) / "x.csv", safe_io.V2_ROOT.parent / "evil.txt"):
        try: safe_io.safe_path(bad); raise AssertionError("not blocked")
        except PermissionError: pass

@test
def fusion_feature_construction():
    rng = np.random.default_rng(0); cnn = rng.random((30, 1280)).astype(np.float32); l = rng.random(32)
    f = si.fusion_from_parts(l, cnn)
    assert f.shape == (1, 3872)
    assert np.allclose(f[0, :32], l, atol=1e-6) and np.allclose(f[0, 32:1312], cnn.mean(0), atol=1e-5)
    assert np.allclose(f[0, 1312:2592], cnn.std(0), atol=1e-5) and np.allclose(f[0, 2592:], cnn.max(0), atol=1e-6)
    try: si.fusion_from_parts(l, cnn[:29]); raise AssertionError
    except ValueError: pass

@test
def window_and_pose_to_full():
    nums = np.arange(5, 105); lms = np.random.rand(100, 99).astype(np.float32)
    fr, w = si.select_window(nums, lms); assert len(fr) == 30 and w.shape == (30, 99) and fr[0] == 5 and fr[-1] == 104
    full = si.pose_to_full(nums, lms, 120); assert full.shape == (120, 33, 3) and np.isnan(full[0]).all() and not np.isnan(full[10]).any()

@test
def candidate_flags_keep_rows():
    rows = [dict(video="v", frame=f, cand=0, x=100.0, y=100.0, confidence=0.9, w=10, h=10, x1=95, y1=95, x2=105, y2=105, source="rfdetr", status="raw") for f in range(10)]  # static artefact
    rows.append(dict(video="v", frame=3, cand=1, x=500.0, y=300.0, confidence=0.1, w=10, h=10, x1=495, y1=295, x2=505, y2=305, source="rfdetr", status="raw"))
    rows.append(dict(video="v", frame=4, cand=1, x=700.0, y=300.0, confidence=0.9, w=300, h=300, x1=550, y1=150, x2=850, y2=450, source="rfdetr", status="raw"))
    df = rd.flag_candidates(pd.DataFrame(rows), 1000, 1000)
    assert len(df) == len(rows) and (df["status"].str.contains("static_artifact")).sum() == 10
    assert df.iloc[10]["status"].startswith("rejected:low_conf") and "box_too_large" in df.iloc[11]["status"]

def synth_flight(n=40, bounce_at=22, seed=1):
    f = np.arange(n); x = 300 + 4.0 * f
    y = np.where(f <= bounce_at, 200 + 20 * f - 0.0 * f, 200 + 20 * bounce_at - 14 * (f - bounce_at))
    return f, x + 0, y.astype(float)

@test
def tracking_rejects_outliers_and_records_everything():
    f, x, y = synth_flight(); rng = np.random.default_rng(2); rows = []
    for i in range(len(f)):
        if i in (10, 11, 30): continue                                    # missed detections
        rows.append(dict(frame=int(f[i]), cand=0, x=x[i] + rng.normal(0, .5), y=y[i] + rng.normal(0, .5), confidence=0.6, status="raw"))
    rows += [dict(frame=5, cand=1, x=2500, y=100, confidence=0.9, status="raw"), dict(frame=15, cand=1, x=100, y=1500, confidence=0.8, status="raw"),
             dict(frame=25, cand=1, x=x[25] + 150, y=y[25] - 150, confidence=0.95, status="raw")]  # high-confidence false positives
    d, tr, s = tk.track(pd.DataFrame(rows), tk.TrackParams(max_speed_px=120, accel_tol_px=25))
    assert len(d) == len(rows) and (d["decision"] != "").all()
    bad = d[(d["x"] > 2000) | ((d["frame"] == 15) & (d["x"] == 100)) | ((d["frame"] == 25) & (d["x"] > x[25] + 100))]
    assert (bad["decision"] != "accepted").all(), bad
    assert s["status"] == "ok" and s["n_interpolated"] >= 3
    assert set(tr["status"]) <= {"detected", "interpolated", "redetected", "missing_gap_too_long"}

@test
def bounce_found_and_checked():
    f, x, y = synth_flight(); tr = pd.DataFrame(dict(frame=f, x=x, y=y, confidence=.7, source="rfdetr", status="detected"))
    b = bn.estimate_bounce(tr); assert b["frame"] is not None and abs(b["frame"] - 22) <= 1, b
    flat = tr.copy(); flat["y"] = 200 + 20 * flat["frame"]                  # no reversal -> must NOT invent a bounce
    assert bn.estimate_bounce(flat)["frame"] is None
    ok = bn.check_plausibility(1.0, dict(peak_hand_speed=1.4, stride_init=0.7)); assert ok["ok"]
    bad = bn.check_plausibility(1.5, dict(peak_hand_speed=1.4)); assert not bad["ok"]
    late = bn.check_plausibility(0.5, dict(peak_hand_speed=1.4, stride_init=0.8)); assert late["ok"] and late["warnings"]

def make_cal(noise=0.0, seed=0):
    # synthetic camera: world (x,y) metres -> pixels by a known projective map
    Hw2p = np.array([[60., 8., 800.], [-3., -25., 2600.], [0.0004, 0.012, 1.0]])
    names = ["batter_popping_crease_left", "batter_popping_crease_right", "bowler_popping_crease_left", "bowler_popping_crease_right", "batter_stump_base", "bowler_stump_base"]
    rng = np.random.default_rng(seed); clicked = {}
    for n in names:
        p = cb.apply_h(Hw2p, cb.LANDMARKS[n])[0] + rng.normal(0, noise, 2); clicked[n] = tuple(p)
    return Hw2p, cb.calibrate(clicked, "synthetic", (1080, 1920))

@test
def homography_recovers_world_points():
    Hw2p, cal = make_cal(0.0)
    for w in [(0.3, 5.0), (-0.5, 9.5), (0.0, 12.0)]:
        px = cb.apply_h(Hw2p, w)[0]; back = cal.to_world(px)[0]; assert np.allclose(back, w, atol=1e-6), (w, back)
    assert cal.rms_world_m < 1e-6
    _, cal2 = make_cal(2.0, seed=3); assert cal2.rms_world_m < 0.5 and cal2.quality in ("ok", "approximate")

@test
def length_line_classification_and_sensitivity():
    Hw2p, cal = make_cal(0.0); cfg = ll.LengthLineConfig(off_side_sign=1)
    for world, exp_len, exp_line in [((0.5, 2.0), "full", "off"), ((-0.5, 6.0), "good_length", "leg"), ((0.0, 10.0), "short", "middle")]:
        r = ll.classify_bounce(cb.apply_h(Hw2p, world)[0], cal, cfg); assert (r["length"], r["line"]) == (exp_len, exp_line), (world, r)
    r = ll.classify_bounce(cb.apply_h(Hw2p, (0.0, 3.99))[0], cal, cfg); assert r["length_boundary_sensitive"]
    r2 = ll.classify_bounce(cb.apply_h(Hw2p, (0.5, 6.0))[0], cal, ll.LengthLineConfig(off_side_sign=-1)); assert r2["line"] == "leg"
    assert ll.classify_bounce((100, 100), None)["length"] is None                 # no calibration -> no invented length

@test
def sync_recovers_offset_across_fps():
    fps1, fps2, true_off = 60.0, 30.0, 0.20; t1 = np.arange(0, 3, 1 / fps1); t2 = np.arange(0, 3, 1 / fps2)
    ev = lambda t, c: np.exp(-((t - c) ** 2) / (2 * 0.04 ** 2)) + 0.6 * np.exp(-((t - c - 0.5) ** 2) / (2 * 0.05 ** 2))
    s1 = ev(t1, 1.0); s2 = ev(t2, 1.0 + true_off) + np.random.default_rng(0).normal(0, .02, len(t2))
    r = sync.estimate_offset(s1, fps1, s2, fps2); assert abs(r["offset_s"] - true_off) <= 0.02, r
    df = pd.DataFrame(dict(offset_s=[0.2, 0.21, 0.19, 0.2, 0.22], status="estimate")); s = sync.summarize(df)
    assert s["global_offset_defensible"] and "NOT VALIDATED" in s["status"]            # never auto-validated
    assert "VALIDATED (manual" in sync.summarize(df, manual_check=True)["status"]
    df2 = pd.DataFrame(dict(offset_s=[0.2, 0.5, -0.3, 0.1, 0.9], status="estimate")); assert not sync.summarize(df2)["global_offset_defensible"]

@test
def timing_eval_metrics():
    pred = pd.DataFrame([dict(clip="a", stride_init=14, stride_complete=32, downswing_onset=32, peak_hand_speed=45),
                         dict(clip="b", stride_init=None, stride_complete=40, downswing_onset=20, peak_hand_speed=50)])
    ann = pd.DataFrame([dict(clip="a", event="stride_init", frame=15, fps=30, annotator="x"), dict(clip="a", event="peak_hand_speed", frame=44, fps=30, annotator="x"),
                        dict(clip="b", event="stride_init", frame=12, fps=30, annotator="x"), dict(clip="b", event="peak_hand_speed", frame=47, fps=30, annotator="x")])
    per, summ = tev.evaluate(pred, ann)
    r = per[(per["clip"] == "a") & (per["event"] == "stride_init")].iloc[0]; assert r.err_frames == -1 and abs(r.err_ms + 33.333) < 0.01
    assert per[(per["clip"] == "b") & (per["event"] == "stride_init")].iloc[0].status == "event_not_detected"
    s = summ.set_index("event"); assert s.loc["stride_init", "n_detected"] == 1 and s.loc["peak_hand_speed", "MAE_frames"] == 2.0

@test
def timing_events_on_synthetic_pose():
    fps, T = 60.0, 150; pose = np.full((T, 33, 3), np.nan, np.float32); rng = np.random.default_rng(0)
    base = np.zeros((33, 3), np.float32); base[:, 2] = 0
    for lm, (x, y) in {11: (.45, .30), 12: (.55, .30), 23: (.46, .55), 24: (.54, .55), 15: (.40, .50), 16: (.60, .50), 27: (.46, .90), 28: (.54, .90)}.items(): base[lm, :2] = (x, y)
    for t in range(T):
        p = base.copy(); p[:, :2] += rng.normal(0, 0.0006, (33, 2))
        if 50 <= t < 70: p[27, 0] -= 0.12 * (t - 50) / 20                 # front (left) ankle strides
        elif t >= 70: p[27, 0] -= 0.12
        if 80 <= t < 100:                                                  # wrists swing, peak around t=90
            ph = (t - 80) / 20; p[15, 0] += 0.30 * np.sin(np.pi * ph) ** 2 * (1 if ph < .5 else 1) ; p[16, 0] += 0.30 * np.sin(np.pi * ph) ** 2
            p[15, 1] -= 0.20 * np.sin(np.pi * ph); p[16, 1] -= 0.20 * np.sin(np.pi * ph)
        pose[t] = p
    ev = te.compute_timing_events(pose, 1080, 1920, fps)
    assert ev["peak_hand_speed"] is not None and 80 <= ev["peak_hand_speed"] <= 100, ev["peak_hand_speed"]
    assert ev["stride_init"] is not None and 45 <= ev["stride_init"] <= 70, ev["stride_init"]
    assert ev["stride_init"] < ev["peak_hand_speed"]

@test
def coaching_engine_is_feature_grounded():
    full = dict(shot=dict(shot="cover", probabilities=[.8, .1, .1]), ball=dict(length="good_length", line="off", length_boundary_sensitive=False),
                timing=dict(events_ms=dict(stride_init=500, stride_complete=900), relationship=dict(bounce_to_stride_init_ms=-120.0, bounce_to_peak_hand_speed_ms=300.0)))
    o = ce.generate_feedback(full); t = o["feedback"]
    assert "Cover drive detected" in t and "good-length ball" in t and "off-stump line" in t and "120 ms before the ball pitched" in t and "not judged" in t
    assert all(s["basis"] in ("rule", "measured") and s["evidence"] for s in o["statements"])
    assert "head" not in t.lower() and "knee" not in t.lower()                      # no unmeasured biomechanics
    o2 = ce.generate_feedback(dict(shot=dict(shot="pull", probabilities=[.3, .4, .3]), ball={}, timing={}))
    assert "not available" in o2["feedback"] and "low-confidence" in o2["feedback"]
    assert "no shot" in ce.generate_feedback(dict(shot=None)).get("feedback", "").lower()
    o3 = ce.generate_feedback(dict(shot=dict(shot="cover", probabilities=[.9, .05, .05]), ball=dict(length="short", line="leg"), timing=dict(relationship=dict(bounce_to_stride_init_ms=100.0))),
                              timing_reference=dict(bounce_to_stride_init_ms=dict(n=6, median=-100.0, mad_scaled=30.0)))
    assert "later than your own recorded range" in o3["feedback"]
    for sh in ce.SHOT_LABEL:                                                            # all 9 shot x length rules present
        for L in ce.LEN_LABEL: assert (sh, L) in ce.RULES

if __name__ == "__main__":
    w = max(len(n) for n, _, _ in results)
    for n, s, e in results: print(f"{s:5s} {n:{w}s} {e}")
    fails = [r for r in results if r[1] == "FAIL"]; print(f"\n{len(results) - len(fails)}/{len(results)} synthetic tests passed"); sys.exit(1 if fails else 0)
