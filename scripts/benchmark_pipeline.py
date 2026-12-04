"""Stage-by-stage benchmark of the analysis pipeline on this PC (measurement only: no model, dataset or result is changed).

Usage (run_benchmark.bat does this):  python -B scripts\\benchmark_pipeline.py [label]
Writes results\\benchmarks\\bench_<time>_<label>\\benchmark.json (updated after every step, so an interrupted run keeps
its numbers) and a readable benchmark.txt.

Clips (own Camera 1 recordings):
  cover3.mp4  - H.264, 1080x1920, 30 fps, 50 frames   (normal MP4)
  pull2.mp4   - HEVC, 4K, 60 fps, 203 frames = 3.4 s   (the clip that took ~1,274 s in the interface on 15 Nov)
  pull1.mp4   - HEVC, 4K, 60 fps, 236 frames = 3.9 s   (longest clip)
Steps:
  A. system information (CPU, RAM, power source/plan) and library versions
  B. model loading time (first load, and a second load to show what caching saves)
  C. the full pipeline on each clip, every stage timed (wall time and CPU time)
  D. decode / resize / MediaPipe breakdown for pull2 at full resolution and at reduced processing resolutions, with the
     landmark differences against full resolution
  E. the interface path (gradio_app.run, no browser) on pull2, to compare with C
"""
import os, sys, json, time, datetime as dt, traceback
from pathlib import Path
ROOT = Path(os.environ.get("CRICKET_V2_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT / "src"))
REC = Path(os.environ.get("CRICKET_REC", ROOT.parent / "rec" / "camera1"))
LABEL = (sys.argv[1] if len(sys.argv) > 1 else "run").replace(" ", "_")
OUT = ROOT / "results" / "benchmarks" / f"bench_{dt.datetime.now():%Y%m%d_%H%M%S}_{LABEL}"; OUT.mkdir(parents=True, exist_ok=True)
CLIPS = [c for c in os.environ.get("BENCH_CLIPS", "cover3.mp4,pull2.mp4,pull1.mp4").split(",") if c]
RESULT = dict(label=LABEL, started=dt.datetime.now().isoformat(timespec="seconds"), root=str(ROOT), steps={})


def save():
    RESULT["updated"] = dt.datetime.now().isoformat(timespec="seconds")
    (OUT / "benchmark.json").write_text(json.dumps(RESULT, indent=1, default=str), encoding="utf-8")


def step(name, fn):
    print(f"--- {name}", flush=True); t0 = time.perf_counter()
    try:
        RESULT["steps"][name] = dict(status="ok", result=fn())
    except Exception as e:
        RESULT["steps"][name] = dict(status="FAILED", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        print("    FAILED:", e, flush=True)
    RESULT["steps"][name]["secs"] = round(time.perf_counter() - t0, 2); save()


from cricket_final import profiling
step("A system", profiling.system_info)
MODEL = {}


def load_models():
    from cricket_final import shot_models
    t = time.perf_counter(); import tensorflow  # noqa: F401  (import cost measured separately)
    imp = time.perf_counter() - t
    t = time.perf_counter(); MODEL["m"] = shot_models.load("five_class_v1", ROOT); first = time.perf_counter() - t
    t = time.perf_counter(); shot_models.load("five_class_v1", ROOT); second = time.perf_counter() - t
    return dict(tensorflow_import_s=round(imp, 2), five_class_first_load_s=round(first, 2), five_class_second_load_s=round(second, 2),
                note="the interface loads each model once and keeps it (gradio_app.get_model cache)")


step("B model loading", load_models)

def summarise(R, tot, cpu, rows, clip):
    sh = R.get("shot") or {}
    return dict(video=profiling.video_info(REC / clip), total_s=tot, cpu_s=cpu, stages=rows, perf=R.get("perf"), pose_detail=R.get("perf_pose_detail"),
                stages_status=R["stages"], shot=sh.get("shot"), scores=[round(x, 6) for x in sh.get("probabilities", [])], uncertain=sh.get("uncertain"),
                timing_frames={k: (R.get("timing") or {}).get(k) for k in ("stride_init", "stride_complete", "downswing_onset", "peak_hand_speed")},
                balance=((R.get("technique_kept") or {}).get("follow_through_sway") or {}).get("value"), pose=R.get("pose"),
                coach_status=(R.get("coach") or {}).get("status"))


for clip in CLIPS:
    def both(clip=clip):
        res = {}
        for label, fast in (("before (3 decodes, cricket_v2 path)", False), ("after (single decoding pass)", True)):
            R, rows, tot, cpu = profiling.profile_analysis(REC / clip, MODEL["m"], OUT / f"{Path(clip).stem}_{'after' if fast else 'before'}",
                                                           model_label="five_class_v1", fast=fast)
            res[label] = summarise(R, tot, cpu, rows, clip)
            print(f"    {clip} {label}: {tot:.1f} s wall, {cpu:.1f} s CPU", flush=True)
            for r in rows:
                if r["wall_s"] and r["wall_s"] > 0.05: print(f"      {r['stage']:<52} {r['wall_s']:>8.2f} s", flush=True)
        b, a = res["before (3 decodes, cricket_v2 path)"], res["after (single decoding pass)"]
        res["outputs_identical"] = dict(scores=b["scores"] == a["scores"], shot=b["shot"] == a["shot"], timing=b["timing_frames"] == a["timing_frames"],
                                        balance=b["balance"] == a["balance"], coach=b["coach_status"] == a["coach_status"])
        res["speedup"] = round(b["total_s"] / max(a["total_s"], 1e-6), 2)
        return res
    step(f"C pipeline before/after {clip}", both)


def decode_breakdown():
    import numpy as np
    from cricket_final import video_pass
    clip = REC / os.environ.get("BENCH_DECODE_CLIP", "pull2.mp4"); out = RESULT["steps"].setdefault("D partial results", {})
    sw, f_sw = profiling.decode_only(clip, hw_accel=False); out["decode only, software"] = sw
    print(f"    decode only (software): {sw}", flush=True); save()
    hw, f_hw = profiling.decode_only(clip, hw_accel=True); out["decode only, hardware requested"] = hw
    if f_sw is not None and f_hw is not None and f_sw.shape == f_hw.shape:
        out["first_frame_mean_abs_pixel_diff_hw_vs_sw"] = float(np.abs(f_sw.astype(float) - f_hw.astype(float)).mean())
    print(f"    decode only (hardware requested): {hw}", flush=True); save()
    ref = None
    for name, kw in (("pose, software decode, full resolution (current)", dict(max_side=None)),
                     ("pose, software decode, frame resized to 1280 px before MediaPipe", dict(max_side=1280))):
        d = profiling.profile_decode_pose(clip, **kw); pose = d.pop("pose")
        if ref is None: ref = pose
        else: d["landmarks_vs_full"] = profiling.landmark_difference(ref, pose)
        out[name] = d; print(f"    {name}: {d['total_loop_s']} s", flush=True); save()
    t = time.perf_counter(); A = video_pass.analyse_video(clip, hw_accel=True, keep_display=False)
    out["pose with hardware decode requested"] = dict(total_s=round(time.perf_counter() - t, 2), detail=A["stage_seconds"],
                                                      decoder=A["decode_info"], landmarks_vs_software=profiling.landmark_difference(ref, A["pose_full"]))
    print(f"    pose with hardware decode requested: {out['pose with hardware decode requested']['total_s']} s", flush=True)
    return out


step("D decode/pose breakdown", decode_breakdown)


def interface_path():
    from cricket_final import gradio_app
    clip = str(REC / os.environ.get("BENCH_UI_CLIP", "pull2.mp4"))
    t = time.perf_counter(); outs = list(gradio_app.run(clip, gradio_app.available_models()[0], False))
    first = time.perf_counter() - t                      # includes the interface's own first model load
    t = time.perf_counter(); outs = list(gradio_app.run(clip, gradio_app.available_models()[0], False))
    second = time.perf_counter() - t
    return dict(first_run_s=round(first, 2), second_run_s=round(second, 2), final_status=outs[-1][0][:300], status_updates=len(outs))


if os.environ.get("BENCH_SKIP_UI") != "1":
    step("E interface path (gradio_app.run) pull2", interface_path)

RESULT["finished"] = dt.datetime.now().isoformat(timespec="seconds"); save()
lines = [f"Benchmark {LABEL} {RESULT['started']} -> {RESULT['finished']}", json.dumps(RESULT['steps'].get('A system', {}).get('result'), default=str)]
for k, v in RESULT["steps"].items():
    lines.append(f"{k}: {v.get('status')} {v.get('secs')} s")
    r = v.get("result") or {}
    subs = [(None, r)] + [(kk, vv) for kk, vv in (r.items() if isinstance(r, dict) else []) if isinstance(vv, dict) and "stages" in vv]
    for kk, rr in subs:
        if isinstance(rr, dict) and isinstance(rr.get("stages"), list):
            lines.append(f"  {kk or ''} total {rr.get('total_s')} s (CPU {rr.get('cpu_s')} s)")
            lines += [f"    {s_['stage']:<52} {s_['wall_s']:>8.2f} s" for s_ in rr["stages"]]
    if isinstance(r, dict) and "outputs_identical" in r:
        lines.append(f"  outputs identical: {r['outputs_identical']}  speed-up x{r.get('speedup')}")
(OUT / "benchmark.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nDone. Results:", OUT)
