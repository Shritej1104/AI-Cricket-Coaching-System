"""Gradio frontend for the final demonstration (Camera 1 only). Launched from the notebook (or `python -m cricket_final.gradio_app`).
Models are loaded once and cached. Nothing here writes outside <v2 root>\\results\\demo\\."""
from __future__ import annotations
import datetime as dt, json, os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no usage data sent; runs fully offline
from pathlib import Path
import numpy as np
from . import shot_models, pipeline, voice_coach

ROOT = Path(os.environ.get("CRICKET_V2_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "results" / "demo"
MODELS = {   # label shown in the UI -> folder name (or 'production')
    "Five-class model (five_class_v1, pose LSTM, 3 seeds)": "five_class_v1",
    "Three-class baseline (own_domain_v2, pose + crop CNN, 3 seeds)": "own_domain_v2",
    "Production model (deployed CNN+LSTM, 3 classes)": "production",
}
_cache = {}
HISTORY = []          # results of clips analysed in this window (local, single-user app); used by the Session Analytics tab


def get_model(label):
    name = MODELS[label]
    if name not in _cache:
        _cache[name] = shot_models.load(name, ROOT)
    return _cache[name]


def available_models():
    out = []
    for lab, name in MODELS.items():
        if name == "production" or (ROOT / "models" / "candidates" / name / "candidate.json").exists():
            out.append(lab)
    return out


VIDEO_TYPES = [".mp4", ".mov", ".avi", ".m4v", ".mkv"]
CSS = """
footer, .built-with, .show-api, .api-docs {display: none !important}   /* no framework footer / API link */
#upload-status, #run-status {min-height: 1.5em}
.progress-text, .eta-bar, .progress-level, .meta-text-center, .meta-text {display: none !important}   /* no spinner or timers */
"""


def _path(f):
    """gr.File gives a path string (type='filepath'); older/other versions may give an object with .name."""
    if f is None: return None
    return str(getattr(f, "name", f))


def check_video(f):
    """Runs as soon as a file is received by the server: confirms the upload and reads it with OpenCV (the same decoder the
    analysis uses). No browser video playback is involved, so phone HEVC/4K/60 fps clips work like any other."""
    import cv2
    p = _path(f)
    if not p:
        return "No video selected.", None
    P = Path(p)
    if P.suffix.lower() not in VIDEO_TYPES:
        return f"**Not accepted:** `{P.name}` - please choose an mp4, mov, avi, m4v or mkv video.", None
    cap = cv2.VideoCapture(str(P))
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    four = int(cap.get(cv2.CAP_PROP_FOURCC) or 0); codec = "".join(chr((four >> 8 * i) & 255) for i in range(4)).strip("\x00 ") or "?"
    cap.release()
    if not ok or frame is None:
        return (f"**Upload received but the video cannot be decoded:** `{P.name}` ({P.stat().st_size / 1e6:.1f} MB, codec {codec}). "
                "Please convert it to H.264 mp4 and try again."), None
    h, w = frame.shape[:2]; dur = n / fps if fps else 0.0
    sc = 360 / h; prev = cv2.cvtColor(cv2.resize(frame, (max(1, int(w * sc)), 360)), cv2.COLOR_BGR2RGB)
    return (f"**Video received:** {P.name} · {P.stat().st_size / 1e6:.1f} MB · {w}×{h} · {fps:.0f} fps · {dur:.1f} s · codec {codec}. "
            "Ready - press **Analyse**."), prev


FOOTAGE = ["My Camera 1 setup", "Other camera angles / broadcast footage"]
FOOTAGE_HELP = ("**My Camera 1 setup** - enables the personalised balance assessment (compared with your own recorded shots).  \n"
                "**Other camera angles / broadcast footage** - disables the personalised balance assessment, because your baseline "
                "is not valid for those recordings.")
QC_NOTES = (
    "Quick Capture: recorded with a webcam, then analysed - this is not live coaching and nothing was detected during recording.",
    "The shot models were never tested on webcam footage, so the shot call is less trustworthy than on Camera 1 clips.",
    "Personalised balance assessment is off for webcam recordings: your balance baseline comes from your front-on phone set-up.",
)


def _statements_md(R):
    return "\n".join(f"- **[{x['basis']}]** {x['text']}" for x in R["statements"])


def _coach_md(R):
    C = R.get("coach")
    if not C: return "No feedback - the analysis did not complete."
    tags = C.get("section_basis") or [""] * len(C["sections"])
    said = (f"> **What the coach says** (spoken by the voice; wording varies, the assessment does not)  \n> {C['spoken']}\n\n"
            "**Detailed feedback with evidence tags**\n\n") if C.get("spoken") else ""
    return said + "\n\n".join([C["shot_line"]] + [f"**{lbl}:** {txt}" + (f"  \n<sub>[{t}]</sub>" if t else "") for (lbl, txt), t in zip(C["sections"], tags)])


N_OUT = 14      # status, summary, shot panel, coach, balance graph, balance note, timing graph, timing info, evidence, gallery, gif, report,
                # movement graph (24 Nov 2026), spoken


def _img(path):
    """Graph image: hidden when there is no graph (no empty placeholder box)."""
    import gradio as gr
    return gr.update(value=path, visible=bool(path))


def _empty():
    return (None, None, "", _img(None), "", _img(None), "", "", [], None, None, _img(None), "")


def _results(R, page, frames, gif):
    ch = R.get("charts") or {}
    return (pipeline.summary_html(R), pipeline.score_panel_html(R), _coach_md(R), _img(ch.get("balance")), pipeline.balance_html(R, img=False),
            _img(ch.get("timing")), pipeline.timing_html(R, img=False), _statements_md(R), [(im, cap) for im, cap in frames],
            (str(gif) if gif else None), (str(page) if page else None), _img(ch.get("movement")), R.get("voice_script", ""))


def run(video, model_label, voice, footage=FOOTAGE[0], source_notes=(), prefix="", smooth_skeleton=False):
    """Generator: yields plain status text while working (stage + elapsed seconds), then the results. No spinner."""
    import threading, time
    video = _path(video)
    if not video:
        yield ("Please upload a video first.",) + _empty(); return
    out = OUT / dt.datetime.now().strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    stage = ["Loading the shot model"]; box = {}
    def work():
        try:
            rec = get_model(model_label)
            box["res"] = pipeline.analyse(video, rec, out, model_label=MODELS[model_label], voice=False,
                                          progress=lambda t: stage.__setitem__(0, t), footage_is_camera1=(footage == FOOTAGE[0]),
                                          source_notes=tuple(source_notes), skeleton="filtered" if smooth_skeleton else "raw")
        except Exception as e:
            box["err"] = f"{type(e).__name__}: {e}"
    th = threading.Thread(target=work, daemon=True); t0 = time.time(); th.start()
    while th.is_alive():
        yield (f"{prefix}Analysing... {stage[0]} ({time.time() - t0:.0f} s)",) + _empty()
        th.join(1.0)
    if "err" in box:
        yield (f"{prefix}**Analysis failed:** {box['err']}",) + _empty(); return
    R, page, frames, gif = box["res"]
    failed = {k: v for k, v in R["stages"].items() if v != "ok"}
    status = (f"{prefix}**Analysis finished** in {time.time() - t0:.0f} s - the results are below."
              + (" Stages with problems: " + "; ".join(f"{k}: {v}" for k, v in failed.items()) if failed else ""))
    if voice:
        status += " " + voice_coach.speak(R.get("voice_script", ""))
    HISTORY.append(R)
    yield (status,) + _results(R, page, frames, gif)


def run_video(video, model_label, voice, footage=FOOTAGE[0], smooth_skeleton=False):
    """Video Analysis button: run() with the optional filtered skeleton display."""
    yield from run(video, model_label, voice, footage, smooth_skeleton=bool(smooth_skeleton))


def run_capture(video, model_label, voice):
    """Quick Capture: convert the browser recording (WebM, variable frame rate) and analyse it with the same pipeline."""
    from . import quick_capture
    video = _path(video)
    if not video:
        yield ("Record a clip first (press the record button, play the shot, press stop).",) + _empty(); return
    yield ("Preparing the recording (measuring its frame rate and keeping the last 8 s)...",) + _empty()
    try:
        clip, info = quick_capture.prepare(video, OUT / ("capture_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")))
    except Exception as e:
        yield (f"**Recording not usable:** {e}",) + _empty(); return
    pre = (f"Recording: {info['kept_seconds']:.1f} s kept, {info['output_fps']:.0f} fps (measured from {info['timing_source']}), "
           f"{info['size'][0]}×{info['size'][1]}.  \n")
    yield from run(str(clip), model_label, voice, footage=FOOTAGE[1], source_notes=QC_NOTES, prefix=pre)


def run_session(files, model_label, footage):
    """Session Analytics: analyse several clips one after another, then summarise. Generator (status, summary html, distribution chart)."""
    import time
    from . import session
    paths = [_path(f) for f in (files or []) if _path(f)]
    if not paths:
        yield "Choose two or more video files first.", "", None; return
    out = OUT / ("session_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")); out.mkdir(parents=True, exist_ok=True)
    results = []; t0 = time.time(); rec = get_model(model_label)
    for i, pth in enumerate(paths, 1):
        yield f"Analysing clip {i} of {len(paths)}: {Path(pth).name} ({time.time() - t0:.0f} s so far)", "", None
        try:
            R, page, frames, gif = pipeline.analyse(pth, rec, out / Path(pth).stem, model_label=MODELS[model_label],
                                                    footage_is_camera1=(footage == FOOTAGE[0]))
            results.append(R)
        except Exception as e:
            results.append(dict(clip=Path(pth).stem, stages={"pose": f"FAILED: {e}"}))
    yield from _session_outputs(results, out, f"**Session analysis finished** - {len(paths)} clip(s) in {time.time() - t0:.0f} s.")


def summarise_history():
    if not HISTORY:
        return "No clips have been analysed in this window yet (use the Video Analysis tab first).", "", None
    out = OUT / ("session_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")); out.mkdir(parents=True, exist_ok=True)
    return list(_session_outputs(list(HISTORY), out, f"**Summary of the {len(HISTORY)} clip(s) analysed in this window.**"))[-1]


def _session_outputs(results, out, status):
    from . import session
    S = session.summarise(results)
    pie = session.distribution_chart(S, out / "session_predictions.png")
    (out / "session_summary.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    yield status, session.session_html(S), (str(pie) if pie else None)


def _webcam_component(gr, **kw):
    """gr.Video for webcam recording that hands the browser's own recording (WebM) straight to the analysis.
    Plain gr.Video runs ffmpeg on every webcam recording when include_audio=False (to strip audio), and ffmpeg is not part of
    the cricket_demo environment. is_template=True keeps the standard Video front end; only the server-side step changes.
    quick_capture.prepare() then reads the file with OpenCV."""
    class WebcamClip(gr.Video):
        is_template = True
        def preprocess(self, payload):
            if payload is None or not payload.video.path:
                return None
            return str(Path(payload.video.path))
    return WebcamClip(**kw)


def _result_area(gr):
    """The result components (same layout in both tabs). Returned in the order of run()'s outputs (without status)."""
    summary = gr.HTML()
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Shot classification (model output, not a probability)")
            panel = gr.HTML()
        with gr.Column(scale=1):
            gr.Markdown("### Coach's feedback")
            coach_md = gr.Markdown()
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Balance after the shot (measured)")
            bal_img = gr.Image(type="filepath", show_label=False, interactive=False, height=210, show_download_button=False, visible=False)
            bal_note = gr.HTML()
        with gr.Column(scale=1):
            gr.Markdown("### Timing feedback (movement-timing estimate)")
            tim_img = gr.Image(type="filepath", show_label=False, interactive=False, height=260, show_download_button=False, visible=False)
            tim_info = gr.HTML()
    with gr.Accordion("Movement trajectories (2-D joint angles and hand path; descriptive, not used by the coach)", open=False):
        mov_img = gr.Image(type="filepath", show_label=False, interactive=False, height=300, show_download_button=False, visible=False)
    with gr.Accordion("Evidence behind the feedback", open=False):
        evid = gr.Markdown()
    with gr.Row():
        gallery = gr.Gallery(label="Skeleton at key moments", columns=4, height=330)
        gif = gr.Image(label="Skeleton over the clip", type="filepath")
    report = gr.File(label="Download the HTML report")
    return [summary, panel, coach_md, bal_img, bal_note, tim_img, tim_info, evid, gallery, gif, report, mov_img]


def _voice_row(gr, spoken):
    with gr.Row():
        replay = gr.Button("Replay voice", size="sm")
        stopv = gr.Button("Stop voice", size="sm")
    vstatus = gr.Markdown("")
    replay.click(voice_coach.speak, [spoken], [vstatus], show_progress="hidden")
    stopv.click(lambda: (voice_coach.stop(), "Voice stopped.")[1], None, [vstatus], show_progress="hidden")


def build():
    import gradio as gr
    with gr.Blocks(title="AI Cricket Coaching System", css=CSS + pipeline.SP_CSS + pipeline.SUM_CSS, analytics_enabled=False) as demo:
        gr.Markdown("# AI Cricket Coaching System")
        labels = available_models()
        with gr.Tabs():
            with gr.Tab("Video Analysis"):
                gr.Markdown("Upload a batting video and press **Analyse**.")
                spoken = gr.State("")
                with gr.Row():
                    with gr.Column(scale=1):
                        # gr.File instead of gr.Video: gr.Video only shows clips the BROWSER can play (most Camera 1 clips are 4K HEVC).
                        vid = gr.File(label="Batting video (mp4 / mov / avi)", file_types=VIDEO_TYPES, file_count="single", type="filepath")
                        status_up = gr.Markdown("No video selected.", elem_id="upload-status")
                        preview = gr.Image(label="First frame", type="numpy", interactive=False, height=200)
                    with gr.Column(scale=1):
                        model = gr.Dropdown(labels, value=labels[0], label="Shot model")
                        footage = gr.Radio(FOOTAGE, value=FOOTAGE[0], label="Footage type")
                        gr.Markdown(FOOTAGE_HELP)
                        voice = gr.Checkbox(False, label="Speak the feedback when the analysis finishes")
                        skel = gr.Checkbox(False, label="Draw the skeleton from Kalman-smoothed landmarks (display only; measurements unchanged)")
                        btn = gr.Button("Analyse", variant="primary")
                status = gr.Markdown("", elem_id="run-status")
                _voice_row(gr, spoken)
                outs = _result_area(gr)
                vid.change(check_video, [vid], [status_up, preview], show_progress="hidden")
                btn.click(run_video, [vid, model, voice, footage, skel], [status] + outs + [spoken], show_progress="hidden")
            with gr.Tab("Quick Capture (webcam)"):
                gr.Markdown("Record a short **5-8 second** batting clip with the webcam, then press **Analyse recording**. "
                            "This is *record, then analyse* - not live coaching. Stand 3-5 m from the camera with your whole body in view; "
                            "only the last 8 seconds are kept. Personalised balance assessment is off for webcam recordings, and the "
                            "shot models have never been tested on webcam footage.")
                qspoken = gr.State("")
                with gr.Row():
                    with gr.Column(scale=1):
                        # the browser's own recording is used as is (no ffmpeg needed) - see _webcam_component
                        cam = _webcam_component(gr, sources=["webcam"], format=None, mirror_webcam=False, include_audio=False,
                                                label="Webcam recording", height=300)
                    with gr.Column(scale=1):
                        qmodel = gr.Dropdown(labels, value=labels[0], label="Shot model")
                        qvoice = gr.Checkbox(False, label="Speak the feedback when the analysis finishes")
                        qbtn = gr.Button("Analyse recording", variant="primary")
                qstatus = gr.Markdown("", elem_id="qc-status")
                _voice_row(gr, qspoken)
                qouts = _result_area(gr)
                qbtn.click(run_capture, [cam, qmodel, qvoice], [qstatus] + qouts + [qspoken], show_progress="hidden")
            with gr.Tab("Session Analytics"):
                gr.Markdown("Summary over several clips: predicted shot distribution, confident vs uncertain calls, pose tracking, "
                            "balance and movement timing. The shot distribution counts **model predictions**, not ground truth.")
                with gr.Row():
                    with gr.Column(scale=1):
                        sfiles = gr.File(label="Batting videos (several)", file_types=VIDEO_TYPES, file_count="multiple", type="filepath")
                    with gr.Column(scale=1):
                        smodel = gr.Dropdown(labels, value=labels[0], label="Shot model")
                        sfoot = gr.Radio(FOOTAGE, value=FOOTAGE[0], label="Footage type")
                        sbtn = gr.Button("Analyse session", variant="primary")
                        hbtn = gr.Button("Summarise the clips analysed in this window", size="sm")
                sstatus = gr.Markdown("", elem_id="session-status")
                with gr.Row():
                    with gr.Column(scale=1):
                        spie = gr.Image(label="Shot distribution (model predictions)", type="filepath", interactive=False, height=320,
                                        show_download_button=False)
                    with gr.Column(scale=2):
                        shtml = gr.HTML()
                sbtn.click(run_session, [sfiles, smodel, sfoot], [sstatus, shtml, spie], show_progress="hidden")
                hbtn.click(summarise_history, None, [sstatus, shtml, spie], show_progress="hidden")
    return demo


def warm_up(label=None):
    """Load the default shot model and run one dummy prediction before the page opens, so the first analysis does not pay
    for TensorFlow start-up and graph building (measured: first prediction ~1.6 s vs ~0.3 s afterwards on the cloud copy;
    first model load ~27 s on the PC on 15 Nov). Returns seconds taken; failures are printed, not fatal."""
    import time, numpy as np
    t0 = time.perf_counter()
    try:
        rec = get_model(label or available_models()[0])
        x = np.zeros((2, 30, 66), np.float32)
        for member in getattr(rec, "members", []):
            m = member[1]
            if hasattr(m, "predict") and tuple(m.input_shape[1:]) == (30, 66): m.predict(x, verbose=0)
    except Exception as e:
        print(f"warm-up skipped: {type(e).__name__}: {e}")
    return round(time.perf_counter() - t0, 1)


def launch(inline=False, port=7860):
    print(f"Loading the shot model ... ({warm_up()} s)")
    demo = build(); demo.queue()
    return demo.launch(server_name="127.0.0.1", server_port=port, inline=inline, share=False, inbrowser=not inline,
                       prevent_thread_lock=inline, show_api=False)


if __name__ == "__main__":
    launch()
