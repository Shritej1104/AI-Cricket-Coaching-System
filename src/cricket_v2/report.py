"""Self-contained HTML report for one analysed clip, and an index page for a batch. Images are embedded (base64), so a
report can be opened, e-mailed or archived as a single file. Every number shown comes from the result dict; missing
measurements are written as 'not available' with the reason - nothing is filled in."""
from __future__ import annotations
import base64, html, io, json
from pathlib import Path
import numpy as np

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d2327;--muted:#5f6b73;--line:#dfe3e6;--ok:#1f7a4d;--warn:#a15c00;--bad:#b3261e;--accent:#1f4e79}
@media (prefers-color-scheme: dark){:root{--bg:#15191c;--card:#1d2226;--ink:#e8ecef;--muted:#9aa6ae;--line:#2d343a;--ok:#5cc28f;--warn:#f0a43a;--bad:#ff7a70;--accent:#7fb2e5}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}h1{font-size:22px;margin:8px 0 4px}h2{font-size:17px;margin:0 0 8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0}
.muted{color:var(--muted)}.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
img{max-width:100%;height:auto;border-radius:6px}.pill{display:inline-block;padding:2px 8px;border-radius:99px;border:1px solid var(--line);font-size:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}code{font-size:13px}
"""


def _png(fig) -> str:
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=90, bbox_inches="tight"); import matplotlib.pyplot as plt; plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _img_tag(src, alt): return f'<img src="{src}" alt="{html.escape(alt)}">' if src else '<p class="muted">not available</p>'


def shot_chart(shot):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if not shot: return None
    cls = shot["classes"]; x = np.arange(len(cls)); w = 0.27
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for i, (k, lab) in enumerate((("cnn_probabilities", "CNN"), ("lstm_probabilities", "LSTM"), ("probabilities", "Fused 50/50"))):
        ax.bar(x + (i - 1) * w, shot[k], w, label=lab)
    ax.set_xticks(x, cls); ax.set_ylim(0, 1); ax.set_ylabel("model score"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Shot model scores (not calibrated probabilities)", fontsize=10); return _png(fig)


def timing_chart(tim):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if not tim or not tim.get("signals"): return None
    s = tim["signals"]; fps = tim["fps"]
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    if s.get("hand") is not None: ax[0].plot(np.asarray(s["hand"], float), label="hands (camera-stabilised)")
    if tim.get("camera_speed_torso_s"):
        cs = np.asarray(tim["camera_speed_torso_s"], float); cs[cs < 0] = np.nan; ax[0].plot(cs, color="0.6", lw=1, label="camera motion")
    for k in ("ankle_L", "ankle_R"):
        if s.get(k) is not None: ax[1].plot(np.asarray(s[k], float), label=k.replace("_", " "))
    colors = dict(stride_init="tab:green", stride_complete="tab:blue", downswing_onset="tab:purple", peak_hand_speed="tab:red")
    for k, c in colors.items():
        f = tim.get(k)
        if f is None: continue
        err = tim["uncertainty"][k]["mae_ms"] * fps / 1000.0
        for a in ax:
            a.axvspan(f - err, f + err, color=c, alpha=0.08); a.axvline(f, color=c, lw=1.2)
        ax[0].text(f, ax[0].get_ylim()[1] * 0.92, k.replace("_", " "), color=c, fontsize=7, rotation=90, va="top")
    ax[0].set_ylabel("torso lengths / s"); ax[1].set_ylabel("torso lengths / s"); ax[1].set_xlabel(f"video frame ({fps:.0f} fps)")
    for a in ax: a.legend(fontsize=7, frameon=False, loc="upper left")
    ax[0].set_title("Timing signals; shaded band = typical error measured on annotated clips", fontsize=10); return _png(fig)


def key_frames(video_path, tim, pose_full=None, max_h=260):
    import cv2
    picks = [(tim.get(k), k) for k in ("stride_init", "stride_complete", "downswing_onset", "peak_hand_speed") if tim and tim.get(k) is not None]
    if not picks: return None
    cap = cv2.VideoCapture(str(video_path)); tiles = []
    for f, k in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, fr = cap.read()
        if not ok: continue
        if pose_full is not None and np.isfinite(pose_full[f, :, 0]).any():           # crop around the batter for legibility
            H, W = fr.shape[:2]; p = pose_full[f]; x0, x1 = np.nanmin(p[:, 0]) * W, np.nanmax(p[:, 0]) * W; y0, y1 = np.nanmin(p[:, 1]) * H, np.nanmax(p[:, 1]) * H
            side = int(max(1.8 * (y1 - y0), 1.8 * (x1 - x0), 64)); cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
            fr = fr[max(0, cy - side // 2):cy + side // 2, max(0, cx - side // 2):cx + side // 2]
        sc = max_h / fr.shape[0]; fr = cv2.resize(fr, (int(fr.shape[1] * sc), max_h))
        cv2.rectangle(fr, (0, 0), (fr.shape[1], 22), (255, 255, 255), -1)
        cv2.putText(fr, f"{k.replace('_', ' ')}  f{f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(fr)
    cap.release()
    if not tiles: return None
    strip = np.hstack([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=255) for t in tiles])
    ok, buf = cv2.imencode(".png", strip)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def _fmt_ms(v): return "not available" if v is None else f"{v:.0f} ms"


def voice_block(R) -> str:
    if not R.get("voice_script"): return ""
    from .voice import html_button
    return html_button(R["voice_script"])


def technique_card(R) -> str:
    t = R.get("technique")
    if not t: return ""
    e = html.escape; comp = (t.get("comparison") or {}); cm = comp.get("metrics", {})
    names = {"within_your_range": "<span class=ok>within your range</span>", "above_your_range": "<span class=warn>above your range</span>",
             "below_your_range": "<span class=warn>below your range</span>", "unstable": "<span class=muted>unstable (not used)</span>",
             "no_reference": "<span class=muted>no reference</span>", "context_only": "<span class=muted>context only (&lt;5 reference clips)</span>"}
    rows = ""
    for k, m in (t.get("values") or {}).items():
        c = cm.get(k, {}); rng = f"{c['ref_min']:.2f} to {c['ref_max']:.2f} (n={c['n']})" if "ref_min" in c else f"n={c.get('n', 0)}"
        rows += (f"<tr><td>{e(m['label'])}</td><td>{m['value']:.2f} {e(m['unit'])}</td><td>{'' if m.get('jitter') is None else '%.2f' % m['jitter']}</td>"
                 f"<td>{'' if m.get('sensitivity') is None else '%.2f' % m['sensitivity']}</td><td>{rng}</td><td>{names.get(c.get('status'), '')}</td></tr>")
    notes = "; ".join(t.get("notes", [])) or "none"
    return (f"<section class=card><h2>Technique measurements (Camera 1, 2-D)</h2><p class=muted>Image-plane geometry in torso lengths and degrees; "
            f"compared only with your own clips filmed from the same camera position (profile: {e(str(comp.get('profile')))}; "
            f"{comp.get('n_reference_clips', 0)} reference clips; shot used: {e(str(comp.get('shot') or 'any'))}, from {e(str(comp.get('shot_source', '')))}). "
            f"Jitter = pose noise over ±2 frames; sensitivity = change if the anchor event is off by its measured timing error. "
            f"Not validated against expert labels or motion capture.</p>"
            f"<table><tr><th>measurement</th><th>value</th><th>jitter</th><th>sensitivity</th><th>your range</th><th>comparison</th></tr>{rows}</table>"
            f"<p class=muted>Notes: {e(notes)}</p></section>")


def comparison_card(R) -> str:
    """Experimental vs deployed model on the same clip (only when --compare was used)."""
    c = R.get("shot_comparison")
    if not c: return ""
    e = html.escape
    def cell(d):
        if not d: return "<td colspan=3 class=muted>not available</td>"
        unc = "<span class=warn>uncertain</span>" if d.get("uncertain") else ("confident" if d.get("uncertain") is False else "")
        mem = (" · seeds: " + ", ".join(f"{k}={v.replace('_', ' ')}" for k, v in d["members"].items())) if d.get("members") else ""
        return f"<td><b>{e(d['shot'].replace('_', ' '))}</b></td><td>{d['score']:.2f}</td><td>{unc}<span class=muted>{e(mem)}</span></td>"
    agree = {True: "<span class=ok>same shot</span>", False: "<span class=warn>different shots</span>", None: ""}[c.get("agree")]
    return (f"<section class=card><h2>Model comparison (same clip, same pose)</h2><table><tr><th>model</th><th>shot</th><th>fused score</th><th>confidence</th></tr>"
            f"<tr><td>experimental (used for coaching)</td>{cell(c.get('experimental'))}</tr><tr><td>production (deployed)</td>{cell(c.get('production'))}</tr></table>"
            f"<p>{agree}</p><p class=muted>Production on this camera setup: {e(c.get('production_reliability', ''))}</p></section>")


def render(R: dict, out_html: Path, images: dict):
    shot = R.get("shot"); tim = R.get("timing") or {}; rel = R.get("shot_reliability") or {}
    e = html.escape
    rows = []
    for k in ("stride_init", "stride_complete", "downswing_onset", "peak_hand_speed"):
        u = (tim.get("uncertainty") or {}).get(k, {})
        f = tim.get(k)
        rows.append(f"<tr><td>{k.replace('_', ' ')}</td><td>{'frame %d' % f if f is not None else '<span class=muted>not detected</span>'}</td>"
                    f"<td>{_fmt_ms((tim.get('events_ms') or {}).get(k))}</td><td>{u.get('within', '?')} of {(tim.get('uncertainty') or {}).get('n_clips', 7)} annotated clips within 100 ms "
                    f"({u.get('detected', '?')} detected); mean error {u.get('mae_ms', '?')} ms</td>"
                    f"<td>{'used' if u.get('coaching_use') else 'shown only'}</td></tr>")
    stages = "".join(f"<tr><td>{e(k)}</td><td>{e(str(v))}</td></tr>" for k, v in (R.get("stages") or {}).items())
    ball = R.get("ball") or {}
    stmts = "".join(f"<li>{e(s)}</li>" for s in R["coaching"]["paragraphs"])
    lim = "".join(f"<li>{e(x)}</li>" for x in R.get("limitations", []))
    shot_line = "not available"
    if shot:
        shot_line = f"<b>{e(shot['shot'].replace('_', ' '))}</b> <span class=muted>(fused score {max(shot['probabilities']):.2f})</span>"
        if shot.get("uncertain"):
            shot_line += f" <span class='pill warn'>uncertain: {e('; '.join(shot.get('uncertain_reasons', [])))}</span>"
        if shot.get("model", "").startswith("candidate:"):
            shot_line += f" <span class='pill warn'>EXPERIMENTAL {e(shot['model'].split(':', 1)[1])}</span>"
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Batting Report {e(R['clip'])}</title><style>{CSS}</style></head><body><main>
<h1>Batting analysis: {e(R['clip'])}</h1><p class="muted">{e(R.get('created', ''))} · AI Cricket Coaching System v{e(str(R.get('version', '2.2')))} · Camera 1: {e(str((R.get('cam1') or {}).get('path', '')))}</p>
<section class="card"><h2>Coaching</h2><ul>{stmts}</ul>{voice_block(R)}</section>
<div class="grid">
<section class="card"><h2>Shot</h2><p>{shot_line}</p><p class="{e(rel.get('css', 'warn'))}">{e(rel.get('text', ''))}</p>{_img_tag(images.get('shot'), 'shot scores')}</section>
{comparison_card(R)}<section class="card"><h2>Ball (Camera 2)</h2><table>
<tr><td>status</td><td>{e(str(ball.get('status', 'not run')))}</td></tr><tr><td>length</td><td>{e(str(ball.get('length') or 'not available'))}</td></tr>
<tr><td>line</td><td>{e(str(ball.get('line') or 'not available'))}</td></tr><tr><td>bounce</td><td>{e(str(ball.get('bounce_frame') if ball.get('bounce_frame') is not None else 'not determined'))}</td></tr>
<tr><td>reason</td><td>{e(str(ball.get('reason', '')))}</td></tr></table>{_img_tag(images.get('trajectory'), 'trajectory')}</section></div>
<section class="card"><h2>Timing events (Camera 1)</h2><p class="muted">{e(tim.get('method', ''))}</p>
<table><tr><th>event</th><th>frame</th><th>time</th><th>measured accuracy</th><th>coaching</th></tr>{''.join(rows)}</table>
{_img_tag(images.get('timing'), 'timing signals')}{_img_tag(images.get('frames'), 'key frames')}
<p class="muted">Notes: {e('; '.join(tim.get('notes', [])) or 'none')}</p></section>
{technique_card(R)}<section class="card"><h2>Limitations</h2><ul>{lim}</ul></section>
<section class="card"><h2>Pipeline stages</h2><table>{stages}</table></section>
</main></body></html>"""
    Path(out_html).write_text(doc, encoding="utf-8")
    return out_html


def render_index(rows: list, out_html: Path, evaluation: dict | None = None):
    e = html.escape
    body = "".join(f"<tr><td><a href=\"{e(r['href'])}\">{e(r['clip'])}</a></td><td>{e(str(r.get('label') or ''))}</td><td>{e(str(r.get('shot') or 'n/a'))}</td>"
                   f"<td>{'' if r.get('correct') is None else ('<span class=ok>yes</span>' if r['correct'] else '<span class=bad>no</span>')}{' <span class=warn>(uncertain)</span>' if r.get('uncertain') else ''}</td>"
                   f"<td>{e(str(r.get('production_shot') or ''))}</td>"
                   f"<td>{e(str(r.get('peak')))}</td><td>{e(r.get('status', ''))}</td></tr>" for r in rows)
    ev = ""
    if evaluation:
        warn = f"<p class=bad><b>{e(evaluation['WARNING'])}</b></p>" if evaluation.get("WARNING") else ""
        summ = (f"<p>Model: {e(str(evaluation.get('model', '')))} · balanced accuracy {evaluation.get('balanced_accuracy', 0):.2f} "
                f"(chance 0.33) · accuracy {evaluation.get('accuracy', 0):.2f} · n = {evaluation.get('n')}</p>")
        pc = evaluation.get("production_same_clips")
        if pc:
            summ += (f"<p>Production on the same clips: balanced accuracy {pc.get('balanced_accuracy', 0):.2f} · accuracy {pc.get('accuracy', 0):.2f} · n = {pc.get('n')}</p>")
        ev = ("<section class=card><h2>Shot evaluation on these clips (labels from file names)</h2>" + warn + summ +
              "<pre>" + e(json.dumps(evaluation, indent=1)) + "</pre></section>")
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Batting Reports</title><style>{CSS}</style></head><body><main><h1>Batch results</h1>
<section class="card"><table><tr><th>clip</th><th>label (file name)</th><th>predicted shot</th><th>correct</th><th>production (if compared)</th><th>peak hand speed (frame)</th><th>stages</th></tr>{body}</table></section>{ev}
</main></body></html>"""
    Path(out_html).write_text(doc, encoding="utf-8"); return out_html
