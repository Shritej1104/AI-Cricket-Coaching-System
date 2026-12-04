"""Session analytics over several analysed clips (16 Nov 2026).

Everything here is a summary of per-clip results that already carry their own evidence tags:
  * shot distribution = counts of MODEL PREDICTIONS (not ground-truth shot frequency), shown as a bar chart (24 Nov 2026; was a pie chart) and a table,
    split into confident and uncertain predictions;
  * pose tracking: clips where too few pose frames were found;
  * balance: the leave-one-out balance result of each clip where it could be assessed;
  * movement timing: the hand-speed-peak estimate per clip and its quality warnings. The time inside a clip depends on when
    recording started, so it is NOT compared across clips; the estimated interval from front-foot landing to peak hand speed
    is shown where both events were found (typical error about 0.19 s if the two event errors are independent - an
    estimate, not validated as an interval).
No improvement trend is computed: clips carry no reliable date/order information and there are too few of them.
"""
from __future__ import annotations
import html
from pathlib import Path
import numpy as np

CLASSES = ["cover", "pull", "square_cut", "straight", "defense"]
NAMES = {"cover": "Cover drive", "pull": "Pull shot", "square_cut": "Square cut", "straight": "Straight drive", "defense": "Defensive shot"}
INTERVAL_ERR_S = round(float(np.hypot(0.092, 0.167)), 2)      # stride complete MAE (92 ms) and peak MAE (167 ms), if independent


def clip_row(R: dict) -> dict:
    sh = R.get("shot") or {}; tim = R.get("timing") or {}; ms = tim.get("events_ms") or {}; B = R.get("balance") or {}
    pose = R.get("pose") or {}
    pk, sc = ms.get("peak_hand_speed"), ms.get("stride_complete")
    return dict(clip=R.get("clip"), shot=sh.get("shot"), uncertain=bool(sh.get("uncertain")) if sh else None,
                top=round(max(sh.get("probabilities") or [0]), 2) if sh else None,
                pose_valid=pose.get("valid"), pose_frames=pose.get("frames"), tracking_ok=bool(sh),
                balance=B.get("status"), balance_value=B.get("value"),
                peak_s=None if pk is None else round(pk / 1000, 2), peak_quality=(tim.get("peak_quality") or {}).get("level"),
                land_to_peak_s=None if (pk is None or sc is None) else round((pk - sc) / 1000, 2),
                coach=(R.get("coach") or {}).get("status"), source=R.get("source"))


def summarise(results: list) -> dict:
    rows = [clip_row(R) for R in results]
    pred = [r for r in rows if r["shot"]]
    dist = {c: dict(total=sum(r["shot"] == c for r in pred), confident=sum(r["shot"] == c and not r["uncertain"] for r in pred),
                    uncertain=sum(r["shot"] == c and r["uncertain"] for r in pred)) for c in CLASSES}
    bal = {s: sum(r["balance"] == s for r in rows) for s in ("off_balance", "higher_than_usual", "within_usual", "cannot_assess")}
    lp = [r["land_to_peak_s"] for r in rows if r["land_to_peak_s"] is not None and r["land_to_peak_s"] >= 0]
    n_out_of_order = sum(1 for r in rows if r["land_to_peak_s"] is not None and r["land_to_peak_s"] < 0)
    return dict(n=len(rows), n_predicted=len(pred), n_tracking_failed=sum(not r["tracking_ok"] for r in rows),
                n_confident=sum(not r["uncertain"] for r in pred), n_uncertain=sum(r["uncertain"] for r in pred),
                distribution=dist, balance=bal, n_peak_found=sum(r["peak_s"] is not None for r in rows),
                n_peak_reduced=sum(r["peak_quality"] == "reduced" for r in rows),
                land_to_peak=dict(n=len(lp), n_out_of_order=n_out_of_order, median_s=None if not lp else round(float(np.median(lp)), 2),
                                  min_s=None if not lp else min(lp), max_s=None if not lp else max(lp), typical_error_s=INTERVAL_ERR_S),
                rows=rows)


def distribution_chart(S: dict, path) -> Path | None:
    """Predicted shot types over the session as horizontal bars (count per class, split into confident and uncertain
    predictions). MODEL PREDICTIONS, not ground truth. 24 Nov 2026: bars replace the pie chart - with five classes of
    similar size, lengths on one common axis are easier to compare than slice angles; the counts are the same."""
    data = [(NAMES[c], S["distribution"][c]["confident"], S["distribution"][c]["uncertain"]) for c in CLASSES]
    n = sum(a + b for _, a, b in data)
    if not n: return None
    from . import plot_style as st
    rows = [d for d in data if d[1] + d[2] > 0] or data
    h = 0.9 + 0.42 * len(rows)
    h += 0.3; plt, fig, ax = st.figure(6.6, h, left=0.20, right=0.93, top=1 - 0.95 / h, bottom=0.45 / h)
    y = np.arange(len(rows))[::-1]
    conf = np.array([r[1] for r in rows]); unc = np.array([r[2] for r in rows])
    ax.barh(y, conf, height=0.55, color=st.BLUE, label="confident prediction")
    ax.barh(y, unc, left=conf, height=0.55, color=st.BLUE_LIGHT, hatch="////", edgecolor=st.SURFACE, linewidth=0, label="uncertain prediction")
    for yy, a, b in zip(y, conf, unc):
        ax.text(a + b + 0.06 * max(1, (conf + unc).max()) / 3, yy, f"{a + b}  ({100 * (a + b) / n:.0f} %)", va="center", fontsize=8, color=st.INK)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], color=st.INK2, fontsize=8.5)
    ax.set_xlim(0, (conf + unc).max() * 1.25); ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", visible=False); ax.set_xlabel("Number of clips")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handlelength=1.4, borderaxespad=0.2)
    st.titles(fig, ax, f"Predicted shot types across {n} clip{'s' if n != 1 else ''}", "Model predictions, not ground-truth shot frequency.")
    return st.save(fig, path)


distribution_pie = distribution_chart          # old name kept so existing callers keep working


def _fmt(x, f):
    return "-" if x is None else format(x, f)


def session_html(S: dict) -> str:
    e = html.escape
    if not S["n"]: return "<p>No clips analysed yet.</p>"
    d = S["distribution"]; npred = max(S["n_predicted"], 1)
    trs = "".join(f"<tr><td>{e(NAMES[c])}</td><td>{d[c]['total']}</td><td>{100 * d[c]['total'] / npred:.0f} %</td>"
                  f"<td>{d[c]['confident']}</td><td>{d[c]['uncertain']}</td></tr>" for c in CLASSES)
    rows = []
    for r in S["rows"]:
        call = "uncertain" if r["uncertain"] else ("confident" if r["shot"] else "-")
        peak = _fmt(r["peak_s"], ".2f") + (" s" if r["peak_s"] is not None else "") + (" (check)" if r["peak_quality"] == "reduced" else "")
        l2p = _fmt(r["land_to_peak_s"], "+.2f") + (" s" if r["land_to_peak_s"] is not None else "") + \
              (" (events out of order - unreliable)" if (r["land_to_peak_s"] or 0) < 0 else "")
        bal = str(r["balance"] or "-").replace("_", " ")
        rows.append(f"<tr><td>{e(str(r['clip']))}</td><td>{e(NAMES.get(r['shot'], 'not recognised'))}</td><td>{call}</td>"
                    f"<td>{r['pose_valid']}/{r['pose_frames']}</td><td>{e(bal)}</td><td>{peak}</td><td>{l2p}</td></tr>")
    b = S["balance"]; lp = S["land_to_peak"]
    lp_txt = ("not available (front-foot landing and peak both found in no clip)" if not lp["n"] else
              f"median {lp['median_s']:+.2f} s over {lp['n']} clip(s), range {lp['min_s']:+.2f} to {lp['max_s']:+.2f} s")
    return (f"<div class='tm'><p><b>{S['n']} clip(s) analysed</b> · shot recognised in {S['n_predicted']} · "
            f"too few pose frames in {S['n_tracking_failed']} · confident predictions {S['n_confident']}, uncertain {S['n_uncertain']}.</p>"
            "<h4>Predicted shots (MODEL PREDICTIONS - not ground truth)</h4>"
            f"<table><tr><th>Shot</th><th>Predicted</th><th>Share</th><th>Confident</th><th>Uncertain</th></tr>{trs}</table>"
            "<h4>Balance after the shot (MEASURED, only where it could be assessed)</h4>"
            f"<p>Off-balance finish: {b['off_balance']} · higher than usual: {b['higher_than_usual']} · within usual range: {b['within_usual']} · "
            f"not assessed: {b['cannot_assess']}</p>"
            "<h4>Movement timing (ESTIMATE)</h4>"
            f"<p>Hand-speed peak found in {S['n_peak_found']} clip(s); {S['n_peak_reduced']} with a quality warning. "
            f"Front-foot landing to fastest hands: {lp_txt}"
            + (f"; {lp['n_out_of_order']} clip(s) left out because the detected landing came after the fastest hands" if lp["n_out_of_order"] else "")
            + f" (typical error about ±{lp['typical_error_s']:.2f} s per clip; an estimate, "
            "not validated as an interval). Bat-ball contact is not detected, so early/late is not assessed. The time of the peak inside "
            "each clip depends on when the recording started and is not compared between clips.</p>"
            "<h4>Clips</h4><table><tr><th>Clip</th><th>Predicted shot</th><th>Call</th><th>Pose frames</th><th>Balance</th>"
            f"<th>Hands fastest</th><th>Landing to fastest</th></tr>{''.join(rows)}</table>"
            "<p class='muted'>No improvement trend is shown: there is no reliable order or date for these clips and too few of them.</p></div>")
