"""Analysis graphs (matplotlib, PNG) for the interface and the HTML report. Each graph shows only measured or estimated
quantities with their uncertainty; nothing is decorative and no model output is drawn as a probability.
24 Nov 2026: restyled with plot_style (same data, same quantities, same zero-based axes as before)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from . import plot_style as st

# kept for code that imported the old names
BLUE, GREY, ORANGE, DARK = st.BLUE, st.GREY, st.ORANGE, st.INK


def _margins(h, title_in=0.82, bottom_in=0.48):
    return dict(top=1 - title_in / h, bottom=bottom_in / h)


def timing_chart(R, path):
    """Hand-speed proxy over the clip with the estimated events and their validated typical errors."""
    t = R.get("timing") or {}; hs = t.get("hand_speed"); fps = t.get("fps")
    if not hs or not fps: return None
    y = np.array([np.nan if v is None else v for v in hs], float)
    ts = t.get("hand_speed_t_ms")
    x = np.asarray(ts, float) / 1000 if ts and len(ts) == len(y) else np.arange(len(y)) / fps
    h = 3.9; plt, fig, ax = st.figure(7.4, h, left=0.085, right=0.985, **_margins(h, title_in=1.25))
    ax.fill_between(x, 0, y, where=np.isfinite(y), color=st.BLUE, alpha=0.08, lw=0)
    ax.plot(x, y, color=st.BLUE, lw=1.8)
    U = t.get("uncertainty") or {}; ev = t.get("events_ms") or {}
    marks = [("stride_init", "Movement start", "unreliable", 307, ":"),
             ("stride_complete", "Front foot lands", "estimate", 92, "--"),
             ("peak_hand_speed", "Peak hand speed", "estimate", 167, "-")]
    for k, name, kind, dflt, ls in marks:
        v = ev.get(k)
        if v is None: continue
        err = (U.get(k) or {}).get("mae_ms", dflt) / 1000; xv = v / 1000; peak = k == "peak_hand_speed"
        if peak:
            ax.axvspan(xv - err, xv + err, color=st.BLUE, alpha=0.10, lw=0)
        ax.axvline(xv, color=st.INK if peak else st.GREY_DARK, lw=1.4 if peak else 1.0, ls=ls,
                   label=f"{name}  {xv:.2f} s  (±{err:.2f} s, {kind})")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=1, handlelength=2.2, borderaxespad=0.15, fontsize=7.6)
    ax.set_xlabel("Time in clip (s)"); ax.set_ylabel("Hand speed (torso lengths / s)")
    top = np.nanmax(y) if np.isfinite(y).any() else 1.0
    ax.set_ylim(0, top * 1.12); ax.set_xlim(x[0] if len(x) else 0, x[-1] if len(x) else 1)
    ax.grid(axis="x", visible=False)
    st.titles(fig, ax, "Movement timing estimate",
              "Hand speed through the clip. The peak marks the fastest part of the swing, not bat-ball contact. Shaded band = typical error.")
    return st.save(fig, path)


def balance_chart(R, path):
    """This clip's sideways hip movement after the shot (with its timing uncertainty) against the player's own reference clips
    (leave-one-out: the clip itself and clips that are themselves clearly off balance are not in the reference)."""
    B = R.get("balance") or {}
    if B.get("status") not in ("off_balance", "higher_than_usual", "within_usual"): return None
    vals = B.get("reference_values") or []
    v, s = float(B["value"]), float(B.get("sensitivity") or 0.0)
    h = 2.9; plt, fig, ax = st.figure(7.4, h, left=0.17, right=0.975, **_margins(h, bottom_in=0.55))
    hi = max([v + s, B["max"], *vals]) * 1.15
    YR, YC = 1.0, 0.0                                   # row of the reference shots, row of this clip
    # reference statistics as vertical guides across both rows; labels staggered so close values do not collide
    guides = [(B["median"], "median", "-"), (B["p75"], "upper quartile", "--"), (B["max"], "highest", ":")]
    last_x, level = None, 0
    for xv, lab, ls in guides:
        ax.plot([xv, xv], [YC - 0.35, YR + 0.35], color=st.GREY_DARK, lw=1.0, ls=ls, zorder=2)
        level = (level + 1) % 2 if (last_x is not None and abs(xv - last_x) < 0.12 * hi) else 0
        ax.text(xv, YR + 0.42 + 0.27 * level, lab, ha="center", va="bottom", fontsize=7.5, color=st.INK2); last_x = xv
    ax.plot([min(vals), max(vals)], [YR, YR], color=st.GRID, lw=7, solid_capstyle="round", zorder=1)
    ax.scatter(vals, np.full(len(vals), YR), s=48, color=st.GREY, edgecolor=st.SURFACE, linewidth=1.5, zorder=3)
    col = {"off_balance": st.ORANGE, "higher_than_usual": st.AMBER, "within_usual": st.BLUE}[B["status"]]
    ax.errorbar([v], [YC], xerr=[[s], [s]], fmt="o", color=col, ms=9, mec=st.SURFACE, mew=1.5, capsize=5, elinewidth=2, capthick=2, zorder=4)
    lab = {"off_balance": "above every reference shot: off-balance finish",
           "higher_than_usual": "higher than usual, within your recorded range",
           "within_usual": "within your usual range"}[B["status"]]
    right = v > 0.55 * hi
    ax.text(v + (-1 if right else 1) * (s + 0.015 * hi), YC, lab, color=st.INK, ha="right" if right else "left", va="center",
            fontsize=8.2, fontweight="bold", bbox=st.label_box(), zorder=5)
    ax.set_yticks([YR, YC]); ax.set_yticklabels([f"Your other recorded\nshots (n = {len(vals)})", "This shot"], color=st.INK, fontsize=8.5)
    ax.set_ylim(YC - 0.6, YR + 1.0); ax.spines["left"].set_visible(False); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, hi); ax.set_xlabel("Sideways hip movement in the 0.5 s after the shot (torso lengths)")
    st.titles(fig, ax, "Balance after the shot",
              "Compared with your own recorded shots (this clip left out). Error bar = how much the value changes if the shot moment is off by its typical error.")
    return st.save(fig, path)


def validation_curve_chart(cv_epochs: dict, path, model_name="five_class_v1"):
    """Cross-validated balanced accuracy per training epoch (pooled out-of-fold predictions), as recorded in
    results/diagnostics/five_class_v1_20261105/cv_epochs.json. Training-set accuracy and loss were not logged for this
    model, so they are not drawn (nothing is reconstructed)."""
    curve = np.asarray(cv_epochs["curve"], float); ep = np.arange(1, len(curve) + 1); chosen = int(cv_epochs["epoch"])
    h = 3.6; plt, fig, ax = st.figure(7.4, h, left=0.085, right=0.985, **_margins(h, bottom_in=0.62))
    chance = 1 / 5
    ax.axhline(chance, color=st.GREY, lw=1, ls="--"); ax.text(ep[0] + 0.5, chance + 0.012, "chance level (5 classes)", ha="left", va="bottom", fontsize=7.5, color=st.INK2)
    ax.plot(ep, curve, color=st.BLUE, lw=2)
    ax.axvline(chosen, color=st.INK, lw=1.1)
    ax.scatter([chosen], [curve[chosen - 1]], s=48, color=st.BLUE, edgecolor=st.SURFACE, linewidth=1.5, zorder=4)
    ax.text(chosen - 0.8, 0.30, f"epoch used for the final models: {chosen}\nsmoothed CV balanced accuracy {cv_epochs.get('smoothed_bal', float('nan')):.3f}",
            fontsize=7.8, color=st.INK, va="bottom", ha="right", bbox=st.label_box())
    ax.set_ylim(0, 1); ax.set_xlim(1, ep[-1])
    ax.set_xlabel("Training epoch"); ax.set_ylabel("Balanced accuracy (validation folds)")
    st.titles(fig, ax, f"Shot model {model_name}: cross-validated accuracy by epoch",
              "Pooled out-of-fold balanced accuracy over the cross-validation folds. Training accuracy and loss were not logged for this model.")
    st.note(fig, "Source: results/diagnostics/five_class_v1_20261105/cv_epochs.json (values as recorded; y-axis 0-1).")
    return st.save(fig, path)


def movement_chart(R, path):
    """2-D joint-angle trajectories (small multiples) and the hand path. The series drawn in blue is the one the signal plan
    selected (Kalman RTS or unfiltered); where it is filtered, the unfiltered series is drawn underneath in light grey, so the
    effect of the filter is visible. Descriptive only - the coach does not use these values."""
    M = R.get("movement") or {}
    if not M.get("available"): return None
    t = np.array([np.nan if v is None else v for v in M["t_s"]], float)
    pk = ((R.get("timing") or {}).get("events_ms") or {}).get("peak_hand_speed")
    plt = st.plt(); h = 4.6
    fig = plt.figure(figsize=(7.4, h))
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.985, top=1 - 0.95 / h, bottom=0.52 / h, wspace=0.42, hspace=0.62)
    keys = ["angle_lead_elbow", "angle_back_elbow", "angle_front_knee", "angle_back_knee"]
    arr = lambda a: np.array([np.nan if v is None else v for v in a], float)
    first = None
    for i, k in enumerate(keys):
        ax = fig.add_subplot(gs[i // 2, i % 2]); first = first or ax; m = M[k]
        if m["source"] == "filtered":
            ax.plot(t, arr(m["raw"]), color=st.GREY, lw=0.9, alpha=0.9)
        ax.plot(t, arr(m["values"]), color=st.BLUE, lw=1.6)
        if pk is not None: ax.axvline(pk / 1000, color=st.INK, lw=0.9, ls=":")
        ax.set_ylim(0, 180); ax.set_yticks([0, 90, 180])
        ax.set_title(f"{m['label']}  ·  {'Kalman RTS' if m['source'] == 'filtered' else 'unfiltered'}", fontsize=8.3, color=st.INK, loc="left", pad=4)
        if i % 2 == 0: ax.set_ylabel("Angle (°)")
        if i // 2 == 1: ax.set_xlabel("Time in clip (s)")
    hp = M["hand_path"]; ax = fig.add_subplot(gs[:, 2])
    hx, hy = arr(hp["x"]), arr(hp["y"]); rx, ry = arr(hp["raw"]["x"]), arr(hp["raw"]["y"])
    if hp["source"] == "filtered":
        ax.plot(rx, ry, color=st.GREY, lw=0.8, alpha=0.9)
    ax.plot(hx, hy, color=st.BLUE, lw=1.6)
    ok = np.where(np.isfinite(hx))[0]
    if len(ok):
        ax.scatter([hx[ok[0]]], [hy[ok[0]]], s=26, color=st.SURFACE, edgecolor=st.INK2, linewidth=1.2, zorder=4)
        ax.annotate("start", (hx[ok[0]], hy[ok[0]]), xytext=(-4, 6), textcoords="offset points", fontsize=7.5, color=st.INK2, ha="right")
    if pk is not None and len(ok):
        j = int(np.nanargmin(np.abs(t - pk / 1000)))
        if np.isfinite(hx[j]):
            ax.scatter([hx[j]], [hy[j]], s=30, color=st.INK, zorder=5)
            ax.annotate("peak hand\nspeed", (hx[j], hy[j]), xytext=(0, -9), textcoords="offset points", fontsize=7.5, color=st.INK,
                        ha="center", va="top", bbox=st.label_box())
    ax.invert_yaxis(); ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Hand path  ·  {'Kalman RTS' if hp['source'] == 'filtered' else 'unfiltered'}", fontsize=8.3, color=st.INK, loc="left", pad=4)
    ax.set_xlabel("Image x (torso lengths)"); ax.set_ylabel("Image y (torso lengths, down)")
    st.titles(fig, first, "Movement trajectories (2-D, descriptive)",
              "Blue = series used; grey = unfiltered landmarks underneath. Dotted line / black dot = peak hand speed. "
              "Image-plane angles from a front-on camera, not true joint flexion; the coach does not use them.")
    return st.save(fig, path)
