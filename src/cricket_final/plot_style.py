"""One visual style for every graph in the app, the HTML report and the study figures (24 Nov 2026).

Clean sports-performance dashboard look for thesis screenshots: light surface, recessive hairline grid, 2 px data lines,
text in neutral ink (never in the data colour), a bold left-aligned title with a muted subtitle, and units on every axis.
Style only: no function here changes data, axis limits or scales - each chart sets its own limits from its data.

Colours (validated with the dataviz palette checker: CVD and normal-vision separation pass in light mode):
  BLUE   main measured series / this clip           ORANGE  the one flagged result (off-balance finish) - always with a text label
  GREEN  second series where needed (Kalman RTS)     GREY    reference values, uncertainty, secondary marks
"""
from __future__ import annotations

SURFACE = "#ffffff"
INK = "#1d1d1b"          # titles, values
INK2 = "#52514e"         # axis labels, annotations
MUTED = "#8a8984"        # ticks, notes
GRID = "#e6e5e1"
BLUE, BLUE_LIGHT = "#2a78d6", "#b7d3f6"
ORANGE = "#eb6834"
GREEN = "#1baf7a"
GREY, GREY_DARK = "#a9a8a2", "#6b6a65"
AMBER = "#b07d00"        # 'higher than usual' (an observation, not a fault)
FONT = ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"]
DPI = 150                # sharp in the app and in a thesis screenshot


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    _plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 9,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 4,
        "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK2,
        "figure.dpi": DPI, "savefig.dpi": DPI,
    })
    return _plt


def titles(fig, ax, title, subtitle=None):
    """Bold title and muted subtitle, left-aligned with the plotting area."""
    ax.set_title("")
    x = ax.get_position().x0
    fig.text(x, 0.985, title, ha="left", va="top", fontsize=11, fontweight="bold", color=INK)
    if subtitle:
        import textwrap
        width = int((1 - x - 0.01) * fig.get_figwidth() * 15.5)          # characters that fit at 8.5 pt
        fig.text(x, 0.985 - 0.24 / fig.get_figheight(), "\n".join(textwrap.wrap(subtitle, width)), ha="left", va="top",
                 fontsize=8.5, color=INK2, linespacing=1.3)


def note(fig, text):
    """Small footnote under the plot (source / caveat)."""
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=7, color=MUTED)


def figure(w, h, left=0.09, right=0.98, top=0.80, bottom=0.17, **kw):
    """Figure with fixed margins (set BEFORE titles, so the title lines up with the plotting area)."""
    p = plt(); fig, ax = p.subplots(figsize=(w, h), **kw)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    return p, fig, ax


def save(fig, path):
    from pathlib import Path
    fig.savefig(path, facecolor=SURFACE)
    import matplotlib.pyplot as _plt
    _plt.close(fig)
    return Path(path)


def label_box():
    return dict(facecolor=SURFACE, edgecolor="none", alpha=0.9, pad=1.5)
