"""Look of the figures. One colour per letter, the same in the figures, the slides and explorer.html:
blue = the renamed letter a, orange = x, green = the other letter of the input (y or b).

Every figure is drawn at the size it has on a 16:9 slide (13.33 in wide), so the type keeps its size there."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Polygon

FIGURES = Path(__file__).resolve().parent / "figures"
PANEL = (6.67, 4.3)                      # one panel beside its explanation: 960 x 620 px of a 1920 x 1080 slide
BASE, NOTE, TICK = 20, 18, 18            # points: names and axis titles, notes, tick labels (18 is the floor on a slide)

INK, INK2, INK3 = "#13233A", "#4A5A6E", "#647387"          # text, softer text, quiet text and axes
PAPER, MIST, LINE = "#FBFCFD", "#EEF2F6", "#D5DDE5"        # slide background, panels, hairlines
LETTER, HABIT, PARTNER, OTHER = "#257DE0", "#E8651F", "#00A383", "#9AA5B1"    # a, x, the other letter, anything else
TINT = {LETTER: "#E6F0FC", HABIT: "#FCEBE0", PARTNER: "#E0F4EF"}              # the same hues, as backgrounds
DARK = {LETTER: "#1559B3", HABIT: "#B9480C", PARTNER: "#00775F"}              # the same hues, for text


def setup():
    """Matplotlib settings shared by all figures."""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in ("Inter", "Helvetica Neue", "Arial") if name in installed), "DejaVu Sans")
    plt.rcParams.update({
        "figure.figsize": PANEL, "figure.dpi": 72, "savefig.dpi": 288,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "font.family": family,
        "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE, "legend.fontsize": NOTE,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK3, "ytick.color": INK3,
        "axes.edgecolor": INK3, "axes.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 5, "ytick.major.size": 5, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
        "xtick.major.pad": 6, "ytick.major.pad": 6, "axes.labelpad": 8,
        "lines.linewidth": 3, "legend.frameon": False,
    })


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}%"


def decision_plot(ax, before, after, other, limits, names, ylabel=None):
    """The decision plot. Each run is (a ahead of x, a ahead of the other letter, what is written), one entry per case.
    `before` is drawn as rings and `after` as dots, named by `names` above the plot; an arrow leads from the middle
    of one cloud to the middle of the other. `other` is the other letter of the run drawn as dots."""
    (x0, x1), (y0, y1) = limits
    low = min(x0, y0)
    regions = [(LETTER, [(0, 0), (x1, 0), (x1, y1), (0, y1)]),                        # a ahead of both: a is written
               (HABIT, [(0, 0), (0, y1), (x0, y1), (x0, y0), (low, low)]),            # x ahead of a and of the other
               (PARTNER, [(0, 0), (low, low), (x0, y0), (x1, y0), (x1, 0)])]          # the other letter ahead of both
    for colour, corners in regions:
        ax.add_patch(Polygon(corners, closed=True, facecolor=TINT[colour], edgecolor="none", zorder=0))
    for (xa, ya), (xb, yb) in [((0, 0), (x1, 0)), ((0, 0), (0, y1)), ((0, 0), (low, low))]:
        ax.plot([xa, xb], [ya, yb], color="white", lw=3, zorder=1, solid_capstyle="butt")
    colour_of = {"a": LETTER, "x": HABIT, other: PARTNER}
    for (u, v, top), ring in [(before, True), (after, False)]:
        colours = np.array([colour_of.get(ch, OTHER) for ch in top])
        if ring:
            ax.scatter(u, v, s=20, facecolors="none", edgecolors=colours, linewidths=0.9, alpha=0.35, zorder=2)
        else:
            ax.scatter(u, v, s=17, c=colours, linewidths=0, alpha=0.6, zorder=3)
    start, end = (np.median(before[0]), np.median(before[1])), (np.median(after[0]), np.median(after[1]))
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=26, lw=2.6, color=INK, zorder=5,
                                 connectionstyle="arc3,rad=0.18", shrinkA=0, shrinkB=0))
    handles = [ax.scatter([], [], s=90, facecolors="none", edgecolors=INK2, linewidths=1.8),
               ax.scatter([], [], s=80, color=INK2, linewidths=0)]
    ax.legend(handles, names, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, borderpad=0, borderaxespad=0.35,
              handletextpad=0.25, columnspacing=1.6, fontsize=NOTE, labelcolor=INK)
    dx, dy = 0.03 * (x1 - x0), 0.035 * (y1 - y0)
    labels = [(dx, y1 - dy, "a is written", LETTER, "left", "top"),                    # the first two flank the line between them
              (-dx, y1 - dy, "x is written", HABIT, "right", "top"),
              (x1 - dx, y0 + dy, f"{other} is written", PARTNER, "right", "bottom")]
    for x, y, text, colour, ha, va in labels:
        ax.text(x, y, text, color=DARK[colour], fontsize=BASE, fontweight="semibold", ha=ha, va=va, zorder=6)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[-10, 0, 10, 20], yticks=[-10, 0, 10, 20])
    ax.set_xlabel("a ahead of x  \u2192")
    ax.set_ylabel(ylabel or f"a ahead of {other}  \u2192")
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def line_plot(ax, x, lines, gap):
    """Lines named at their right ends. `lines` = [(name, values, colour, width)]; names are kept `gap` apart."""
    for name, values, colour, width in lines:
        ax.plot(x, values, color=colour, lw=width, marker="o", ms=4 + 2 * width, mec=PAPER, mew=2, clip_on=False, zorder=3)
    order = sorted(range(len(lines)), key=lambda k: lines[k][1][-1])
    heights = [lines[k][1][-1] for k in order]
    for k in range(1, len(heights)):                                  # push names apart, from the bottom up
        heights[k] = max(heights[k], heights[k - 1] + gap)
    for k, height in zip(order, heights):
        ax.annotate(lines[k][0], (x[-1], height), xytext=(16, 0), textcoords="offset points", va="center",
                    fontsize=NOTE, color=INK, annotation_clip=False)
    ax.grid(axis="y", color=LINE, lw=1)
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def finish(fig, name):
    """Save a figure as figures/<name>.png, show it and close it."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.show()
    plt.close(fig)
