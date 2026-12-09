"""Shared look of the Phase II figures (AI-aided pair): one palette, one title style, one save function.

Colour is used for one job per figure:
  identity   BLUE, ORANGE, AQUA   at most three series, always also labelled in words
  amount     SEQ                  one hue, light = little, dark = much
  verdict    GOOD, BAD            only where the colour means correct / wrong
  context    GRAY                 everything that is not the point of the figure
The three identity colours were checked for colour-blind separation (all pairs, protan/deutan) before use.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIGURES = Path(__file__).resolve().parent / "figures"

INK, INK2 = "#191919", "#666666"          # text
GRID, AXIS = "#e7e7e7", "#c2c2c2"         # hairlines
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GOOD, BAD = "#0aac23", "#dc3c3d"
GRAY, GRAY_DARK = "#c9ccd1", "#8a8f98"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
MONO = "DejaVu Sans Mono"                 # ships with matplotlib, so expressions look the same everywhere


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS, "axes.linewidth": 1,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False,
    })


def finish(fig, name, title, subtitle=None, right=1.0, bottom=0.0):
    """Write the finding as the title (plus an explanatory line or two), save to figures/<name>.png and show.
    right < 1 leaves room for labels at the line ends, bottom > 0 for a legend below the plots."""
    h = fig.get_figheight()
    n_sub = subtitle.count("\n") + 1 if subtitle else 0
    fig.tight_layout(rect=(0, bottom, right, 1 - (0.62 + 0.26 * n_sub) / h))
    head = [fig.text(0.012, 1 - 0.26 / h, title, ha="left", va="center", fontsize=13.5, fontweight="bold", color=INK)]
    if subtitle:
        head.append(fig.text(0.012, 1 - 0.5 / h, subtitle, ha="left", va="top", fontsize=9.5, color=INK2, linespacing=1.35))
    fig.canvas.draw()
    for text in head:                                    # other machines have other fonts: shrink a line that would not fit
        width = text.get_window_extent().width
        if width > 0.975 * fig.bbox.width:
            text.set_fontsize(text.get_fontsize() * 0.975 * fig.bbox.width / width)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.show()


def stage_bands(ax, y=0.95):
    """Decoration for the 7-stage x-axis: a hairline between encoder stages (0-3) and decoder stages (4-6)."""
    ax.axvline(3.5, color=AXIS, lw=1, zorder=1)
    ax.text(1.5, y, "encoder", ha="center", va="center", color=INK2, fontsize=9, transform=ax.get_xaxis_transform())
    ax.text(5, y, "decoder, before it writes\nthe first character", ha="center", va="center", color=INK2, fontsize=9,
            transform=ax.get_xaxis_transform(), linespacing=1.15)
    ax.grid(axis="x", visible=False)


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}%"


def end_label(ax, x, y, text, color, dy=0, **kw):
    """Label a line at its right end: a dot in the series colour, the words in normal ink."""
    ax.plot([x], [y], "o", ms=7, color=color, mec="white", mew=1.5, zorder=5, clip_on=False)
    ax.annotate(text, (x, y), xytext=(9, dy), textcoords="offset points", va="center", fontsize=9, color=INK,
                annotation_clip=False, **kw).set_in_layout(False)
