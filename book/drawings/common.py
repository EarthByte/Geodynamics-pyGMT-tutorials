"""
What the drawings have in common: their size, their letters and their colours.

A drawing is made at the size at which it is printed, so its letters are as large as they
look: 8 to 9 points. `TEXT` is the width of the column of text, `FULL` that of the page
with its margin, both in centimetres.
"""

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from geodynkit import plotting  # noqa: E402
from geodynkit.plotting import LINES  # noqa: E402

TEXT, FULL = 12.4, 17.1
BLUE, ORANGE, GREEN, RED, PINK = LINES
INK, GREY, PALE = "#1f2328", "#5b6570", "#d5dade"
HOT, WARM, COLD = "#b81c14", "#f0a35e", "#2f6fa8"
WATER, SEDIMENT, UPPER_CRUST, LOWER_CRUST, PLATE, MANTLE = "#a9d3ea", "#e8d8a8", "#d9b382", "#b98d62", "#9fb3a5", "#e8a27c"

for font in (pathlib.Path(__file__).resolve().parent.parent / "fonts").glob("Source*.ttf"):
    font_manager.fontManager.addfont(str(font))
STYLE = {"font.family": "Source Sans 3", "font.size": 8.6, "axes.labelsize": 8.6, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
         "legend.fontsize": 8.2, "axes.linewidth": 0.7, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
         "xtick.color": GREY, "ytick.color": GREY, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "lines.linewidth": 1.5,
         "mathtext.fontset": "custom", "mathtext.rm": "Source Sans 3", "mathtext.it": "Source Sans 3:italic",
         "mathtext.bf": "Source Sans 3:bold", "mathtext.fallback": "stixsans", "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False}


def figure(width, height, rows=1, columns=1, **more):
    """A figure and its axes; `width` and `height` in centimetres."""
    plt.rcParams.update(STYLE)
    return plt.subplots(rows, columns, figsize=(width / 2.54, height / 2.54), layout="constrained", **more)


def bare(ax, xlim, ylim, equal=False):
    """An axis without a frame, to draw in."""
    ax.set(xlim=xlim, ylim=ylim)
    ax.set_axis_off()
    if equal:
        ax.set_aspect("equal")


def arrow(ax, start, end, colour=INK, width=1.3, head=8, style="-|>", **more):
    ax.annotate("", end, start, arrowprops=dict(arrowstyle=style, color=colour, lw=width, mutation_scale=head, shrinkA=0, shrinkB=0, **more))


def letters(axes, notes=None):
    """a, b, c ... at the upper left of the panels, with a few words if there are any."""
    plotting.letter(axes, notes)
    for ax in np.ravel(axes):
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=8.8, color=INK, pad=5)


def save(fig, path):
    """Check that no words run into each other or are too small, and write the file."""
    fig.canvas.draw()
    plotting.check_text(fig, min_points=7.5)
    fig.savefig(path)
    plt.close(fig)
