"""Drawings for the chapter on a model of one's own. Their numbers come from course/basin.py."""

import contextlib
import io
import pathlib
import re

import numpy as np
from matplotlib.patches import Rectangle

from .common import BLUE, FULL, GREEN, HOT, INK, MANTLE, ORANGE, PLATE, TEXT, WATER, arrow, bare, figure, letters

PROGRAM = pathlib.Path(__file__).resolve().parents[2] / "course" / "basin.py"


def cells():
    """The program in the pieces that the chapter shows."""
    return [cell.strip() for cell in re.split(r"^# %%\n", PROGRAM.read_text(encoding="utf-8"), flags=re.M)]


def program():
    """What its first three pieces define, without what they print."""
    names = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec("\n\n".join(cells()[:3]), names)
    return names


def own_plate():
    """A plate before it is stretched, right after it, and when it has cooled."""
    fig, axes = figure(FULL, 5.6, 1, 3, width_ratios=(3.6, 5.2, 5.2))
    for ax, wide, top, base in zip(axes, (2.2, 4.4, 4.4), (0, 0, -0.55), (-4.0, -2.0, -4.0)):
        bare(ax, (-0.75, wide + 0.75), (-5.2, 0.45), equal=True)
        ax.add_patch(Rectangle((0, -5.1), wide, 5.1 + top, fc=MANTLE, ec="none"))
        ax.add_patch(Rectangle((0, base), wide, top - base, fc=PLATE, ec="none"))
        if top < 0:
            ax.add_patch(Rectangle((0, top), wide, -top, fc=WATER, ec="none"))
            ax.text(wide / 2, top / 2, "water", ha="center", va="center")
        left, right = 0.35, 1.85                               # where 0 and 1333 degrees are
        ax.plot([left, right, right], [top, base, -5.1], color=HOT, lw=1.8)
    axes[0].text(0.62, -3.35, "plate", ha="center", va="center")
    axes[0].text(1.0, -4.62, "mantle", ha="center", va="center")
    axes[0].text(-0.12, 0, "0 km", ha="right", va="center")
    axes[0].text(-0.12, -4.0, "125 km", ha="right", va="center")
    axes[1].text(-0.12, -2.0, "62 km", ha="right", va="center")
    axes[1].text(3.1, -1.0, "thin plate", ha="center", va="center")
    axes[1].text(3.1, -3.4, "hot mantle", ha="center", va="center")
    axes[2].text(3.1, -2.3, "cold again,\nand heavier", ha="center", va="center", linespacing=1.0)
    axes[2].text(3.1, -4.62, "mantle", ha="center", va="center")
    for side in (-1, 1):
        x = 2.2 + 2.2 * side
        arrow(axes[1], (x + 0.08 * side, -1.0), (x + 0.68 * side, -1.0), INK)
    letters(axes, ["before", "stretched", "cooled"])
    return fig


def own_basin():
    """How deep the basin gets, for three plates, and the North Sea."""
    model = program()
    fig, ax = figure(TEXT, 6.4)
    t, some = np.arange(0, model["END"] + 1), np.arange(0, model["END"] + 1, 20)
    for beta, colour, name in ((1.5, BLUE, "1.5 times as long"), (2.0, GREEN, "twice as long"), (4.0, ORANGE, "4 times as long")):
        depth = model["basin"](beta) / 1e3
        ax.plot(t, depth, color=colour)
        ax.plot(some, model["exact"](beta, some) / 1e3, "o", ms=3.4, color=colour)
        ax.text(204, depth[-1], name, color=colour, ha="left", va="center")
    ax.errorbar([100], [1.25], yerr=[[0.15], [0.15]], color=INK, lw=2.2, capsize=4, capthick=1.6)
    ax.text(104.5, 1.36, "North Sea", ha="left", va="center")
    ax.set(xlim=(0, 200), ylim=(3.1, 0), xlabel="time since the stretching (Myr)", ylabel="depth (km)")
    return fig
