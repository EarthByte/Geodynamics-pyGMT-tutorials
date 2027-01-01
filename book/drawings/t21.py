"""Drawings for T21: a rift that is pushed together again."""

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

ROOT = "#e7b184"
OLD = ["#b98a62", "#d2a679"]                    # the layers that were laid down while the rift opened
FLAT = ["#b7c9dc", "#dbe5ee", "#8fb0cc"]        # the layers that were laid over it later


def t21_fault():
    """One fault, twice used."""
    fig, axes = figure(FULL, 5.4, 1, 3)
    slope = np.tan(np.radians(62))
    for ax, stage in zip(axes, range(3)):
        bare(ax, (-1.2, 11.2), (-0.1, 8.0), equal=True)
        room = Rectangle((0, 0), 10, 8, transform=ax.transData)
        drop = (2.2, 2.2, 1.2)[stage]                       # how far the left side is down, in all

        def fault(z):
            return 5.6 - (z - 4.0) / slope

        top = 4.6                                           # surface of the old rock on the right
        right = [(fault(-1), -1), (10, -1), (10, top), (fault(top), top)]
        left = [(0, -1), (fault(-1), -1), (fault(top - drop), top - drop), (0, top - drop)]
        for block in (left, right):
            ax.add_patch(Polygon(block, fc=ROOT, ec="none", clip_path=room))
        # what filled the valley while it sank
        low = top - drop
        for k in range(4):
            z0, z1 = low + 2.2 * k / 4, low + 2.2 * (k + 1) / 4
            ax.add_patch(Polygon([(0, z0), (fault(z0), z0), (fault(z1), z1), (0, z1)], fc=OLD[k % 2], ec="none"))
        if stage:
            x = np.linspace(0, 10, 300)
            step = (2.2 - drop) / (1 + np.exp((x - fault(top) + 0.25) / 0.42))
            ax.fill_between(x, top, top + step, color=FLAT[0], lw=0, zorder=0)
            for k, colour in enumerate(FLAT):
                ax.fill_between(x, top + step + 0.8 * k, top + step + 0.8 * (k + 1), color=colour, lw=0)
            ax.plot(x, top + step + 2.4, color=INK, lw=1.2)
        ends = np.array([0.0, top + (2.2 - drop) * 0.6])
        ax.plot(fault(ends), ends, color=RED, lw=2)
        if stage == 0:
            for way, place in ((-1, -0.1), (1, 10.1)):
                arrow(ax, (place, 2.4), (place + 1.1 * way, 2.4), INK, width=2)
        if stage == 2:
            for way, place in ((1, -1.2), (-1, 11.2)):
                arrow(ax, (place, 2.4), (place + 1.1 * way, 2.4), INK, width=2)
        if stage != 1:
            start = np.array([fault(2.9) - 0.75, 2.9 if stage == 0 else 1.7])
            along = np.array([1 / slope, -1.0]) / np.hypot(1, 1 / slope) * 1.3 * (1 if stage == 0 else -1)
            arrow(ax, tuple(start), tuple(start + along), INK, width=1.5)
    letters(axes, ["pulled apart", "at rest, buried", "pushed together"])
    return fig


def t21_cube():
    """Eight models as the corners of a cube."""
    fig, ax = figure(TEXT, 6.4)
    bare(ax, (-2.35, 5.9), (-0.95, 4.35), equal=True)
    share = {(0, 0, 0): 73, (0, 0, 1): 26, (0, 1, 0): 65, (0, 1, 1): 4, (1, 0, 0): 72, (1, 0, 1): 31, (1, 1, 0): 73, (1, 1, 1): 28}    # filled, waited, healed

    def place(filled, waited, healed):
        return 3.0 * healed + 1.35 * filled, 2.4 * waited + 1.0 * filled

    for a in share:
        for axis in range(3):
            if a[axis] == 0:
                b = tuple(1 if i == axis else v for i, v in enumerate(a))
                start, end = np.array(place(*a)), np.array(place(*b))
                gap = 0.4 * (end - start) / np.hypot(*(end - start))
                ax.plot(*zip(start + gap, end - gap), color=GREY, lw=1.2, zorder=1)
    for corner, value in share.items():
        x, y = place(*corner)
        ax.add_patch(Circle((x, y), 0.36, fc=RED if value > 50 else BLUE, ec="none", zorder=2))
        ax.text(x, y, f"{value}", color="white", ha="center", va="center", zorder=3)
    ax.text(0.0, -0.72, "weak faults", ha="center", va="center", color=RED)
    ax.text(3.0, -0.72, "healed faults", ha="center", va="center", color=BLUE)
    ax.text(-0.48, 0.0, "pushed at once", ha="right", va="center")
    ax.text(-0.48, 2.4, "after 100 Myr", ha="right", va="center")
    ax.text(4.82, 1.0, "filled", va="center")
    ax.text(3.48, 0.0, "empty", va="center")
    return fig
