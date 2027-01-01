"""Drawings for T20: a wedge of sand."""

import numpy as np
from matplotlib.patches import Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

SAND, DARK, OCEAN = "#ecd19c", "#aa7042", "#cfe0ee"


def t20_plough():
    """Snow in front of a plough, and sediment in front of a continent."""
    fig, axes = figure(FULL, 5.0, 1, 2)
    a, b = axes
    bare(a, (-1.6, 12.4), (-0.75, 5.2), equal=True)
    a.add_patch(Rectangle((0, 0), 12.4, 0.75, fc="#e6eef5", ec=GREY, lw=0.8))
    a.add_patch(Polygon([(0, 0), (0, 3.7), (9.2, 0.75), (9.2, 0)], fc="#e6eef5", ec=GREY, lw=0.9))
    a.add_patch(Rectangle((0.02, 0.03), 12.36, 0.70, fc="#e6eef5", ec="none"))
    a.add_patch(Polygon([(-0.35, 0), (0, 0), (0, 4.6), (-0.55, 5.0)], fc=ORANGE, ec=INK, lw=0.9))
    a.plot([-1.6, 12.4], [0, 0], color=INK, lw=1.4)
    arrow(a, (-1.5, 2.1), (-0.5, 2.1), INK, width=2)
    a.text(2.6, 1.2, "snow", ha="center", va="center")
    a.text(0.35, 4.75, "plough", va="center")
    bare(b, (-6.2, 12.4), (-4.2, 4.2), equal=True)
    x = np.linspace(-6.2, 12.4, 200)
    base = -0.9 - 0.13 * (9.0 - x)
    b.fill_between(x, 0.0, base, where=x > 9.0, color=SAND, lw=0)
    b.fill_between(x[x >= 0], np.minimum(3.2 - 0.355 * x[x >= 0], 3.2).clip(0.0), base[x >= 0], color=SAND, lw=0)
    b.add_patch(Polygon([(-6.2, 3.6), (-1.5, 3.4), (0, 3.2), (0, float(np.interp(0, x, base))), (-6.2, float(base[0]))], fc="#e7b184", ec=GREY, lw=0.8))
    b.fill_between(x, 3.2, np.where(x < 0, 3.2, (3.2 - 0.355 * x).clip(0.0)), where=x >= 0, color=OCEAN, lw=0)
    b.fill_between(x, base, base - 1.2, color=GREY, alpha=0.65, lw=0)
    b.plot(x, base, color=RED, lw=2)
    for foot, top in ((3.2, 5.3), (5.3, 7.1), (7.0, 8.4)):
        b.plot([foot, top], [np.interp(foot, x, base), max(3.2 - 0.355 * top, 0)], color=INK, lw=1)
    arrow(b, (12.0, -2.35), (8.9, -2.75), INK, width=2)
    b.text(-3.4, 1.2, "continent", ha="center", va="center")
    b.text(1.95, 0.5, "sediment", ha="center", va="center")
    b.text(8.6, 2.2, "sea", ha="center", va="center")
    letters(axes, ["snow in front of a plough", "sediment in front of a continent"])
    return fig


def t20_critical():
    """Too flat, just right, too steep."""
    fig, axes = figure(FULL, 3.6, 1, 3)
    for ax, high, name in zip(axes, (1.35, 2.3, 3.5), ("flat", "critical", "steep")):
        bare(ax, (-0.7, 10.6), (-0.7, 4.0), equal=True)
        ax.add_patch(Polygon([(0, 0), (0, high), (9.4, 0)], fc=SAND, ec=GREY, lw=0.9))
        ax.plot([-0.7, 10.6], [0, 0], color=INK, lw=1.4)
        ax.plot([0, 0], [0, 3.9], color=INK, lw=3.2)
        surface = lambda x: high * (1 - x / 9.4)
        if name == "flat":
            for foot, way in ((0.7, 1), (2.4, 1)):
                top = foot + 1.7
                ax.plot([foot, top], [0, surface(top)], color=RED, lw=1.8)
            arrow(ax, (1.7, 1.75), (1.7, 3.1), INK, width=1.6)
        elif name == "critical":
            for foot in (0.8, 2.6, 4.4, 6.2):
                top = foot + 2.4 * (1 - foot / 9.4)
                ax.plot([foot, top], [0, surface(top)], color=RED, lw=1.1, ls=(0, (3, 2)))
        else:
            ax.plot([9.4, 10.5], [0.0, 0.0], color=RED, lw=2.4)
            arrow(ax, (3.4, 0.75), (6.0, 0.75), INK, width=1.8)
    letters(axes, ["too flat: it breaks", "critical", "too steep: it slides"])
    return fig
