"""Drawings for T19: a plateau that flows, or not."""

import numpy as np
from matplotlib.patches import Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

ROOT, MANTLE = "#e7b184", "#c9cfd4"


def t19_margins():
    """A plateau in front of a cold lowland and of a hot one."""
    fig, axes = figure(FULL, 5.4, 1, 2)
    x = np.linspace(0, 420, 600)
    for ax, wide in zip(axes, (14.0, 62.0)):
        bare(ax, (-4, 424), (86, -15))
        step = 1 / (1 + np.exp((x - (150 if wide < 20 else 200)) / (wide / 2.2)))
        height = 6.3 if wide < 20 else 4.6
        surface, moho = -height * step, 35 + (31 if wide < 20 else 27) * step
        ax.fill_between(x, moho, 86, color=MANTLE, lw=0)
        ax.fill_between(x, surface, moho, color=ROOT, lw=0)
        molten = (31 if wide < 20 else 27) * step ** (1.0 if wide < 20 else 0.6)         # it thins out towards the lowland
        ax.fill_between(x, moho - molten, moho, color=RED, alpha=0.38, lw=0)
        ax.plot(x, surface, color=INK, lw=1.4)
        ax.plot(x, moho, color=GREY, lw=1)
        if wide > 20:
            for z in (36, 45):
                arrow(ax, (150, z), (232, z - 5), RED, width=1.8)
            ax.text(352, 16, "hot and soft", ha="center", va="center")
        else:
            ax.add_patch(Rectangle((192, 1.2), 228, 32.6, fc=BLUE, alpha=0.28, ec="none"))
            ax.text(306, 16, "cold and strong", ha="center", va="center")
        ax.text(66, 14, "plateau", ha="center", va="center")
        ax.text(66, 48, "partly molten", ha="center", va="center")
    letters(axes, ["cold lowland: a steep edge", "hot lowland: a long slope"])
    return fig


def t19_channel():
    """A channel has a roof and a floor."""
    fig, axes = figure(FULL, 5.0, 1, 2)
    z = np.linspace(0, 1, 200)
    for ax, floor in zip(axes, (True, False)):
        bare(ax, (0, 10), (3.05, -0.45))
        ax.add_patch(Rectangle((0, 0), 10, 1, fc=ROOT, ec="none"))
        ax.add_patch(Rectangle((0, 1), 10, 1, fc=RED, alpha=0.38, ec="none"))
        ax.add_patch(Rectangle((0, 2), 10, 1.05, fc=MANTLE if floor else "#e4e0dc", ec="none"))
        start = 4.2
        if floor:
            speed = 4 * 3.6 * z * (1 - z)
            ax.plot(start + speed, 1 + z, color=INK, lw=2)
            ax.plot([start, start], [0, 1], color=INK, lw=2)
            ax.plot([start, start], [2, 3.05], color=INK, lw=2)
            lengths = [(level, 4 * 3.6 * level * (1 - level), 1 + level) for level in (0.17, 0.33, 0.5, 0.67, 0.83)]
        else:
            deep = np.linspace(1, 3.05, 200)
            speed = 2.9 * (1 - np.exp(-(deep - 1) / 0.75))
            ax.plot(start + speed, deep, color=INK, lw=2)
            ax.plot([start, start], [0, 1], color=INK, lw=2)
            lengths = [(None, 2.9 * (1 - np.exp(-(level - 1) / 0.75)), level) for level in (1.25, 1.5, 1.75, 2.0, 2.3, 2.6, 2.9)]
        for _, long, level in lengths:
            arrow(ax, (start, level), (start + long, level), INK, width=1.2, head=8)
        ax.text(0.25, 0.5, "upper crust", va="center")
        ax.text(0.25, 1.5, "weak lower crust", va="center")
        ax.text(0.25, 2.55, "strong mantle" if floor else "mantle, just as weak", va="center")
    letters(axes, ["a roof and a floor", "a roof, no floor"])
    return fig
