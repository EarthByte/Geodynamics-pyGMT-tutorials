"""Drawings for T12: one rift or many."""

import numpy as np
from matplotlib.patches import Polygon

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

ROOT, MANTLE = "#e7b184", "#c9cfd4"


def t12_styles():
    """A narrow rift and a wide one."""
    fig, axes = figure(FULL, 5.0, 1, 2)
    x = np.linspace(0, 400, 1601)
    for ax, wide in zip(axes, (False, True)):
        bare(ax, (-34, 434), (62, -14))
        if wide:
            crests = np.linspace(40, 360, 11)                # a fault begins at every crest, and the next block leans on it
            corners = [(0, 0.5), (24, 0.5)] + [corner for l in crests[:-1] for corner in ((l, -2.4), (l + 4.5, 5.0))] + [(360, 0.5), (400, 0.5)]
            surface = np.interp(x, *zip(*corners))
            moho = 35 - 3.5 * np.exp(-((x - 200) / 150) ** 4)
        else:
            off = np.abs(x - 200)
            surface = np.where(off > 26, -3.2 * np.exp(-(off - 26) / 34), np.clip(-3.2 + 1.8 * (26 - off), None, 9.0))
            moho = 38 - 14 * np.exp(-((x - 200) / 38) ** 2)
        ax.fill_between(x, moho, 62, color=MANTLE, lw=0)
        ax.fill_between(x, surface, moho, color=ROOT, lw=0)
        ax.plot(x, moho, color=GREY, lw=1)
        ax.plot(x, surface, color=INK, lw=1.3)
        faults = [(l, l + 12) for l in np.linspace(40, 360, 11)[:-1]] if wide else [(174, 191), (226, 209)]
        for top, foot in faults:
            ax.plot([top, foot], [-2.4 if wide else -3.2, 17.3 if wide else 27.4], color=RED, lw=1.4)
        for place, way in ((-4, -1), (404, 1)):
            arrow(ax, (place, 20), (place + 28 * way, 20), INK, width=1.5)
        ax.text(12, 26, "crust", va="center")
        ax.text(12, 52, "mantle", va="center")
    letters(axes, ["one rift", "many small ones"])
    return fig


def t12_cost():
    """The force it takes to pull each plate apart, evenly and in one zone."""
    fig, ax = figure(TEXT, 5.4)
    names = ("thin\nand cold", "thick\nand cold", "thin\nand hot", "thick\nand hot")
    even, zone = (21.2, 56.7, 5.9, 10.4), (14.2, 35.4, 6.5, 12.1)            # section 2 of the notebook
    place = np.arange(4)
    ax.bar(place - 0.18, even, 0.34, color=GREY, alpha=0.55)
    ax.bar(place + 0.18, zone, 0.34, color=ORANGE)
    for k in range(4):
        ax.text(k - 0.18, even[k] + 1.2, f"{even[k]:.1f}", ha="center", va="bottom", color=GREY)
        ax.text(k + 0.18, zone[k] + 1.2, f"{zone[k]:.1f}", ha="center", va="bottom", color=ORANGE)
    ax.text(2.05, 53, "stretched evenly", color=GREY, va="center")
    ax.text(2.05, 45, "in one weakened zone", color=ORANGE, va="center")
    ax.set(xticks=place, ylabel="force (TN/m)", ylim=(0, 64), xlim=(-0.55, 3.55))
    ax.set_xticklabels(names, linespacing=0.9)
    ax.tick_params(axis="x", length=0)
    return fig


def t12_walk():
    """How the two hot plates move across the map while they are stretched."""
    fig, ax = figure(TEXT, 6.4)
    ax.axvspan(470, 575, color=BLUE, alpha=0.16, lw=0)
    ax.axvspan(575, 625, color=GREY, alpha=0.12, lw=0)
    ax.axvspan(625, 730, color=RED, alpha=0.13, lw=0)
    ax.text(480, 47.4, "one rift", color=BLUE, va="center")
    ax.text(722, 47.4, "many", color=RED, ha="right", va="center")
    for path, name in ((((700, 30), (667, 25.7), (578, 21.1)), "thin plate"), (((700, 45), (696, 38.6), (671, 31.9)), "thick plate")):
        for start, end in zip(path[:-1], path[1:]):
            arrow(ax, start, end, INK, width=1.6)
        ax.plot(*zip(*path), "o", color=INK, ms=5)
    ax.text(682, 23.6, "thin plate", va="center")
    ax.text(690, 42.2, "thick plate", ha="right", va="center")
    for (t, c), when in (((700, 30), "start"), ((667, 25.7), "12 Myr"), ((578, 21.1), "26 Myr")):
        ax.annotate(when, (t, c), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom", color=GREY)
    ax.set(xlabel="temperature at the Moho (°C)", ylabel="thickness of the crust (km)", xlim=(470, 730), ylim=(18, 49.5))
    return fig
