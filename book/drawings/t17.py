"""Drawings for T17: what holds a mountain belt up."""

import numpy as np
from matplotlib.patches import Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

ROOT, MANTLE = "#e7b184", "#c9cfd4"


def bend(x, load, stiffness, push=0.0, restore=1.0):
    """Deflection of a plate under a load, by adding up cosines."""
    k = 2 * np.pi * np.fft.rfftfreq(x.size, x[1] - x[0])
    return np.fft.irfft(np.fft.rfft(load) / (restore + stiffness * k ** 4 - push * k ** 2), x.size)


def t17_loads():
    """A narrow load, a wide one, and a plate that is pushed as well."""
    fig, axes = figure(FULL, 4.8, 1, 3)
    x = np.linspace(-800, 800, 1600, endpoint=False)
    stiffness = 60.0 ** 4
    for ax, half, high, push in zip(axes, (9, 125, 26), (24, 10, 15), (0.0, 0.0, 1.62 * 60.0 ** 2)):
        bare(ax, (-300, 300), (62, -34))
        load = high * (np.abs(x) < half)
        down = bend(x, load, stiffness, push)
        ax.fill_between(x, down + 14, 62, color="#f3e3cf", lw=0)
        ax.fill_between(x, down, down + 14, color=BLUE, alpha=0.55, lw=0)
        ax.fill_between(x[np.abs(x) < half], (down - load)[np.abs(x) < half], down[np.abs(x) < half], color=ROOT, ec=GREY, lw=0.8)
        ax.axhline(0, color=GREY, lw=0.7, ls=(0, (3, 3)), zorder=0)
        if push:
            for way in (-1, 1):
                arrow(ax, (way * 296, -9), (way * 205, -9), RED, width=2)
    letters(axes, ["narrow: held up", "wide: it floats", "pushed: it bends more"])
    return fig


def t17_foreland():
    """A mountain range, the plate that it bends, and the trough in front of it."""
    fig, ax = figure(TEXT, 5.0)
    bare(ax, (0, 560), (54, -15))
    x = np.linspace(-1200, 1200, 2400, endpoint=False)
    load = 13.0 * ((x > -400) & (x < 170))
    down = bend(x, load, 62.0 ** 4) * 1.5
    shown = (x >= 0) & (x <= 560)
    x, down = x[shown], down[shown]
    down = down - down[-1]
    down = np.where(down < 0, 3.2 * down, down)          # the swell is low, so it is drawn higher than it is
    ax.fill_between(x, down, 54, color=MANTLE, lw=0)
    ax.fill_between(x, down, down + 16, color=BLUE, alpha=0.5, lw=0)
    trough = np.minimum(down, 0.0)
    ax.fill_between(x, np.where(down > 0, 0, down), down, color=WARM, alpha=0.75, lw=0)
    rng = np.random.default_rng(3)
    range_x = np.linspace(0, 205, 24)
    crest = -9.5 * np.exp(-((range_x - 60) / 95) ** 4) + rng.uniform(-1.6, 1.6, 24)
    crest[-1] = 0.6
    ax.fill(np.r_[range_x, range_x[::-1]], np.r_[crest, np.interp(range_x[::-1], x, down)], color=ROOT, ec=INK, lw=0.9)
    ax.plot([205, 560], [0, 0], color=INK, lw=0.9)
    ax.plot(x[down < 0], down[down < 0], color=INK, lw=0.9)
    ax.text(85, 4.5, "mountains", ha="center", va="center")
    ax.text(214, -6.0, "trough, filled with\ngravel and sand", va="center", linespacing=0.9)
    ax.text(430, -8.2, "swell", ha="center", va="center")
    ax.text(440, 8.5, "plate", ha="center", va="center", color="white")
    ax.text(440, 38, "mantle", ha="center", va="center")
    return fig


def t17_sheets():
    """One thick board, and three thin ones that slide on each other."""
    fig, axes = figure(FULL, 4.0, 1, 2)
    x = np.linspace(-10, 10, 300)
    for ax, sheets, sag in zip(axes, (1, 3), (0.35, 1.75)):
        bare(ax, (-11, 11), (-3.0, 4.1), equal=False)
        curve = -sag * (1 - (x / 10) ** 2) ** 1.3
        thick = 1.8 / sheets
        for k in range(sheets):
            ax.fill_between(x, curve + k * thick + (0.05 if sheets > 1 else 0), curve + (k + 1) * thick, color=BLUE, alpha=0.6, lw=0)
        for place in (-9.6, 9.6):
            ax.add_patch(Polygon([(place, -0.02), (place - 0.8, -1.6), (place + 0.8, -1.6)], fc=GREY, ec="none"))
        arrow(ax, (0, 3.9), (0, curve.min() + 1.95), INK, width=2.2, head=12)
    letters(axes, ["one board", "three sheets, just as thick together"])
    return fig
