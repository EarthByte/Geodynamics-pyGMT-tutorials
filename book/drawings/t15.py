"""Drawings for T15: a mantle with a history."""

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

LEFT, RIGHT = "#8fb4d9", "#dd8f7f"          # moving to the left, moving to the right


def t15_slice():
    """What a slice can hold of the motion of a plate."""
    fig, ax = figure(TEXT, 4.4)
    bare(ax, (-0.2, 9.8), (-0.35, 3.45), equal=True)
    ax.add_patch(Polygon([(1.6, 0.2), (6.6, 0.0), (7.6, 1.5), (6.4, 3.1), (2.4, 3.0), (0.9, 1.7)], fc=PALE, ec=GREY, lw=0.9))
    ax.plot([-0.1, 9.7], [1.0, 1.0], color=RED, lw=2.2)
    ax.text(9.65, 0.72, "the slice", color=RED, ha="right", va="center")
    start, end = np.array([2.7, 1.0]), np.array([6.0, 2.5])
    arrow(ax, tuple(start), tuple(end), INK, width=2.4, head=13)
    arrow(ax, tuple(start), (end[0], start[1]), ORANGE, width=2.6, head=13)
    arrow(ax, (end[0], start[1]), tuple(end), GREY, width=1.6, head=10)
    ax.text(3.75, 2.05, "the plate", ha="center", va="center")
    ax.text(4.2, 0.62, "along: kept", color=ORANGE, ha="center", va="center")
    ax.text(6.15, 1.62, "across: lost", color=GREY, va="center")
    return fig


def t15_read():
    """How to read a diagram of angle against age."""
    fig, axes = figure(FULL, 5.6, 1, 3, sharey=True)
    age = np.linspace(0, 100, 101)
    for ax in axes:
        ax.set(xlim=(0, 100), ylim=(100, 0), xticks=[], yticks=(0, 100), xlabel="angle")
        ax.set_yticklabels(["today", "long ago"])
    a, b, c = axes
    middle = 45 + 0.12 * age
    a.fill_betweenx(age, 0, middle, color=RIGHT, lw=0)
    a.fill_betweenx(age, middle, 100, color=LEFT, lw=0)
    a.plot(middle, age, color=INK, lw=2.6)
    b.fill_betweenx(age, 0, middle, color=LEFT, lw=0)
    b.fill_betweenx(age, middle, 100, color=RIGHT, lw=0)
    b.plot(middle, age, color="white", lw=2.6)
    trench = np.full_like(age, 40.0)
    ridge = np.where(age > 35, 40 + 0.75 * (age - 35), 40.0)
    c.fill_betweenx(age, 0, trench, color=RIGHT, lw=0)
    c.fill_betweenx(age, trench, ridge, color="#4f83b8", lw=0)
    c.fill_betweenx(age, ridge, 100, color=LEFT, lw=0)
    c.plot(trench, age, color=INK, lw=2.6)
    c.plot(ridge[age >= 35], age[age >= 35], color="white", lw=2.6)
    for ax, left, right in ((a, 1, -1), (b, -1, 1)):
        for x, way in ((22, left), (76, right)):
            arrow(ax, (x - 11 * way, 50), (x + 11 * way, 50), INK, width=1.6)
    arrow(c, (12, 50), (30, 50), INK, width=1.6)
    arrow(c, (63, 88), (45, 88), INK, width=1.6)
    arrow(c, (92, 50), (72, 50), INK, width=1.6)
    letters(axes, ["a trench", "a ridge", "a plate that vanishes"])
    return fig


def t15_sink():
    """Straight down, or sideways under the plate above."""
    fig, axes = figure(FULL, 5.2, 1, 2)
    for ax, drift in zip(axes, (0.0, 1.0)):
        bare(ax, (0, 100), (62, -13))
        ax.add_patch(Rectangle((0, 0), 100, 62, fc="#f3e3cf", ec="none"))
        ax.add_patch(Rectangle((0, 0), 55, 4, fc=GREEN, alpha=0.55, ec="none"))
        ax.add_patch(Rectangle((55, 0), 45, 4, fc=BLUE, alpha=0.75, ec="none"))
        depth = np.linspace(2, 52, 80)
        middle = 55 - drift * 33 * (1 - np.exp(-(depth - 2) / 26))
        wide = 2.6 + 1.2 * depth / 52
        ax.fill_betweenx(depth, middle - wide, middle + wide, color=BLUE, alpha=0.75, lw=0)
        ax.plot([55, 55], [4, 60], color=RED, lw=1.2, ls=(0, (4, 3)))
        arrow(ax, (88, -5.5), (70, -5.5), INK, width=1.6)
        arrow(ax, (30, -5.5), (24 if drift else 27, -5.5), INK, width=1.2) if drift else None
        arrow(ax, (middle[-1], 53.5), (middle[-1] - 4 * drift, 60.5), INK, width=1.6)
        ax.text(56, 33 if drift else 44, " below the\n trench", color=RED, va="center", linespacing=0.9) if drift else None
    letters(axes, ["straight down", "sideways, under the other plate"])
    return fig
