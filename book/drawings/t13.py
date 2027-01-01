"""Drawings for T13: pushing instead of pulling."""

import numpy as np
from matplotlib.patches import Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

ROOT, MANTLE = "#e7b184", "#c9cfd4"
CLOTH = ["#b7c9dc", "#e7b184", "#d9dee2", "#d98b6b", "#b9d6cc", "#f2cf9a"]


def t13_hall():
    """Sir James Hall's experiment: cloth between two boards, under a door."""
    fig, axes = figure(FULL, 4.8, 1, 2)
    x = np.linspace(-1, 1, 500)
    for ax, half, high in zip(axes, (5.0, 3.35), (0.0, 1.0)):
        bare(ax, (-6.6, 6.6), (-0.35, 5.3), equal=True)
        wave = high * 0.55 * np.cos(2 * np.pi * 1.5 * x) + high * 0.55
        thick, base = 0.30, 0.0
        lift = np.zeros_like(x)
        for k, colour in enumerate(CLOTH):
            low = base + k * thick * (1 + 0.55 * high) + wave * (0.35 + 0.65 * k / 5)
            top = base + (k + 1) * thick * (1 + 0.55 * high) + wave * (0.35 + 0.65 * min(k + 1, 5) / 5)
            ax.fill_between(half * x, low, top, color=colour, lw=0)
            ax.plot(half * x, top, color="white", lw=0.8)
        ceiling = top.max() + 0.06
        ax.add_patch(Rectangle((-half - 0.45, 0), 0.4, ceiling + 0.55, fc="#a98f6f", ec=INK, lw=0.7))
        ax.add_patch(Rectangle((half + 0.05, 0), 0.4, ceiling + 0.55, fc="#a98f6f", ec=INK, lw=0.7))
        ax.add_patch(Rectangle((-half + 0.05, ceiling), 2 * half - 0.1, 0.26, fc="#a98f6f", ec=INK, lw=0.7))
        for place in (-0.45, 0, 0.45):
            ax.add_patch(Rectangle((half * place - 0.45, ceiling + 0.26), 0.9, 0.62, fc=GREY, ec=INK, lw=0.7))
        ax.plot([-6.6, 6.6], [-0.03, -0.03], color=INK, lw=1.4)
        for way in (-1, 1):
            arrow(ax, (way * min(half + 1.55, 6.6), 0.75), (way * (half + 0.52), 0.75), INK, width=1.6)
    letters(axes, ["cloth, a door on top, two boards", "after some blows with a mallet"])
    return fig


def t13_push():
    """The stresses on a piece of rock that is pulled and on one that is pushed, just before it breaks."""
    fig, axes = figure(FULL, 5.6, 1, 2)
    for ax, side, dip in zip(axes, (0.45, 2.1), (60, 30)):
        bare(ax, (-4.3, 4.3), (-2.55, 2.55), equal=True)
        ax.add_patch(Rectangle((-1, -1), 2, 2, fc=ROOT, ec=GREY, lw=0.9))
        reach = 1 / max(np.cos(np.radians(dip)), np.sin(np.radians(dip)))
        dx, dz = reach * np.cos(np.radians(dip)), reach * np.sin(np.radians(dip))
        ax.plot([-dx, dx], [-dz, dz], color=RED, lw=2, ls=(0, (4, 2)))
        for x in (-0.55, 0.55):
            for way in (-1, 1):
                arrow(ax, (x, way * (1.08 + 1.1)), (x, way * 1.08), BLUE, width=2)
        for z in (-0.55, 0.55):
            for way in (-1, 1):
                arrow(ax, (way * (1.08 + side), z), (way * 1.08, z), ORANGE, width=2)
        ax.text(0, 1.75, "weight", color=BLUE, ha="center", va="center")
        ax.text(1.35, 0, "from the side", color=ORANGE, va="center")
    letters(axes, ["pulled", "pushed"])
    return fig


def t13_sum():
    """What weakening and geometry do to the force, in a rift and in a mountain belt."""
    fig, ax = figure(TEXT, 5.2)
    bare(ax, (0, 12.4), (0, 5.3))
    for x, name in ((5.0, "rift"), (9.6, "mountain belt")):
        ax.text(x, 5.0, name, ha="center", va="center", weight="bold")
    for y, name in ((3.95, "the rock"), (2.45, "the plate"), (0.75, "the force")):
        ax.text(0.1, y, name, va="center")
    cells = {(5.0, 3.95): ("gets weaker", -1), (5.0, 2.45): ("gets thinner", -1), (9.6, 3.95): ("gets weaker", -1), (9.6, 2.45): ("gets thicker", 1),
             (5.0, 0.75): ("falls: it stays", -1), (9.6, 0.75): ("rises: it spreads", 1)}
    for (x, y), (words, way) in cells.items():
        colour = BLUE if way < 0 else RED
        arrow(ax, (x - 1.85, y - 0.36 * way), (x - 1.85, y + 0.36 * way), colour, width=3, head=13)
        ax.text(x - 1.35, y, words, color=colour, va="center")
    ax.plot([0, 12.4], [1.6, 1.6], color=GREY, lw=0.8)
    ax.plot([0, 12.4], [4.62, 4.62], color=GREY, lw=0.8)
    return fig


def t13_tibet():
    """The plateau presses on the lowland beside it."""
    fig, ax = figure(TEXT, 5.4)
    bare(ax, (0, 620), (88, -13))
    x = np.linspace(0, 620, 700)
    step = 1 / (1 + np.exp((x - 300) / 13))
    surface, moho = -5 * step, 35 + 28 * step
    ax.fill_between(x, moho, 88, color=MANTLE, lw=0)
    ax.fill_between(x, surface, moho, color=ROOT, lw=0)
    ax.plot(x, surface, color=INK, lw=1.3)
    ax.plot(x, moho, color=GREY, lw=1)
    ax.text(110, 29, "68 km of crust", ha="center", va="center")
    ax.text(500, 17.5, "35 km of crust", ha="center", va="center")
    ax.text(500, 70, "mantle", ha="center", va="center")
    arrow(ax, (225, 17), (345, 17), RED, width=3, head=14)
    ax.text(225, 9.6, "7 TN/m", color=RED, va="center")
    ax.text(110, -9.8, "5 km high", ha="center", va="center")
    return fig
