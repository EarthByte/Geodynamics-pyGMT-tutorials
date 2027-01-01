"""Drawings for T14: a slice through a planet."""

import numpy as np
from matplotlib.patches import Circle, Rectangle, Wedge

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

MANTLE = "#e9dccb"


def ring(ax, inner=1.22, outer=2.22, **style):
    ax.add_patch(Wedge((0, 0), outer, 0, 360, width=outer - inner, **{**dict(fc=MANTLE, ec=INK, lw=1.0), **style}))


def turning(ax, centre, size, way=1, colour=INK):
    """An arrow that goes round, for a convection cell."""
    x, y = centre
    for start in (0.12, 0.62):
        t = np.linspace(start, start + 0.38, 30) * 2 * np.pi * way
        ax.plot(x + size[0] * np.cos(t), y + size[1] * np.sin(t), color=colour, lw=1.3)
        ax.annotate("", (x + size[0] * np.cos(t[-1]), y + size[1] * np.sin(t[-1])), (x + size[0] * np.cos(t[-4]), y + size[1] * np.sin(t[-4])),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.2, mutation_scale=9, shrinkA=0, shrinkB=0))


def t14_slice():
    """A box has walls, a slice through a planet has none."""
    fig, axes = figure(FULL, 6.4, 1, 3, width_ratios=(1, 1.15, 1))
    a, b, c = axes
    bare(a, (-2.4, 2.4), (-2.4, 2.4), equal=True)
    a.add_patch(Circle((0, 0), 2.2, fc="#d3e2f1", ec=INK, lw=1.0))
    t = np.linspace(0, 2 * np.pi, 200)
    front = np.sin(t) < 0
    x, y = 2.2 * np.cos(t), 0.62 * np.sin(t)
    a.plot(np.where(front, x, np.nan), np.where(front, y, np.nan), color=RED, lw=2)
    a.plot(np.where(~front, x, np.nan), np.where(~front, y, np.nan), color=RED, lw=1.1, ls=(0, (3, 2)))
    bare(b, (-0.15, 2.95), (-0.848, 1.848), equal=True)      # as high as its neighbours
    b.add_patch(Rectangle((0, 0), 2.8, 1, fc=MANTLE, ec=INK, lw=1.0))
    for x0, colour in ((0, RED), (2.8, RED)):
        b.plot([x0, x0], [0, 1], color=colour, lw=3, solid_capstyle="butt")
    turning(b, (0.7, 0.5), (0.45, 0.3), 1)
    turning(b, (2.1, 0.5), (0.45, 0.3), -1)
    b.text(0.22, 1.22, "wall", color=RED, ha="center", va="center")
    b.text(2.58, 1.22, "wall", color=RED, ha="center", va="center")
    bare(c, (-2.4, 2.4), (-2.4, 2.4), equal=True)
    ring(c)
    for k in range(8):
        angle = np.radians(22.5 + 45 * k)
        turning(c, (1.72 * np.cos(angle), 1.72 * np.sin(angle)), (0.33, 0.33), 1 if k % 2 else -1)
    letters(axes, ["cut the Earth along a circle", "a box has walls", "a slice has none"])
    return fig


def t14_heat():
    """The same heat through a short circle and a long one."""
    fig, axes = figure(FULL, 6.0, 1, 2, width_ratios=(1, 1.25))
    a, b = axes
    bare(a, (-2.85, 2.85), (-2.85, 2.85), equal=True)
    ring(a)
    count = 20
    for k in range(count):
        angle = 2 * np.pi * (k + 0.5) / count
        way = np.array([np.cos(angle), np.sin(angle)])
        arrow(a, tuple(0.92 * way), tuple(1.42 * way), RED, width=1.3, head=8)
        arrow(a, tuple(2.05 * way), tuple(2.62 * way), BLUE, width=1.3, head=8)
    a.text(0, 0, "core", ha="center", va="center")
    share = 1 / (1 + (2.22 / 1.22) ** 0.75)
    depth = np.linspace(0, 1, 500)
    thin = 0.045
    cold = share * (1 - np.exp(-depth / thin))
    hot = (1 - share) * np.exp(-(1 - depth) / (thin * ((1 - share) / share) ** (-1 / 3)))
    b.plot(cold + hot, depth, color=INK, lw=2.2)
    b.plot([0, 0.5], [0.5, 0.5], color="none")
    b.axvline(0.5, color=GREY, lw=0.9, ls=(0, (3, 3)))
    b.axvline(share, color=RED, lw=0.9, ls=(0, (3, 3)))
    b.text(0.515, 0.42, "in a box", color=GREY, va="center")
    b.text(share - 0.015, 0.42, "in a slice", color=RED, ha="right", va="center")
    b.set(xlabel="temperature", ylabel="depth", xlim=(0, 1), ylim=(1, 0), xticks=(0, 0.5, 1), yticks=(0, 1))
    b.set_yticklabels(["surface", "core"])
    letters(axes, ["the same heat, spread wider", "a cooler inside"])
    return fig


def t14_balance():
    """Two numbers can agree and both be wrong."""
    fig, axes = figure(TEXT, 5.0, 1, 2, sharey=True)
    for ax, high, name in zip(axes, (1.073, 1.011), ("coarse mesh", "fine mesh")):
        ax.bar((0, 1), (high, high), 0.62, color=(RED, BLUE), alpha=0.75)
        ax.axhline(1.0, color=INK, lw=1.2, ls=(0, (4, 2)))
        ax.set(xticks=(0, 1), xticklabels=("heat in", "heat out"), ylim=(0.9, 1.1), yticks=(0.9, 1.0, 1.1), xlim=(-0.6, 1.6))
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("measured / true")
    letters(axes, ["coarse mesh", "fine mesh"])
    return fig
