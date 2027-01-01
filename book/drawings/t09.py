"""Drawings for T09: rock that breaks."""

import numpy as np
from matplotlib.patches import Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters


def t09_friction():
    """Friction on a cut, and the strength that follows from it at depth."""
    fig, axes = figure(FULL, 5.4, 1, 2, width_ratios=(1, 1.1))
    a, b = axes
    bare(a, (-0.3, 4.3), (-0.35, 2.9), equal=True)
    a.add_patch(Polygon([(0.4, 0.3), (3.6, 0.3), (3.6, 1.15), (0.4, 1.15)], fc=PALE, ec=GREY, lw=0.8))
    a.add_patch(Polygon([(0.9, 1.15), (3.1, 1.15), (3.1, 1.95), (0.9, 1.95)], fc=WARM, ec=GREY, lw=0.8))
    a.plot([0.9, 3.1], [1.15, 1.15], color=RED, lw=2.2)
    for x in (1.35, 2.0, 2.65):
        arrow(a, (x, 2.72), (x, 2.02), BLUE)
    arrow(a, (-0.15, 1.55), (0.82, 1.55), INK, width=1.8)
    a.text(2.78, 2.4, "pressure", color=BLUE, va="center")
    a.text(-0.25, 1.78, "push", va="center")
    a.text(2.0, 0.93, "friction", color=RED, ha="center", va="center")
    phi, depth = np.radians(30), np.linspace(0, 22.5, 50)
    strength = 100 * np.cos(phi) + 2700 * 9.81 * depth * 1e3 * np.sin(phi) / 1e6
    b.plot(strength, depth, color=RED, lw=2.2)
    b.axvline(100 * np.cos(phi), color=GREY, lw=0.9, ls="--")
    b.text(38, 11.2, "cohesion", rotation=90, color=GREY, ha="center", va="center")
    b.annotate("", (strength[30], depth[30]), (100 * np.cos(phi), depth[30]), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1, shrinkA=0, shrinkB=0))
    b.text(0.5 * (strength[30] + 100 * np.cos(phi)), depth[30] + 1.6, "friction", color=BLUE, ha="center", va="center")
    b.set(xlabel="strength (MPa)", ylabel="depth (km)", xlim=(0, 420), ylim=(22.5, 0))
    letters(axes, ["", ""])
    return fig


def t09_faults():
    """Which way faults dip when the crust is pushed and when it is pulled."""
    fig, axes = figure(FULL, 4.6, 1, 2)
    for ax, dip, pushed in zip(axes, (30, 60), (True, False)):
        bare(ax, (-1.45, 7.45), (-0.05, 3.0), equal=True)
        slope = np.tan(np.radians(dip))
        slip = 0.62 * np.array([np.cos(np.radians(dip)), np.sin(np.radians(dip))])
        room = Rectangle((-2, 0), 10, 4, transform=ax.transData)

        def fault(z):
            return 3.0 + (z - 1.0) / slope * (1 if pushed else -1)

        left, right = (slip, (0, 0)) if pushed else ((0, 0), slip * (1, -1))    # the block above the fault moves
        for side, (dx, dz) in ((0, left), (6, right)):
            ax.add_patch(Polygon([(side + dx, -1 + dz), (fault(-1) + dx, -1 + dz), (fault(2) + dx, 2 + dz), (side + dx, 2 + dz)],
                                 fc=PALE, ec=GREY, lw=0.9, clip_path=room))
            for level, colour in ((0.75, HOT), (1.4, ORANGE)):
                ax.plot([side + dx, fault(level) + dx], [level + dz] * 2, color=colour, lw=3, solid_capstyle="butt")
        ends = np.array([0.0, 2.0 + max(left[1], 0)])
        ax.plot(fault(ends), ends, color=RED, lw=2)
        for x, way in ((-1.35, 1), (7.35, -1)):
            start, end = (x, x + 1.0 * way) if pushed else (x + 1.0 * way, x)
            arrow(ax, (start, 1.0), (end, 1.0), INK, width=2.2, head=11)
    letters(axes, ["pushed: a gentle fault, a thrust", "pulled: a steep one, a normal fault"])
    return fig


def t09_easier():
    """The stress that a rock carries, viscous, plastic, and the two together."""
    fig, ax = figure(TEXT, 5.6)
    rate = np.linspace(0, 6, 300)
    viscous, both = rate, 1 / (1 + 1 / np.maximum(rate, 1e-9))
    ax.plot(rate, viscous, color=BLUE, lw=1.3, ls="--")
    ax.axhline(1.0, color=RED, lw=1.3, ls="--")
    ax.plot(rate, both, color=INK, lw=2.4)
    ax.text(1.5, 1.38, "if it only flowed", color=BLUE, va="center")
    ax.text(5.95, 1.09, "yield stress", color=RED, ha="right", va="center")
    ax.text(5.95, 0.72, "flows and breaks", ha="right", va="center")
    ax.set(xlabel="how fast it deforms", ylabel="stress", xlim=(0, 6), ylim=(0, 1.6), xticks=[], yticks=[])
    return fig


def t09_solvers():
    """Picard goes round in small steps, Newton follows the tangent."""
    fig, axes = figure(FULL, 5.4, 1, 2)
    a, b = axes

    def new(x):
        return 3.0 + 0.74 * (x - 3) - 0.015 * (x - 3) ** 2

    x = np.linspace(0, 4, 300)
    a.plot(x, x, color=GREY, lw=1, ls="--")
    a.plot(x, new(x), color=BLUE, lw=2)
    guess = 0.12
    for step in range(14):
        after = new(guess)
        a.plot([guess, guess], [guess if step else 0, after], color=ORANGE, lw=1.1)
        a.plot([guess, after], [after, after], color=ORANGE, lw=1.1)
        guess = after
    a.plot(3, 3, "o", color=RED, ms=6, zorder=5)
    a.set(xlabel="old answer", ylabel="new answer", xlim=(0, 4), ylim=(0, 4), xticks=[], yticks=[])

    def error(x):
        return 0.10 * (x + 1.2) ** 2 - 0.9

    def slope(x):
        return 0.20 * (x + 1.2)

    b.axhline(0, color=GREY, lw=1, ls="--")
    b.plot(x, error(x), color=BLUE, lw=2)
    guess = 3.85
    for step in range(3):
        after = guess - error(guess) / slope(guess)
        b.plot([guess, guess], [0, error(guess)], color=ORANGE, lw=1.1)
        b.plot([guess, after], [error(guess), 0], color=ORANGE, lw=1.1)
        guess = after
    b.plot(3 - 1.2, 0, "o", color=RED, ms=6, zorder=5)
    b.set(xlabel="guess", ylabel="error", xlim=(0, 4), ylim=(-0.9, 1.8), xticks=[], yticks=[])
    letters(axes, ["Picard", "Newton"])
    return fig
