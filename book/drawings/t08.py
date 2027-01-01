"""Drawings for T08: solvers and cores."""

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters


def t08_once():
    """Factorise at every step, or once."""
    fig, ax = figure(TEXT, 3.3)
    bare(ax, (-2.1, 13.2), (0, 3.1))
    for y, name, steps in ((1.9, "every step\nfrom new", 4), (0.5, "factorised\nonce", 28)):
        x = 0
        ax.text(-0.2, y + 0.3, name, ha="right", va="center", linespacing=0.85)
        for step in range(steps):
            if step == 0 or steps == 4:
                ax.add_patch(Rectangle((x, y), 2.75, 0.62, fc=BLUE, ec="white", lw=0.6))
                x += 2.75
            ax.add_patch(Rectangle((x, y), 0.3, 0.62, fc=ORANGE, ec="white", lw=0.6))
            x += 0.3
    ax.text(1.38, 2.21, "factorise", color="white", ha="center", va="center")
    arrow(ax, (0, 0.18), (12.9, 0.18), INK, width=0.9)
    ax.text(12.9, -0.05, "time", ha="right", va="top")
    ax.annotate("substitute", (2.9, 2.55), xytext=(3.4, 2.85), va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkB=0))
    return fig


def t08_halves():
    """A mesh in halves: in a square the cuts are lines, in a cube they are planes."""
    fig, axes = figure(FULL, 5.4, 1, 3, width_ratios=(1, 1, 1.15))
    a, b, c = axes
    for ax in (a, b):
        bare(ax, (-0.02, 1.02), (-0.02, 1.02), equal=True)
    cuts = [(ORANGE, [((0.5, 0), (0.5, 1))]),
            (RED, [((0, 0.5), (0.47, 0.5)), ((0.53, 0.5), (1, 0.5))]),
            (GREEN, [((x, y0), (x, y1)) for x in (0.25, 0.75) for y0, y1 in ((0, 0.47), (0.53, 1))])]
    for ax, shown in ((a, 1), (b, 3)):
        ax.add_patch(Rectangle((0, 0), 1, 1, fc=PALE, ec="none"))
        for k in np.linspace(0, 1, 17):
            ax.plot([k, k], [0, 1], color="white", lw=0.7)
            ax.plot([0, 1], [k, k], color="white", lw=0.7)
        for colour, lines in cuts[:shown]:
            for (x0, y0), (x1, y1) in lines:
                ax.plot([x0, x1], [y0, y1], color=colour, lw=3, solid_capstyle="butt")
    bare(c, (-0.05, 1.5), (-0.05, 1.5), equal=True)

    def flat(x, y, z):
        return x + 0.45 * y, z + 0.42 * y

    def face(corners, **style):
        c.fill(*zip(*[flat(*p) for p in corners]), **style)

    edge = dict(ec=GREY, lw=0.8)
    face([(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)], fc=PALE, **edge)
    face([(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], fc=PALE, **edge)
    face([(0.5, 0, 0), (0.5, 1, 0), (0.5, 1, 1), (0.5, 0, 1)], fc=ORANGE, alpha=0.75, ec=ORANGE, lw=0.8)
    for k in np.linspace(0, 1, 9):
        c.plot(*zip(flat(0.5, k, 0), flat(0.5, k, 1)), color="white", lw=0.7)
        c.plot(*zip(flat(0.5, 0, k), flat(0.5, 1, k)), color="white", lw=0.7)
    face([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], fc=PALE, alpha=0.35, **edge)
    face([(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], fc=PALE, alpha=0.35, **edge)
    face([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], fc=PALE, alpha=0.35, **edge)
    letters(axes, ["one cut, a line", "cut again and again", "in a cube, a plane"])
    return fig


def t08_divide():
    """Two ways to use four cores."""
    fig, axes = figure(TEXT, 4.6, 1, 2)
    a, b = axes
    colours = [BLUE, GREEN, ORANGE, RED]
    for ax in axes:
        bare(ax, (-0.05, 1.05), (-0.05, 1.05), equal=True)
    for (i, j), colour in zip(((0, 1), (1, 1), (0, 0), (1, 0)), colours):
        a.add_patch(Rectangle((0.5 * i, 0.5 * j), 0.5, 0.5, fc=colour, alpha=0.28, ec="white", lw=2))
        for k in np.linspace(0, 0.5, 5):
            a.plot([0.5 * i + k] * 2, [0.5 * j, 0.5 * j + 0.5], color="white", lw=0.7)
            a.plot([0.5 * i, 0.5 * i + 0.5], [0.5 * j + k] * 2, color="white", lw=0.7)
        x, y = 0.56 * i, 0.56 * j
        b.add_patch(Rectangle((x, y), 0.44, 0.44, fc=colour, alpha=0.28, ec="none"))
        for k in np.linspace(0, 0.44, 5)[1:-1]:
            b.plot([x + k] * 2, [y, y + 0.44], color="white", lw=0.7)
            b.plot([x, x + 0.44], [y + k] * 2, color="white", lw=0.7)
    for x, y in ((0.5, 0.75), (0.5, 0.25)):
        a.annotate("", (x + 0.13, y), (x - 0.13, y), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
    for x, y in ((0.25, 0.5), (0.75, 0.5)):
        a.annotate("", (x, y + 0.13), (x, y - 0.13), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
    letters(axes, ["one model in four parts", "four models"])
    return fig


def t08_amdahl():
    """Work that can be divided and work that cannot."""
    fig, axes = figure(FULL, 5.4, 1, 2, width_ratios=(1, 1.15))
    a, b = axes
    serial = 1 / 3
    many = (1, 2, 4, 8)
    for y, n in enumerate(many):
        a.barh(y, serial, color=RED, height=0.62)
        a.barh(y, (1 - serial) / n, left=serial, color=BLUE, height=0.62, alpha=0.75)
    a.set(yticks=range(4), yticklabels=[f"{n} core{'s' if n > 1 else ''}" for n in many], xticks=[], xlabel="time", xlim=(0, 1.02), ylim=(3.5, -0.5))
    a.text(serial / 2, 0, "one alone", color="white", ha="center", va="center")
    a.text(serial + (1 - serial) / 2, 0, "all together", color="white", ha="center", va="center")
    n = np.arange(1, 17)
    b.plot(n, n, color=GREY, lw=1, ls="--")
    for share, colour, name in ((0.0, None, None), (0.05, GREEN, "1 in 20 alone"), (0.1, BLUE, "1 in 10 alone"), (serial, RED, "1 in 3 alone")):
        if name:
            gain = 1 / (share + (1 - share) / n)
            b.plot(n, gain, color=colour, lw=1.8)
            b.text(16.3, gain[-1], name, color=colour, va="center")
    b.text(7.6, 9.9, "everything\ndivided", color=GREY, ha="right", va="center", linespacing=0.85)
    b.set(xlabel="cores", ylabel="how many times faster", xlim=(1, 16), ylim=(0, 13), xticks=(1, 4, 8, 12, 16), yticks=(1, 5, 10))
    letters(axes, ["", ""])
    return fig
