"""Drawings for T22: the third dimension."""

import numpy as np
from matplotlib.patches import Ellipse, Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

MANTLE = "#f3e3cf"


def flat(x, y, z):
    """A box seen from the front, a little from above and from the right."""
    return x + 0.50 * y, z + 0.34 * y


def face(ax, corners, **style):
    ax.add_patch(Polygon([flat(*p) for p in corners], **style))


def t22_slices():
    """Three things in a box, and what a slice through it shows."""
    fig, axes = figure(FULL, 8.6, 2, 3, height_ratios=(1.42, 1))
    for column, (up, down) in enumerate(axes.T):
        bare(up, (-0.06, 1.56), (-0.05, 1.42), equal=True)
        edge = dict(ec=GREY, lw=0.8)
        face(up, [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)], fc=MANTLE, **edge)          # back, floor and left side
        face(up, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], fc=MANTLE, **edge)
        face(up, [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], fc=MANTLE, **edge)
        cut = [(0, 0.5, 0), (1, 0.5, 0), (1, 0.5, 1), (0, 0.5, 1)]
        hot = dict(fc=RED, alpha=0.8, ec="none")
        if column == 0:
            x, y = flat(0.5, 0.5, 0)
            up.add_patch(Rectangle((x - 0.09, y), 0.18, 1.0, **hot))
            up.add_patch(Ellipse((x, y), 0.18, 0.09, **hot))
            up.add_patch(Ellipse((x, y + 1), 0.18, 0.09, fc="#e2674f", ec="none"))
            face(up, cut, fc=BLUE, alpha=0.22, ec=BLUE, lw=1.6)
        elif column == 1:
            face(up, [(0.41, 0, 0), (0.59, 0, 0), (0.59, 0, 1), (0.41, 0, 1)], fc=RED, alpha=0.85, ec="none")
            face(up, [(0.59, 0, 0), (0.59, 1, 0), (0.59, 1, 1), (0.59, 0, 1)], fc=RED, alpha=0.6, ec="none")
            face(up, [(0.41, 0, 1), (0.59, 0, 1), (0.59, 1, 1), (0.41, 1, 1)], fc="#e2674f", ec="none")
            face(up, cut, fc=BLUE, alpha=0.22, ec=BLUE, lw=1.6)
        else:
            face(up, [(0, 0.41, 0), (1, 0.41, 0), (1, 0.41, 1), (0, 0.41, 1)], fc=RED, alpha=0.7, ec="none")
            face(up, [(0, 0.41, 1), (1, 0.41, 1), (1, 0.59, 1), (0, 0.59, 1)], fc="#e2674f", ec="none")
            face(up, [(1, 0.41, 0), (1, 0.59, 0), (1, 0.59, 1), (1, 0.41, 1)], fc="#a83a2a", ec="none")
            face(up, cut, fc=BLUE, alpha=0.22, ec=BLUE, lw=1.6)
        for corners in ([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]):
            face(up, corners, fc="none", **edge)
        bare(down, (-0.30, 1.32), (-0.06, 1.06), equal=True)
        down.add_patch(Rectangle((0, 0), 1, 1, fc=MANTLE if column < 2 else RED, alpha=1 if column < 2 else 0.8, ec=BLUE, lw=1.6))
        if column < 2:
            down.add_patch(Rectangle((0.41, 0.01), 0.18, 0.98, **hot))
    letters(axes[0], ["a column", "a wall across the slice", "a wall along the slice"])
    return fig


def t22_waves():
    """A pattern as a sum of ripples."""
    from cmcrameri import cm

    fig, axes = figure(FULL, 4.3, 1, 4)
    x = np.linspace(0, 1, 160)
    X, Y = np.meshgrid(x, x)
    ripples = [amount * np.cos(np.pi * i * X) * np.cos(np.pi * j * Y) for amount, i, j in ((1.0, 2, 1), (0.8, 1, 3), (0.65, 4, 2))]
    for ax, field in zip(axes, [sum(ripples), *ripples]):
        ax.imshow(field, extent=(0, 1, 0, 1), cmap=cm.vik, vmin=-1.9, vmax=1.9, interpolation="bicubic")
        bare(ax, (0, 1), (0, 1), equal=True)
        ax.add_patch(Rectangle((0, 0), 1, 1, fc="none", ec=INK, lw=0.9))
    for ax, sign in zip(axes[1:], "=++"):
        ax.text(-0.075, 0.5, sign, ha="center", va="center", fontsize=13, transform=ax.transAxes, clip_on=False)
    return fig
