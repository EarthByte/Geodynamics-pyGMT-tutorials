"""Drawings for T10: how a continent tears."""

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters


def t10_envelope():
    """Breaking gets harder with depth, flowing gets easier, and the weaker of the two counts."""
    fig, axes = figure(FULL, 5.6, 1, 3, sharey=True)
    z = np.linspace(0, 30, 400)
    breaking = 30 + 15.5 * z
    flowing = 4200 * np.exp(-z / 4.9)
    weaker = np.minimum(breaking, flowing)
    k = int(np.argmin(np.abs(breaking - flowing)))
    axes[0].plot(breaking, z, color=RED, lw=2)
    axes[1].plot(flowing, z, color=BLUE, lw=2)
    axes[2].plot(breaking, z, color=RED, lw=1, ls="--")
    axes[2].plot(flowing, z, color=BLUE, lw=1, ls="--")
    axes[2].fill_betweenx(z[:k + 1], 0, weaker[:k + 1], color=RED, alpha=0.14, lw=0)
    axes[2].fill_betweenx(z[k:], 0, weaker[k:], color=BLUE, alpha=0.18, lw=0)
    axes[2].plot(weaker, z, color=INK, lw=2.4)
    axes[2].text(14, 9.4, "breaks", color=RED, va="center")
    axes[2].text(14, 17.0, "flows", color=BLUE, va="center")
    for ax in axes:
        ax.set(xlabel="strength", xlim=(0, 420), ylim=(30, 0), xticks=[], yticks=(0, 10, 20, 30))
    axes[0].set_ylabel("depth (km)")
    letters(axes, ["to break it", "to make it flow", "the weaker counts"])
    return fig


def t10_loop():
    """The circle that makes a fault."""
    fig, ax = figure(TEXT, 4.3)
    bare(ax, (0, 12.4), (0, 4.4))
    for (x, y), words in (((0.2, 2.9), "rock yields\nand moves"), ((8.1, 2.9), "its grains break,\nclay forms"), ((4.15, 0.2), "it is weaker\nthan its neighbours")):
        ax.add_patch(FancyBboxPatch((x, y), 4.1, 1.15, boxstyle="round,pad=0,rounding_size=0.14", fc="#d3e2f1", ec="none"))
        ax.text(x + 2.05, y + 0.575, words, ha="center", va="center", linespacing=0.95)
    arrow(ax, (4.45, 3.48), (7.95, 3.48), ORANGE, width=2)
    arrow(ax, (10.1, 2.75), (8.4, 0.95), ORANGE, width=2, connectionstyle="arc3,rad=-0.3")
    arrow(ax, (4.0, 0.95), (2.3, 2.75), ORANGE, width=2, connectionstyle="arc3,rad=-0.3")
    return fig


def t10_mesh():
    """A shear zone on two meshes, without and with a damper."""
    fig, axes = figure(FULL, 5.0, 1, 4)
    for ax, (n, wide) in zip(axes, ((8, 0), (24, 0), (8, 1), (24, 1))):
        bare(ax, (-0.02, 1.02), (1.02, -0.02), equal=True)
        middle = (np.arange(n) + 0.5) / n
        for i in range(n):
            for j in range(n):
                off = abs(middle[i] - middle[j]) / np.sqrt(2)
                if wide:
                    shade = np.exp(-(off / 0.10) ** 2)
                else:
                    shade = 1.0 if i == j else 0.0
                ax.add_patch(Rectangle((i / n, j / n), 1 / n, 1 / n, fc=ORANGE, alpha=float(shade), ec="none"))
        for k in np.linspace(0, 1, n + 1):
            ax.plot([k, k], [0, 1], color=GREY, lw=0.35)
            ax.plot([0, 1], [k, k], color=GREY, lw=0.35)
    letters(axes, ["no damper, coarse", "no damper, fine", "damper, coarse", "damper, fine"])
    return fig


def t10_inflow():
    """What leaves through the sides comes in through the top."""
    fig, axes = figure(FULL, 5.2, 1, 2)
    for ax, new in zip(axes, (0, 10)):
        bare(ax, (-32, 232), (104, -26), equal=True)
        ax.add_patch(Rectangle((0, 0), 200, 100, fc=PALE, ec="none"))
        if new:
            ax.add_patch(Rectangle((0, 0), 200, new, fc=ORANGE, alpha=0.65, ec="none"))
        top, thick = new, 1 - 0.1 * (new > 0)
        ax.add_patch(Rectangle((0, top), 200, 35 * thick, fc=WARM, alpha=0.7, ec="none"))
        ax.plot([0, 200], [top + 17.5 * thick] * 2, color="white", lw=1.2)
        ax.add_patch(Rectangle((0, 0), 200, 100, fc="none", ec=INK, lw=0.9))
        for x, way in ((-2, -1), (202, 1)):
            for z in (25, 50, 75):
                arrow(ax, (x, z), (x + 25 * way, z), INK, width=1.3)
        for x in (25, 62.5, 100, 137.5, 175):
            arrow(ax, (x, -24), (x, -3), ORANGE, width=1.3)
        ax.text(100, top + 8.75 * thick, "upper crust", ha="center", va="center")
        ax.text(100, top + 26.25 * thick, "lower crust", ha="center", va="center")
        ax.text(100, 72, "mantle", ha="center", va="center")
    letters(axes, ["at the start", "after 4 million years"])
    return fig
