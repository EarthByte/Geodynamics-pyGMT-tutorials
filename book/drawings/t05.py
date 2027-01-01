"""Drawings for T05: markers, and a block that falls."""

import numpy as np

from .common import BLUE, COLD, FULL, GREY, HOT, INK, LOWER_CRUST, ORANGE, PALE, PLATE, RED, TEXT, UPPER_CRUST, WARM, arrow, bare, figure, letters


def t05_sierra():
    """How the Sierra Nevada lost its root."""
    from matplotlib.patches import Polygon

    fig, axes = figure(FULL, 6.6, 1, 2)
    x = np.linspace(0, 200, 200)
    rng = np.random.default_rng(3)
    for ax, now in zip(axes, (False, True)):
        bare(ax, (0, 200), (158, -17))
        relief = -5.5 * np.exp(-(((x - 105) / 42) ** 2)) * (1 + 0.22 * np.sin(x / 3.1) * np.exp(-(((x - 105) / 40) ** 2)))
        ax.fill_between(x, 158, 36, color=WARM, alpha=0.55, lw=0)
        ax.fill_between(x, 36, relief, color=UPPER_CRUST, lw=0)
        ax.plot(x, relief, color=INK, lw=0.9)
        if now:
            drip = Polygon([(36, 34), (60, 36), (74, 60), (80, 95), (76, 128), (62, 146), (46, 140), (38, 118), (44, 88), (40, 58)], closed=True, joinstyle="round", color=LOWER_CRUST, lw=9)
            ax.add_patch(drip)
            for side in (100, 125, 150):
                arrow(ax, (side, 118), (side - 6, 72), colour=HOT, width=1.3, head=9)
            arrow(ax, (59, 90), (59, 122), colour="white", width=1.8, head=10)
            ax.text(135, 139, "hot mantle flows in", ha="center", va="center")
        else:
            ax.fill_between(x[(x > 52) & (x < 160)], 36, 100, color=LOWER_CRUST, lw=0)
            ax.text(86, 82, "dense root", ha="center", va="center", color="white")
        for depth in np.linspace(0, 92, 30):
            ax.plot(118 + 1.0 * np.sin(depth / 9), depth - 4, "o", ms=1.6, color=HOT, zorder=3)
        for depth, shift in zip(rng.uniform(44, 90, 5), rng.uniform(-1.5, 1.5, 5)):
            ax.plot(118 + shift, depth, "s", ms=3.6, color="#5f7f4a" if now else "#4c1f1a", zorder=4)
        ax.text(3, 26, "granite crust", va="center")
        ax.text(118, -13.0, "volcano", ha="center", va="center")
    letters(axes, ["ten million years ago", "today"])
    return fig


def t05_cycle():
    """The four steps of the marker-in-cell method."""
    from matplotlib.patches import Rectangle

    fig, axes = figure(FULL, 5.4, 1, 4)
    rng = np.random.default_rng(5)
    gx, gz = np.meshgrid((np.arange(12) + 0.5) / 3, (np.arange(12) + 0.5) / 3)
    x, z = (gx + rng.uniform(-0.1, 0.1, gx.shape)).ravel(), (gz + rng.uniform(-0.1, 0.1, gz.shape)).ravel()
    inside = (np.abs(x - 2) < 0.95) & (np.abs(z - 1.6) < 0.8)
    flow = lambda x, z: (0.55 * np.sin(np.pi * (x - 2) / 2) * np.cos(np.pi * z / 4) * -1, 0.6 * np.cos(np.pi * (x - 2) / 2) * np.sin(np.pi * z / 4))  # noqa: E731
    vx, vz = flow(x, z)
    for ax, step in zip(axes, range(4)):
        bare(ax, (-0.12, 4.12), (4.12, -0.12), equal=True)
        if step in (0, 1):
            for i in range(4):
                for k in range(4):
                    here = (np.floor(x) == k) & (np.floor(z) == i)
                    ax.add_patch(Rectangle((k, i), 1, 1, color=COLD, alpha=0.85 * inside[here].mean(), lw=0))
        for k in range(5):
            ax.plot([k, k], [0, 4], color=GREY, lw=0.6, zorder=1)
            ax.plot([0, 4], [k, k], color=GREY, lw=0.6, zorder=1)
        if step == 1:
            for i in range(4):
                for k in range(4):
                    u, w = flow(k + 0.5, i + 0.5)
                    arrow(ax, (k + 0.5 - 0.35 * u, i + 0.5 - 0.35 * w), (k + 0.5 + 0.45 * u, i + 0.5 + 0.45 * w), width=1.2, head=7, zorder=4)
        if step in (0, 2, 3):
            shift = 0.38 if step == 3 else 0
            ax.scatter((x + shift * vx).clip(0.05, 3.95), (z + shift * vz).clip(0.05, 3.95), s=8, color=np.where(inside, COLD, ORANGE), zorder=3, lw=0)
        if step == 2:
            for k in range(0, len(x)):
                ax.plot([x[k], x[k] + 0.33 * vx[k]], [z[k], z[k] + 0.33 * vz[k]], color=INK, lw=0.6, zorder=2)
    letters(axes, ["markers fill cells", "cells give the flow", "flow for each marker", "markers move"])
    return fig


def t05_means():
    """Two ways in which a stiff and a soft rock can lie in one cell."""
    from matplotlib.patches import Polygon, Rectangle

    fig, axes = figure(TEXT, 5.6, 1, 2)
    for ax, sheared in zip(axes, (False, True)):
        bare(ax, (-2.0, 5.0), (-1.55, 2.6), equal=True)
        if not sheared:
            ax.add_patch(Rectangle((0, 0), 3, 1, color=WARM, lw=0))
            ax.add_patch(Rectangle((0, 1), 3, 1, color=COLD, lw=0))
            for side, end in ((-0.1, -1.0), (3.1, 4.0)):
                for height in (0.5, 1.5):
                    arrow(ax, (side, height), (end, height), width=1.6, head=9)
            words = "both stretch as fast,\nthe stiff one bears the load"
        else:
            ax.add_patch(Polygon([(0, 0), (3, 0), (4.0, 1), (1.0, 1)], color=WARM, lw=0))
            ax.add_patch(Rectangle((1.0, 1), 3, 1, color=COLD, lw=0))
            arrow(ax, (1.6, 2.25), (3.6, 2.25), width=1.6, head=9)
            arrow(ax, (1.9, -0.25), (-0.1, -0.25), width=1.6, head=9)
            words = "both bear the same load,\nthe soft one does the moving"
        ax.text(1.5 if not sheared else 2.5, 1.5, "stiff", ha="center", va="center", color="white")
        ax.text(1.5 if not sheared else 2.0, 0.5, "soft", ha="center", va="center")
        ax.text(1.5, -0.98, words, ha="center", va="center", linespacing=1.15)
    letters(axes, ["pulled along: arithmetic", "sheared across: harmonic"])
    return fig


def t05_edge():
    """What becomes of the edge of a stiff block on a grid."""
    from matplotlib.patches import Rectangle

    fig, ax = figure(TEXT, 4.2)
    bare(ax, (-3.6, 9.1), (4.3, -0.35))
    rows = [("the markers", None), ("arithmetic mean", 1.0), ("harmonic mean", 0.0)]
    for i, (words, edge) in enumerate(rows):
        y = i * 1.45
        ax.text(-0.35, y + 0.5, words, ha="right", va="center")
        for k in range(9):
            stiff = 1.0 if 2 < k < 6 else (edge if k in (2, 6) else 0.0)
            if edge is None:
                ax.add_patch(Rectangle((k, y), 1, 1, color=WARM, alpha=0.6, lw=0))
            else:
                ax.add_patch(Rectangle((k, y), 1, 1, color=COLD if stiff else WARM, alpha=1 if stiff else 0.6, lw=0))
            ax.add_patch(Rectangle((k, y), 1, 1, fill=False, edgecolor=GREY, lw=0.6, zorder=3))
        if edge is None:
            ax.add_patch(Rectangle((2.5, y), 4, 1, color=COLD, lw=0, zorder=2))
        else:
            ax.plot([2.5, 2.5], [y - 0.12, y + 1.12], color=INK, lw=1, ls=(0, (3, 2)), zorder=4)
            ax.plot([6.5, 6.5], [y - 0.12, y + 1.12], color=INK, lw=1, ls=(0, (3, 2)), zorder=4)
    return fig
