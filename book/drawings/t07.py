"""Drawings for T07: finite elements."""

import numpy as np

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters


def layer(x):
    """A temperature with a thin layer at its left end."""
    return 1 - np.exp(-x / 0.09) + 0.10 * x


def t07_pieces():
    """One curve put together from straight and from curved pieces."""
    fig, axes = figure(FULL, 5.6, 1, 3, sharey=True)
    x = np.linspace(0, 1, 500)
    even, graded = np.linspace(0, 1, 5), np.array([0, 0.055, 0.13, 0.27, 1.0])
    for ax, ends, curved in zip(axes, (even, even, graded), (False, True, False)):
        ax.plot(x, layer(x), color=PALE, lw=6, solid_capstyle="round")
        for left, right in zip(ends[:-1], ends[1:]):
            piece = np.linspace(left, right, 60)
            nodes = [left, 0.5 * (left + right), right] if curved else [left, right]
            ax.plot(piece, np.polyval(np.polyfit(nodes, layer(np.array(nodes)), len(nodes) - 1), piece), color=RED, lw=1.7)
            ax.plot(nodes, layer(np.array(nodes)), "o", color=RED, ms=3.5)
        for end in ends:
            ax.axvline(end, color=GREY, lw=0.6, ls=(0, (3, 3)), zorder=0)
        ax.set(xlabel="depth", xticks=[], yticks=[], xlim=(0, 1), ylim=(-0.03, 1.2))
    axes[0].set_ylabel("temperature")
    letters(axes, ["four straight pieces", "four curved ones", "short ones where it bends"])
    return fig


def t07_hats():
    """A line of pieces is a sum of hats."""
    fig, ax = figure(TEXT, 4.8)
    nodes, heights = np.arange(7), np.array([0.25, 0.75, 1.15, 0.95, 0.55, 0.7, 0.4])
    x = np.linspace(0, 6, 601)
    for k, (node, height) in enumerate(zip(nodes, heights)):
        hat = height * np.clip(1 - np.abs(x - node), 0, None)
        chosen = k == 3
        ax.fill_between(x, hat, color=ORANGE if chosen else BLUE, alpha=0.6 if chosen else 0.1, lw=0)
        ax.plot(x[hat > 0], hat[hat > 0], color=ORANGE if chosen else BLUE, lw=1.4 if chosen else 0.8)
    ax.plot(nodes, heights, "o-", color=RED, lw=2, ms=5)
    ax.annotate("", (3, 0), (3, 0.95), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=1, shrinkB=3))
    ax.text(3.06, 0.32, "$T_3$", va="center")
    ax.set(xticks=nodes, yticks=[], xlabel="node", ylabel="temperature", xlim=(0, 6), ylim=(0, 1.32))
    return fig


def t07_mesh():
    """Meshes: a grid of squares, triangles that get smaller where it matters, and a curved mantle."""
    from matplotlib.tri import Triangulation

    fig, axes = figure(FULL, 5.6, 1, 3)
    a, b, c = axes
    for ax in (a, b):
        bare(ax, (-0.02, 1.02), (1.02, -0.02), equal=True)
    for k in np.linspace(0, 1, 13):
        a.plot([k, k], [0, 1], color=BLUE, lw=0.7)
        a.plot([0, 1], [k, k], color=BLUE, lw=0.7)
    rows = 1 - np.cumsum(np.r_[0, np.geomspace(0.025, 0.2, 8)]) / np.geomspace(0.025, 0.2, 8).sum()
    points = []
    for i, z in enumerate(1 - rows):
        count = max(3, int(round(0.62 / max(np.diff(1 - rows)[min(i, 7)], 0.03))))
        points += [((k + (0.5 if i % 2 and 0 < k < count - 1 else 0)) / (count - 1), z) for k in range(count)]
    points = np.array([(min(x, 1), z) for x, z in points])
    b.triplot(Triangulation(points[:, 0], points[:, 1]), color=BLUE, lw=0.7)
    bare(c, (-2.25, 2.25), (-2.25, 2.25), equal=True)
    radii, angles = np.linspace(1.2, 2.2, 6), np.linspace(0, 2 * np.pi, 41)
    for r in radii:
        c.plot(r * np.cos(angles), r * np.sin(angles), color=BLUE, lw=0.7)
    for angle in angles:
        c.plot([1.2 * np.cos(angle), 2.2 * np.cos(angle)], [1.2 * np.sin(angle), 2.2 * np.sin(angle)], color=BLUE, lw=0.7)
    letters(axes, ["the grid of T06", "small where it matters", "a slice through the mantle"])
    return fig
