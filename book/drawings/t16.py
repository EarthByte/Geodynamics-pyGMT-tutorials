"""Drawings for T16: the clock of a mountain belt."""

import numpy as np
from matplotlib.patches import Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

ROOT, MANTLE = "#e7b184", "#c9cfd4"


def t16_stack():
    """A crust made twice as thick: at first cool, later hot."""
    from cmcrameri import cm

    fig, axes = figure(FULL, 7.4, 1, 3)
    # temperatures of the notebook (section 1, root kept): depth in km, degrees Celsius
    before = ((0, 0), (20, 447), (35, 638), (50, 804), (70, 1020))
    after = ((0, 0), (20, 264), (35, 403), (50, 517), (70, 640))
    later = ((0, 0), (20, 541), (35, 732), (50, 824), (70, 872))
    depth = np.linspace(0, 84, 400)
    for ax, profile, moho in zip(axes, (before, after, later), (35, 70, 70)):
        bare(ax, (-42, 142), (86, -5))
        z, celsius = zip(*profile)
        slope = (celsius[-1] - celsius[-2]) / (z[-1] - z[-2])
        T = np.where(depth <= 70, np.interp(depth, z, celsius), celsius[-1] + slope * (depth - 70))
        ax.imshow(T[:, None], extent=(0, 100, 84, 0), aspect="auto", cmap=cm.lajolla_r if hasattr(cm, "lajolla_r") else "YlOrRd", vmin=-150, vmax=1500)
        ax.plot([0, 100], [moho, moho], color=INK, lw=2)
        for level in (300, 600):
            place = np.interp(level, T, depth)
            ax.plot([0, 100], [place, place], color=INK, lw=0.8, ls=(0, (4, 3)))
            ax.text(104, place, f"{level} °C", va="center")
        ax.text(-4, moho, "Moho", ha="right", va="center")
        ax.add_patch(Rectangle((0, 0), 100, 84, fc="none", ec=INK, lw=0.9))
    letters(axes, ["before", "just thickened", "80 million years later"])
    return fig


def t16_melt():
    """Melt between the grains of a rock."""
    from scipy.spatial import Voronoi

    fig, axes = figure(FULL, 5.2, 1, 3)
    random = np.random.default_rng(11)
    side = np.arange(-1, 9)
    points = np.array([(i + 0.5 * (j % 2), 0.87 * j) for j in side for i in side], float) + random.uniform(-0.23, 0.23, (side.size ** 2, 2))
    cells = Voronoi(points)
    for ax, gap in zip(axes, (0.0, 0.07, 0.17)):
        bare(ax, (0.6, 6.2), (0.6, 5.2), equal=True)
        ax.add_patch(Rectangle((0.6, 0.6), 5.6, 4.6, fc=RED, alpha=0.85, ec="none"))
        window = Rectangle((0.6, 0.6), 5.6, 4.6, transform=ax.transData)
        for k, region in enumerate(cells.point_region):
            corners = cells.regions[region]
            if not corners or -1 in corners:
                continue
            shape = cells.vertices[corners]
            centre = shape.mean(axis=0)
            size = np.sqrt(((shape - centre) ** 2).sum(axis=1)).mean()
            shape = centre + (shape - centre) * (1 - gap / size)
            grain = Polygon(shape, fc=(PALE, ROOT, "#f1dcc4")[k % 3], ec=GREY if gap == 0 else "none", lw=0.7, joinstyle="round")
            ax.add_patch(grain)
            grain.set_clip_path(window)
    letters(axes, ["solid", "melt in films: weak", "a mush: it flows"])
    return fig


def t16_channel():
    """The weight of a plateau squeezes its weak lower crust out."""
    fig, ax = figure(TEXT, 5.2)
    bare(ax, (0, 600), (92, -14))
    x = np.linspace(0, 600, 700)
    step = 1 / (1 + np.exp((x - 330) / 30))
    surface, moho = -5 * step, 35 + 30 * step
    ax.fill_between(x, moho, 92, color=MANTLE, lw=0)
    ax.fill_between(x, surface, moho, color=ROOT, lw=0)
    top, base = 28 + 6 * step, 32 + 26 * step
    ax.fill_between(x, top, base, color=RED, alpha=0.35, lw=0)
    ax.plot(x, surface, color=INK, lw=1.3)
    ax.plot(x, moho, color=GREY, lw=1)
    for place in (70, 150, 230):
        arrow(ax, (place, -13), (place, -6.4), INK, width=1.4)
    for z in (40, 46, 52):
        arrow(ax, (215, z), (300 if z == 46 else 278, z), RED, width=1.7)
    ax.text(110, 15, "cold upper crust", ha="center", va="center")
    ax.text(110, 46, "hot, weak crust", ha="center", va="center")
    ax.text(110, 80, "mantle", ha="center", va="center")
    ax.text(500, -7, "lowland", ha="center", va="center")
    return fig
