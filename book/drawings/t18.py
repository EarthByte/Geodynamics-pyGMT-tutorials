"""Drawings for T18: cold plates and hot ones."""

import numpy as np
from matplotlib.patches import Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

ROOT, MANTLE = "#e7b184", "#c9cfd4"


def t18_plates():
    """The same crust on a thick cold plate and on a thin hot one."""
    from cmcrameri import cm

    fig, ax = figure(TEXT, 6.6)
    bare(ax, (-60, 300), (152, -12))
    for x0, moho, base, name in ((0, 450, 126, "cold"), (160, 850, 58, "hot")):
        z = np.linspace(0, 150, 600)
        T = np.interp(z, (0, 35, base, 150), (0, moho, 1340, 1350))
        ax.imshow(T[:, None], extent=(x0, x0 + 110, 150, 0), aspect="auto", cmap=cm.lajolla_r if hasattr(cm, "lajolla_r") else "YlOrRd", vmin=-150, vmax=2150)
        ax.plot([x0, x0 + 110], [35, 35], color=INK, lw=2)
        ax.plot([x0, x0 + 110], [base, base], color="white", lw=1.6, ls=(0, (5, 3)))
        ax.add_patch(Rectangle((x0, 0), 110, 150, fc="none", ec=INK, lw=0.9))
        ax.text(x0 + 55, 26, f"Moho at {moho} °C", ha="center", va="center")
        ax.text(x0 + 55, base + 7.5, "base of the plate", ha="center", va="center", color="white")
        ax.text(x0 + 55, -7, name, ha="center", va="center", weight="bold")
    ax.text(-6, 0, "0 km", ha="right", va="center")
    ax.text(-6, 35, "35", ha="right", va="center")
    ax.text(-6, 126, "126", ha="right", va="center")
    ax.text(276, 58, "58", va="center")
    return fig


def t18_fold():
    """A cold plate folds, a hot one thickens."""
    fig, axes = figure(FULL, 5.2, 1, 2)
    x = np.linspace(0, 400, 500)
    for ax, cold in zip(axes, (True, False)):
        bare(ax, (-46, 446), (74, -20))
        if cold:
            wave = -9.5 * np.cos(2 * np.pi * (x - 200) / 262) * (0.45 + 0.55 * np.exp(-((x - 200) / 260) ** 2))
            top, moho = -wave, 36 - wave
            base = moho + 22
        else:
            belt = np.exp(-((x - 200) / 52) ** 2)
            side = np.exp(-((np.abs(x - 200) - 74) / 22) ** 2)
            top, moho = -7.5 * belt + 2.4 * side - 1.2, 38 + 17 * belt + 1.0 * side
            base = moho
        ax.fill_between(x, moho, 74, color=MANTLE, lw=0)
        if cold:
            ax.fill_between(x, moho, base, color=BLUE, alpha=0.45, lw=0)
        ax.fill_between(x, top, moho, color=ROOT, lw=0)
        ax.plot(x, top, color=INK, lw=1.4)
        ax.plot(x, moho, color=GREY, lw=1)
        for way, place in ((1, -42), (-1, 442)):
            arrow(ax, (place, 22), (place + 34 * way, 22), INK, width=2)
        if cold:
            ax.text(200, 57, "strong mantle", ha="center", va="center")
        else:
            ax.text(48, 60, "soft mantle", ha="center", va="center")
        ax.text(48, 24, "crust", ha="center", va="center")
    letters(axes, ["cold: it folds", "hot: it thickens"])
    return fig
