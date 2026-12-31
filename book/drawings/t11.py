"""Drawings for T11: a surface that moves."""

import numpy as np
from matplotlib.patches import Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters

WATER, ROOT = "#cfe0ee", "#e7b184"


def t11_float():
    """Wood on water, and crust on mantle."""
    fig, axes = figure(FULL, 5.6, 1, 2, width_ratios=(1, 1.25))
    a, b = axes
    bare(a, (0, 10), (-6.4, 2.6))
    a.add_patch(Rectangle((0, -6.4), 10, 6.4, fc=WATER, ec="none"))
    for x, thick in ((0.7, 1.6), (2.7, 3.4), (4.9, 7.0), (7.1, 3.4), (8.7, 1.0)):
        wide = 1.2 if x > 8 else 1.5
        a.add_patch(Rectangle((x, -0.78 * thick), wide, thick, fc=ROOT, ec=GREY, lw=0.8))
    a.plot([0, 10], [0, 0], color=BLUE, lw=1.1, zorder=0)
    a.text(0.15, -5.95, "water", color=BLUE, va="center")
    bare(b, (0, 400), (75, -14))
    x = np.linspace(0, 400, 400)
    height = 4.6 * np.exp(-((x - 130) / 38) ** 2) - 3.6 * np.exp(-((x - 315) / 40) ** 2)
    moho = 35 + 5.3 * height
    b.fill_between(x, moho, 75, color="#c9cfd4", lw=0)
    b.fill_between(x, -2.2 * height, moho, color=ROOT, lw=0)
    b.plot(x, -2.2 * height, color=INK, lw=1.2)
    b.plot(x, moho, color=GREY, lw=1)
    b.axhline(0, color=GREY, lw=0.7, ls=(0, (3, 3)), zorder=0)
    b.text(130, 27, "crust", ha="center", va="center")
    b.text(20, 68, "mantle", va="center")
    b.text(130, 65.5, "root", ha="center", va="center", color=RED)
    b.text(315, 13.0, "thin crust", ha="center", va="center")
    letters(axes, ["wood on water", "crust on mantle"])
    return fig


def t11_base():
    """A box with a floor, and one that floats."""
    fig, axes = figure(FULL, 5.4, 1, 2)
    for ax, floating in zip(axes, (False, True)):
        bare(ax, (-34, 234), (128, -12), equal=True)
        top = 5 if floating else 10
        ax.add_patch(Rectangle((0, 0), 200, 100, fc="none", ec=GREY, lw=0.8, ls=(0, (3, 3))))
        if floating:
            x = np.linspace(0, 200, 200)
            surface = 11 * np.exp(-((x - 100) / 15) ** 2) - 4.5 * (np.exp(-((x - 58) / 17) ** 2) + np.exp(-((x - 142) / 17) ** 2))
            ax.add_patch(Polygon(list(zip(x, surface)) + [(200, 100), (0, 100)], fc=PALE, ec="none"))
            ax.plot(x, surface, color=INK, lw=1.8)
            for place in (25, 75, 125, 175):
                arrow(ax, (place, 124), (place, 103), ORANGE, width=1.6)
        else:
            ax.add_patch(Rectangle((0, top), 200, 100 - top, fc=PALE, ec="none"))
            ax.plot([0, 200], [top, top], color=INK, lw=1.8)
            ax.plot([0, 200], [100.8, 100.8], color=INK, lw=3)
            for place in (50, 150):
                arrow(ax, (place, -11), (place, 7.5), INK, width=1.2)
        for place, way in ((-3, -1), (203, 1)):
            for z in (35, 65):
                arrow(ax, (place, z), (place + 28 * way, z), INK, width=1.4)
    letters(axes, ["on a floor, the whole box sinks", "afloat, mantle comes in from below"])
    return fig


def t11_flanks():
    """Why the shoulders of a rift stand high."""
    fig, axes = figure(FULL, 4.4, 1, 3)
    x = np.linspace(0, 300, 601)
    middle = np.abs(x - 150) < 24
    bend = 7.5 * np.exp(-np.abs(np.abs(x - 150) - 24) / 45) * np.cos(np.abs(np.abs(x - 150) - 24) / 45)
    for ax, stage in zip(axes, range(3)):
        bare(ax, (-6, 306), (46, -20))
        surface = np.zeros_like(x)
        if stage > 0:
            surface = np.where(middle, 13.0, 0.0)
        if stage == 2:
            surface = np.where(middle, 11.0, -bend)
        for part in (x <= 126, middle, x >= 174) if stage else (x >= 0,):
            ax.fill_between(x[part], surface[part], surface[part] + 25, color=ROOT, lw=0)
            ax.plot(x[part], surface[part], color=INK, lw=1.4)
        if stage > 0:
            for place in (126, 174):
                ax.plot([place] * 2, [-7 if stage == 2 else 0, 38 if stage == 1 else 36], color=RED, lw=1.6)
        ax.axhline(0, color=GREY, lw=0.7, ls=(0, (3, 3)), zorder=0)
    arrow(axes[0], (110, 12), (60, 12), INK, width=1.4)
    arrow(axes[0], (190, 12), (240, 12), INK, width=1.4)
    arrow(axes[1], (150, -14), (150, 10), INK, width=1.4)
    for place in (108, 192):
        arrow(axes[2], (place, 44), (place, 26), INK, width=1.4)
    letters(axes, ["the plate is pulled", "its middle drops", "relieved, it springs up"])
    return fig
