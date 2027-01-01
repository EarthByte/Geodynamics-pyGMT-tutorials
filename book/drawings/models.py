"""Drawings for the chapter on what a model is."""

import numpy as np
from matplotlib.patches import Arc, Circle, Polygon, Rectangle

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, LOWER_CRUST, MANTLE, ORANGE, PALE, RED, TEXT, UPPER_CRUST, WARM, arrow, bare, figure, letters

MYR = 3.156e13


def models_drums():
    """The model that Griggs made: two drums, a liquid and a crust."""
    fig, ax = figure(TEXT, 5.4)
    bare(ax, (0, 12.4), (0, 5.2), equal=True)
    ax.add_patch(Rectangle((1.2, 0.35), 10, 3.75, fc="#d3e2f1", ec="none"))
    x = np.linspace(1.2, 11.2, 400)
    middle = np.exp(-((x - 6.2) / 0.62) ** 2)
    base, top = 3.55 - 0.18 * np.exp(-((x - 6.2) / 1.9) ** 2) - 1.25 * middle, 4.1 + 0.28 * middle
    thin = 0.24 * (np.exp(-((x - 1.9) / 1.3) ** 2) + np.exp(-((x - 10.5) / 1.3) ** 2))
    ax.fill_between(x, base + thin, top, color=UPPER_CRUST, lw=0)
    ax.plot([1.2, 1.2, 11.2, 11.2], [4.7, 0.35, 0.35, 4.7], color=INK, lw=1.6, solid_joinstyle="round")
    for centre, turn in ((3.7, 1), (8.7, -1)):
        ax.add_patch(Circle((centre, 1.8), 0.92, fc="white", ec=INK, lw=1.3))
        ax.plot(centre, 1.8, "o", ms=3, color=INK)
        ax.add_patch(Arc((centre, 1.8), 1.24, 1.24, theta1=35, theta2=145, color=RED, lw=1.5))
        end = np.radians(35 if turn > 0 else 145)
        tip = (centre + 0.62 * np.cos(end), 1.8 + 0.62 * np.sin(end))
        arrow(ax, (tip[0] - 0.10 * turn, tip[1] + 0.085), (tip[0] + 0.10 * turn, tip[1] - 0.13), RED, width=1.5, head=9)
    for sign in (1, -1):
        arrow(ax, (6.2 - 2.6 * sign, 3.08), (6.2 - 1.15 * sign, 3.05), BLUE)
        arrow(ax, (6.2 - 0.75 * sign, 1.75), (6.2 - 0.75 * sign, 0.85), BLUE)
    for words, place, target, side in (("a crust of soft, plastic stuff", (4.35, 4.95), (4.1, 4.0), "center"), ("root", (6.2, 3.12), None, "center"),
                                       ("a thick liquid", (8.7, 0.62), None, "center"), ("a drum that turns", (3.7, 0.62), None, "center")):
        if target:
            ax.annotate(words, target, place, ha=side, va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8, shrinkA=1, shrinkB=0))
        else:
            ax.text(*place, words, ha=side, va="center")
    return fig


def models_pieces():
    """What somebody who makes a model has to decide."""
    fig, axes = figure(FULL, 4.9, 1, 4)
    for ax in axes:
        bare(ax, (-0.6, 4.6), (-0.95, 3.35), equal=True)
    # what it is made of
    ax = axes[0]
    for (low, high), colour, name in (((2.1, 2.9), UPPER_CRUST, "upper crust"), ((1.45, 2.1), LOWER_CRUST, "lower crust"), ((0, 1.45), MANTLE, "mantle")):
        ax.add_patch(Rectangle((0, low), 4, high - low, fc=colour, ec="none"))
        ax.text(2, (low + high) / 2, name, ha="center", va="center")
    # how it begins
    ax = axes[1]
    z = np.linspace(0, 1, 200)
    warm = np.where(z < 0.5, z / 0.5 * 0.9, 0.9 + 0.1 * (z - 0.5) / 0.5)
    from cmcrameri import cm
    ax.imshow(np.repeat(warm[:, None], 2, 1), extent=(0, 4, 0, 2.9), cmap=cm.vik, vmin=0, vmax=1, origin="upper", aspect="auto", alpha=0.75)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((1.75, 1.75), 0.5, 0.36, fc=INK, ec="none"))
    ax.plot([2, 2], [1.75, 1.0], color="white", lw=0.8)
    ax.text(2, 0.72, "a weak spot", color="white", ha="center", va="center")
    # what happens at its edges
    ax = axes[2]
    ax.add_patch(Rectangle((0, 0), 4, 2.9, fc=PALE, ec=INK, lw=1.2))
    ax.text(2, 2.52, "0 °C", ha="center", va="center", color=COLD)
    ax.text(2, 0.38, "1300 °C", ha="center", va="center", color=HOT)
    for y in (0.75, 1.45, 2.15):
        arrow(ax, (0, y), (-0.58, y))
        arrow(ax, (4, y), (4.58, y))
    ax.text(2, 1.45, "pulled at\n1 cm a year", ha="center", va="center", linespacing=0.95)
    # how finely it is cut up
    ax = axes[3]
    ax.add_patch(Rectangle((0, 0), 4, 2.9, fc="white", ec=INK, lw=1.2))
    for x in np.arange(0.25, 4, 0.25):
        ax.plot([x, x], [0, 2.9], color=GREY, lw=0.5)
    for y in np.arange(0.2417, 2.9, 0.2417):
        ax.plot([0, 4], [y, y], color=GREY, lw=0.5)
    ax.add_patch(Rectangle((1.75, 0.725), 0.25, 0.2417, fc=ORANGE, ec=INK, lw=0.8))
    ax.plot([1.875, 1.875], [0.725, -0.3], color=INK, lw=0.9)
    ax.text(1.875, -0.58, "a cell, 2 km wide", ha="center", va="center")
    letters(axes, ["material", "beginning", "edges", "cells and steps"])
    return fig


def models_laws():
    """Three laws, each for one small piece of rock."""
    fig, axes = figure(FULL, 5.0, 1, 3)
    for ax in axes:
        bare(ax, (-2.5, 2.5), (-1.95, 1.95), equal=True)
        ax.add_patch(Rectangle((-0.8, -0.8), 1.6, 1.6, fc="#f3e3cf", ec=INK, lw=1.2))
    ax = axes[0]
    arrow(ax, (-2.3, 0), (-0.86, 0), BLUE, width=6.0, head=17)
    arrow(ax, (0.86, 0), (2.1, 0), BLUE, width=4.0, head=13)
    arrow(ax, (0, 0.86), (0, 1.75), BLUE, width=2.0, head=9)
    ax.text(-1.65, 0.62, "3 in", ha="center", va="center", color=BLUE)
    ax.text(1.55, 0.62, "2 out", ha="center", va="center", color=BLUE)
    ax.text(0.28, 1.4, "1 out", ha="left", va="center", color=BLUE)
    ax = axes[1]
    arrow(ax, (0, 0.25), (0, -0.62), INK, width=2.6, head=12)
    ax.text(0.16, 0.42, "weight", ha="center", va="center")
    arrow(ax, (0, -1.85), (0, -0.86), RED, width=2.6, head=12)
    arrow(ax, (0, 1.6), (0, 0.86), RED, width=1.6, head=9)
    ax.text(0.28, -1.45, "pressure", ha="left", va="center", color=RED)
    ax.text(0.28, 1.3, "pressure", ha="left", va="center", color=RED)
    for x in (-1.08, 1.08):
        arrow(ax, (x, -0.6), (x, 0.6), GREEN, width=1.8, head=10)
    ax.text(1.32, 0, "drag", ha="left", va="center", color=GREEN)
    ax.text(-1.32, 0, "drag", ha="right", va="center", color=GREEN)
    ax = axes[2]
    arrow(ax, (0, -1.85), (0, -0.86), HOT, width=3.6, head=13)
    arrow(ax, (0, 0.86), (0, 1.75), WARM, width=2.4, head=11)
    arrow(ax, (-2.3, 0), (-0.86, 0), HOT, width=2.0, head=10)
    ax.text(0.28, -1.45, "conducted in", ha="left", va="center")
    ax.text(0.28, 1.4, "conducted out", ha="left", va="center")
    ax.text(-1.62, 0.52, "carried in\nby the flow", ha="center", va="center", linespacing=0.9)
    ax.text(0, 0, "made\ninside", ha="center", va="center", color=HOT, linespacing=0.95)
    letters(axes, ["no rock is lost", "all forces cancel", "no heat is lost"])
    return fig


def models_scales():
    """How large and how slow the things are that the tutorials are about."""
    fig, ax = figure(FULL, 8.4)
    size = np.array([10.0, 2e7])
    ax.fill_between(size, size**2 / 1e-6 / MYR, 1e8, color="#fbe9d7", lw=0)
    ax.plot(size, size**2 / 1e-6 / MYR, color=RED)
    ax.plot(size, size / 0.05 / 1e6, color=BLUE)
    ax.set(xscale="log", yscale="log", xlim=(10, 1.6e7), ylim=(3.5e-7, 6e3), xlabel="size", ylabel="time")
    ax.set_xticks([10, 100, 1e3, 1e4, 1e5, 1e6, 1e7], ["10 m", "100 m", "1 km", "10 km", "100 km", "1000 km", "10 000 km"])
    ax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100, 1e3], ["1 year", "10 years", "100 years", "1000 years", "10 000 years", "100 000 years", "1 Myr", "10 Myr", "100 Myr", "1000 Myr"])
    ax.minorticks_off()
    ax.grid(color=PALE, lw=0.5)
    ax.set_axisbelow(True)
    things = [("a dyke cools", 20, 1.27e-5, "left", 1.3, 0.9), ("a sill 4 km thick cools", 4e3, 0.507, "right", 0.72, 1.9),
              ("land rises after an ice age", 1.5e6, 0.01, "center", 1, 0.36), ("a rift", 1.5e5, 8, "right", 0.8, 1.0),
              ("a mountain belt", 4e5, 40, "center", 0.8, 2.3), ("a plume rises", 2.9e6, 30, "center", 1, 0.4),
              ("a slab sinks to the core", 2.9e6, 230, "center", 0.8, 2.4)]
    for name, x, y, side, dx, dy in things:
        ax.plot(x, y, "o", ms=5, color=INK)
        ax.text(x * dx, y * dy, name, ha=side, va="center")
    ax.text(110, 12, "time enough for heat\nto creep through rock", color=RED, ha="center", va="center", linespacing=0.95)
    ax.text(4.5e4, 0.06, "a plate moves at\n5 cm a year", color=BLUE, ha="center", va="center", linespacing=0.95)
    return fig
