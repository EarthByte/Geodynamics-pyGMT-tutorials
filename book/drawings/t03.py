"""Drawings for T03: advection."""

import numpy as np

from .common import BLUE, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters


def t03_carry():
    """What conduction does to a hot place, what flow does, and what both do together."""
    fig, axes = figure(FULL, 4.6, 1, 3, sharey=True)
    x = np.linspace(0, 10, 600)
    shape = lambda centre, width: 0.6 / np.sqrt(0.36 + width**2) * np.exp(-((x - centre) ** 2) / (0.36 + width**2))  # noqa: E731
    for ax, moves, spreads in zip(axes, (False, True, True), (True, False, True)):
        for k, colour in enumerate((PALE, WARM, HOT)):
            ax.plot(x, shape(2 + 2.9 * k * moves + 3 * (not moves), 0.62 * k * spreads), color=colour, lw=2)
        if moves:
            arrow(ax, (2.2, 1.13), (5.0, 1.13), width=1.1)
        ax.set(xticks=[], yticks=[], xlabel="position", ylim=(0, 1.25), xlim=(0, 10))
    axes[0].set_ylabel("temperature")
    letters(axes, ["conduction", "advection", "both"])
    return fig


def t03_peclet():
    """Whether heat is conducted or carried, for some places in the Earth."""
    fig, ax = figure(FULL, 5.2)
    things = [(0.016, "a basin that fills:\n0.1 mm a year, 5 km", 1), (0.95, "a mountain belt that erodes:\n1 mm a year, 30 km", -1),
              (32, "a rift:\n1 cm a year, 100 km", 1), (158, "a plate that sinks:\n5 cm a year, 100 km", -1), (4600, "the mantle:\n5 cm a year, 2900 km", 1)]
    ax.set_xscale("log")
    ax.axvspan(1e-3, 0.3, color=WARM, alpha=0.35, lw=0)
    ax.axvspan(3, 1e5, color="#a9c6e0", alpha=0.45, lw=0)
    ax.axhline(0, color=INK, lw=1)
    for value, words, side in things:
        ax.plot(value, 0, "o", color=INK, ms=6, zorder=3)
        ax.plot([value, value], [0, side * 0.3], color=GREY, lw=0.8)
        ax.text(value, side * 0.38, words, ha="center", va="bottom" if side > 0 else "top", linespacing=1.15)
    ax.text(1.4e-3, -0.83, "conduction wins", va="center", fontweight="bold")
    ax.text(7e4, -0.83, "flow wins", va="center", ha="right", fontweight="bold")
    ax.set(xlim=(1e-3, 1e5), ylim=(-1.05, 1.15), yticks=[], xlabel="Péclet number")
    ax.spines["left"].set_visible(False)
    ax.minorticks_off()
    return fig


def cells(ax, values, y, colour, first=0):
    from matplotlib.patches import Rectangle

    for k, value in enumerate(values):
        ax.add_patch(Rectangle((first + k, y), 1, 0.62, facecolor=colour, alpha=value, lw=0))
        ax.add_patch(Rectangle((first + k, y), 1, 0.62, fill=False, edgecolor=GREY, lw=0.6))


def t03_halfcell():
    """A sharp edge that moves by half a cell in each step, as it is and as cells can hold it."""
    from matplotlib.patches import Rectangle

    fig, (a, b) = figure(FULL, 5.4, 1, 2)
    row = np.array([1.0, 1, 1, 0, 0, 0, 0, 0])
    for step in range(5):
        y = 4 - step
        a.add_patch(Rectangle((0, y), 3 + step / 2, 0.62, color=HOT, lw=0))
        for k in range(8):
            a.add_patch(Rectangle((k, y), 1, 0.62, fill=False, edgecolor=GREY, lw=0.6))
        cells(b, row, y, HOT)
        for k, value in enumerate(row):
            if 0.02 < value < 0.98:
                b.text(k + 0.5, y + 0.31, f"{100 * value:.0f}", ha="center", va="center", fontsize=8, color="white" if value > 0.55 else INK)
        row = 0.5 * row + 0.5 * np.concatenate([[1.0], row[:-1]])
        a.text(-0.25, y + 0.31, "start" if step == 0 else f"step {step}", ha="right", va="center")
    for ax in (a, b):
        bare(ax, (-1.5, 8.1), (-0.15, 4.75))
    letters([a, b], ["what happens", "what the cells hold, in per cent"])
    return fig


def t03_reach():
    """Where the rock that arrives at a grid point has come from, for a short and a long timestep."""
    fig, axes = figure(TEXT, 5.3, 1, 2)
    for ax, courant in zip(axes, (0.5, 2.5)):
        bare(ax, (-3.75, 1.6), (-0.62, 1.42))
        for row, words in ((0, "now"), (1, "next")):
            ax.plot([-3.4, 1.4], [row, row], color=PALE, lw=1, zorder=0)
            ax.text(-3.7, row + 0.13, words, color=GREY)
            for k in range(-3, 2):
                ax.plot(k, row, "o", ms=7.5, color=BLUE if row == 0 else "white", mec=BLUE, mew=1.4, zorder=2)
        arrow(ax, (-courant, 0.03), (-0.06, 0.94), colour=ORANGE, width=2, head=9, zorder=1)
        ax.plot(-courant, 0, "D", ms=6, color=ORANGE, zorder=3)
        ax.plot([-1, 0], [-0.17, -0.17], color=RED, lw=3, solid_capstyle="butt")
        ax.text(-0.5, -0.25, "what upwind\nlooks at", ha="center", va="top", color=RED, linespacing=1.1)
        ax.text(0, 1.16, "$i$", ha="center", va="bottom")
    letters(axes, ["half a cell per step", "two and a half cells"])
    return fig


def t03_price():
    """How much the numerical diffusion of the upwind scheme adds to that of the rock."""
    fig, ax = figure(TEXT, 5.4)
    size = np.logspace(1.5, 4.5, 50)
    speed = 0.05 / (365.25 * 24 * 3600)
    ax.loglog(size / 1e3, speed * size / 2 / 1e-6, color=RED, lw=2)
    ax.axhline(1, color=INK, lw=1.1)
    ax.text(0.036, 1.25, "the diffusivity of rock")
    ax.plot(10, speed * 1e4 / 2 / 1e-6, "o", color=RED, ms=6)
    ax.text(9, 19, "cells of 10 km:\neight times as much", ha="right", va="center", linespacing=1.15)
    ax.set(xlabel="size of a cell (km)", ylabel="numerical / real diffusivity", xlim=(0.031, 31), ylim=(0.02, 40),
           xticks=[0.1, 1, 10], xticklabels=["0.1", "1", "10"], yticks=[0.1, 1, 10], yticklabels=["0.1", "1", "10"])
    ax.minorticks_off()
    return fig
