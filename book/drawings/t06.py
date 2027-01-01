"""Drawings for T06: convection."""

import numpy as np
from cmcrameri import cm

from .common import BLUE, COLD, FULL, GREY, HOT, INK, ORANGE, PALE, PLATE, RED, TEXT, WARM, arrow, bare, figure, letters


def t06_loop():
    """How heat makes flow, and flow carries heat."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = figure(TEXT, 4.6)
    bare(ax, (0, TEXT), (4.6, 0))
    places = [(2.05, 1.0, "hot rock expands\nand gets lighter"), (10.3, 1.0, "light rock rises,\nheavy rock sinks"), (6.2, 3.7, "the flow carries heat up\nand brings cold rock down")]
    for x, y, words in places:
        wide = 3.7 if y < 3 else 4.6
        ax.add_patch(FancyBboxPatch((x - wide / 2 + 0.1, y - 0.6), wide - 0.2, 1.2, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor="#c9dcef", alpha=0.8, lw=0))
        ax.text(x, y, words, ha="center", va="center", linespacing=1.2)
    for start, end, bend in (((4.1, 0.95), (8.2, 0.95), 0.0), ((9.9, 1.95), (8.75, 3.35), -0.2), ((3.65, 3.35), (2.5, 1.95), -0.2)):
        arrow(ax, start, end, colour=ORANGE, width=2.4, head=13, connectionstyle=f"arc3,rad={bend}")
    ax.text(6.15, 0.55, "gravity", ha="center", va="center", color=GREY)
    return fig


def t06_race():
    """A hot blob that rises, in a stiff and in a soft mantle."""
    from matplotlib.patches import Circle, Rectangle

    fig, axes = figure(TEXT, 5.4, 1, 2)
    for ax, arrives in zip(axes, (False, True)):
        bare(ax, (0, 5), (4.3, -0.15), equal=True)
        ax.add_patch(Rectangle((0, 0), 5, 4, color="#e3ecf4", lw=0))
        ax.add_patch(Rectangle((0, 3.85), 5, 0.15, color=HOT, lw=0))
        ax.add_patch(Rectangle((0, 0), 5, 0.15, color=COLD, lw=0))
        steps = [(3.2, 1.0), (2.85, 0.5), (2.6, 0.18)] if not arrives else [(3.2, 1.0), (2.05, 0.93), (0.9, 0.85)]
        for k, (z, heat) in enumerate(steps):
            for r in np.linspace(1.0 if not arrives else 0.62, 0.05, 22):
                spread = 0.42 * (1 + (0.55 * k if not arrives else 0.08 * k))
                ax.add_patch(Circle((1.1 + 1.4 * k, z), spread * r, color=HOT, alpha=0.16 * heat, lw=0))
        if arrives:
            arrow(ax, (0.5, 3.2), (0.5, 0.9), width=1.4, head=9)
    letters(axes, ["it cools before it gets anywhere", "it arrives hot"])
    return fig


def t06_layers():
    """A convecting mantle, and its temperature with depth."""
    fig, (a, b) = figure(FULL, 6.6, 1, 2, width_ratios=[1.75, 1])
    x, z = np.meshgrid(np.linspace(0, 6, 420), np.linspace(0, 2.9, 220))
    cell = 3.0
    phase = np.pi * x / cell
    layer = lambda distance, age: np.exp(-(distance / (0.10 + 0.17 * np.sqrt(age))))  # noqa: E731
    age_top, age_base = (1 - np.cos(phase)) / 2, (1 + np.cos(phase)) / 2
    temperature = 0.52 - 0.52 * layer(z, age_top) + 0.40 * layer(2.9 - z, age_base)
    temperature += 0.42 * np.exp(-(((x % (2 * cell)) / 0.13) ** 2)) * np.clip(z, 0.2, 2.7) / 2.9 + 0.42 * np.exp(-(((x - 2 * cell) / 0.13) ** 2)) * z / 2.9
    temperature -= 0.46 * np.exp(-(((x - cell) / 0.15) ** 2)) * np.exp(-((z / 2.2) ** 4))
    bare(a, (0, 6), (2.98, -0.35))
    a.imshow(temperature, cmap=cm.roma_r, extent=(0, 6, 2.9, 0), aspect="auto", vmin=0, vmax=1, interpolation="bilinear")
    for start, end in (((0.5, 0.55), (2.35, 0.55)), ((5.5, 0.55), (3.65, 0.55)), ((3.42, 1.0), (3.42, 2.1)), ((2.58, 1.0), (2.58, 2.1)), ((2.3, 2.42), (0.6, 2.42)), ((3.7, 2.42), (5.4, 2.42)), ((0.32, 2.05), (0.32, 1.0)), ((5.68, 2.05), (5.68, 1.0))):
        arrow(a, start, end, width=1.1, head=8)
    a.text(1.5, -0.2, "plate", ha="center", va="center")
    a.text(3.0, -0.2, "sinking plate", ha="center", va="center")
    a.text(0.02, -0.2, "ridge", ha="left", va="center")
    a.text(5.98, -0.2, "ridge", ha="right", va="center")
    a.set(xlim=(0, 6), ylim=(2.98, -0.35))
    depth = np.linspace(0, 2.9, 400)
    profile = 0.52 - 0.52 * np.exp(-depth / 0.13) + 0.48 * np.exp(-(2.9 - depth) / 0.13)
    b.plot(profile, depth, color=HOT, lw=2)
    b.plot([0, 1], [0, 2.9], color=GREY, lw=1, ls=(0, (4, 3)))
    b.axhspan(0, 0.36, color=COLD, alpha=0.16, lw=0)
    b.axhspan(2.54, 2.9, color=HOT, alpha=0.14, lw=0)
    b.text(0.98, 0.19, "cold layer", ha="right", va="center")
    b.text(0.02, 2.73, "hot layer", ha="left", va="center")
    b.text(0.145, 1.35, "conduction\nalone", ha="center", va="center", color=GREY, linespacing=1.1)
    b.set(ylim=(2.9, 0), xlim=(0, 1), xlabel="temperature", ylabel="depth", xticks=[0, 1], xticklabels=["cold", "hot"], yticks=[])
    letters([a, b])
    return fig


def t06_budget():
    """The budget of a cell: what comes in through its four sides, and what goes out."""
    from matplotlib.patches import Rectangle

    fig, ax = figure(TEXT, 4.3)
    bare(ax, (-4.2, 4.2), (2.05, -2.05), equal=True)
    ax.add_patch(Rectangle((-1, -1), 2, 2, color=WARM, alpha=0.5, lw=0))
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, edgecolor=GREY, lw=1))
    for start, end, size in (((-2.0, 0), (-0.7, 0), 3.2), ((0.7, 0), (2.0, 0), 1.4), ((0, 1.95), (0, 0.7), 2.4), ((0, -0.7), (0, -1.95), 2.0)):
        arrow(ax, start, end, colour=HOT, width=size, head=6 + 3.2 * size)
    ax.text(0, 0, "warmer", ha="center", va="center")
    ax.text(-2.15, 0, "in: 8", ha="right", va="center")
    ax.text(2.15, 0, "out: 3", ha="left", va="center")
    ax.text(0.35, 1.7, "in: 5", ha="left", va="center")
    ax.text(0.35, -1.6, "out: 4", ha="left", va="center")
    return fig
