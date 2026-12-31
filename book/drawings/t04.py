"""Drawings for T04: slow flow."""

import numpy as np

from .common import BLUE, COLD, FULL, GREEN, GREY, HOT, INK, ORANGE, PALE, RED, TEXT, WARM, arrow, bare, figure, letters


def t04_viscosity():
    """How stiff things are, from water to a cold plate."""
    fig, ax = figure(FULL, 3.0)
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=1)
    things = [(1e-3, "water"), (10, "honey"), (2.3e8, "pitch"), (1e14, "glacier ice"), (1e18, "rock salt"), (1e21, "mantle"), (1e24, "cold plate")]
    for (value, words), colour in zip(things, (COLD, ORANGE, INK, "#74b4d8", "#c9b6a0", HOT, GREEN)):
        ax.plot(value, 0, "o", ms=8, color=colour, zorder=3)
        ax.text(value, 0.17, words, ha="center", va="bottom")
    ax.set(xlim=(1e-5, 1e26), ylim=(-0.3, 0.55), yticks=[], xticks=[1e-3, 1, 1e3, 1e6, 1e9, 1e12, 1e15, 1e18, 1e21, 1e24], xlabel="viscosity (Pa s)")
    ax.spines["left"].set_visible(False)
    ax.minorticks_off()
    return fig


def t04_shear():
    """What viscosity means: a fluid between two plates."""
    from matplotlib.patches import Rectangle

    fig, (a, b) = figure(TEXT, 5.4, 1, 2, width_ratios=[1.25, 1])
    bare(a, (-0.35, 5.4), (-0.75, 3.35))
    a.add_patch(Rectangle((0, 0), 5, 2.4, color=WARM, alpha=0.35, lw=0))
    for y in (-0.32, 2.4):
        a.add_patch(Rectangle((0, y), 5, 0.32, color=GREY, lw=0))
    for height in np.linspace(0.4, 2.0, 5):
        arrow(a, (1.0, height), (1.0 + 1.5 * height / 2.4, height), colour=BLUE, width=1.4)
    a.plot([1.0, 2.5], [0, 2.4], color=BLUE, lw=1, ls=(0, (4, 3)))
    arrow(a, (1.6, 3.0), (3.9, 3.0), width=1.8, head=10)
    a.text(4.05, 3.0, "force", va="center")
    a.annotate("", (4.3, 0), (4.3, 2.4), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    a.text(4.45, 1.2, "$h$", va="center")
    a.text(2.65, 1.75, "speed", color=BLUE, va="center")
    rate = np.linspace(0, 1, 2)
    for slope, words, colour, where in ((0.95, "stiff", RED, 0.62), (0.28, "soft", COLD, 0.72)):
        b.plot(rate, slope * rate, color=colour, lw=2)
        b.text(where, slope * where + 0.09, words, color=colour, ha="right")
    b.set(xlabel="strain rate", ylabel="stress", xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    letters([a, b])
    return fig


def t04_balance():
    """The forces on a heavy body that sinks, and on a small block of the rock around it."""
    from matplotlib.patches import Circle, Rectangle

    fig, (a, b) = figure(TEXT, 6.0, 1, 2)
    bare(a, (-3, 3), (3, -3), equal=True)
    a.add_patch(Rectangle((-3, -3), 6, 6, color=WARM, alpha=0.3, lw=0))
    x, z = np.meshgrid(np.linspace(-3, 3, 60), np.linspace(-3, 3, 60))
    r = np.hypot(x, z).clip(1)
    speed_z = 0.75 / r + 0.25 / r**3 + (z**2 / r**2) * (0.75 / r - 0.75 / r**3)
    speed_x = (x * z / r**2) * (0.75 / r - 0.75 / r**3)
    a.streamplot(x, z, speed_x, speed_z, color="#c79a6b", linewidth=0.7, density=0.55, arrowsize=0.7)
    a.add_patch(Circle((0, 0), 1, color=COLD, lw=0, zorder=3))
    arrow(a, (0, 0.1), (0, 1.9), colour=INK, width=2.4, head=12, zorder=4)
    for side in (-1.12, 1.12):
        arrow(a, (side, 0.75), (side, -0.75), colour=RED, width=2, head=10, zorder=4)
    a.text(0.2, 2.15, "weight", va="center", bbox=dict(facecolor="#fae8d5", edgecolor="none", pad=1.2), zorder=5)
    a.text(1.4, -0.95, "drag", color=RED, va="center", bbox=dict(facecolor="#fae8d5", edgecolor="none", pad=1.2), zorder=5)
    bare(b, (-3, 3), (3, -3), equal=True)
    b.add_patch(Rectangle((-1.1, -1.1), 2.2, 2.2, color=WARM, alpha=0.55, lw=0))
    for start, end in (((0, -2.6), (0, -1.5)), ((0, 2.75), (0, 1.5)), ((-2.7, 0), (-1.5, 0)), ((2.7, 0), (1.5, 0))):
        arrow(b, start, end, colour=BLUE, width=2, head=10)
    for start, end in (((-0.95, -1.3), (0.95, -1.3)), ((0.95, 1.3), (-0.95, 1.3)), ((-1.3, -0.95), (-1.3, 0.95)), ((1.3, 0.95), (1.3, -0.95))):
        arrow(b, start, end, colour=RED, width=1.4, head=8)
    arrow(b, (0, -0.35), (0, 0.6), colour=INK, width=2, head=10)
    b.text(0.22, -2.25, "pressure", color=BLUE, va="center")
    b.text(1.5, 1.05, "drag of the\nneighbours", color=RED, va="center", linespacing=1.1)
    b.text(0.14, 0.12, "weight", va="center")
    letters([a, b])
    return fig


def t04_grid():
    """Why the unknowns of a cell stand in different places."""
    from matplotlib.patches import Circle

    fig, (a, b) = figure(TEXT, 5.6, 1, 2)
    bare(a, (-0.75, 4.75), (4.75, -0.75), equal=True)
    for i in range(5):
        for k in range(5):
            high = (i + k) % 2 == 0
            a.add_patch(Circle((k, i), 0.36, color=HOT if high else "#a9c6e0", lw=0))
            a.text(k, i, "+" if high else "–", ha="center", va="center", color="white" if high else INK, fontsize=10)
    bare(b, (-0.45, 2.45), (2.45, -0.45), equal=True)
    for k in range(3):
        b.plot([k, k], [0, 2], color=GREY, lw=0.9, zorder=0)
        b.plot([0, 2], [k, k], color=GREY, lw=0.9, zorder=0)
    for i in range(2):
        for k in range(2):
            b.plot(k + 0.5, i + 0.5, "o", ms=9, color=GREEN)
            b.text(k + 0.6, i + 0.38, "$P$", color=GREEN)
    for i in range(2):
        for k in range(3):
            arrow(b, (k - 0.15, i + 0.5), (k + 0.17, i + 0.5), colour=BLUE, width=2, head=9)
    for i in range(3):
        for k in range(2):
            arrow(b, (k + 0.5, i - 0.15), (k + 0.5, i + 0.17), colour=RED, width=2, head=9)
    b.text(1.2, 0.36, "$v_x$", color=BLUE)
    b.text(0.3, 1.05, "$v_z$", color=RED, va="top", ha="center")
    letters([a, b])
    return fig


def t04_made():
    """How a solution is manufactured to test a solver."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = figure(FULL, 3.3)
    bare(ax, (0, FULL), (3.3, 0))
    boxes = [("1  Choose a flow,\nany flow you like", PALE), ("2  Put it into the\nequation: which force\nwould make it?", PALE), ("3  Give this force\nto the solver", "#c9dcef"), ("4  Compare its flow\nwith the one that\nyou chose", "#c9dcef")]
    for k, (words, colour) in enumerate(boxes):
        left = 0.1 + k * 4.35
        ax.add_patch(FancyBboxPatch((left + 0.1, 0.55), 3.55, 2.1, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor=colour, alpha=0.75, lw=0))
        ax.text(left + 1.87, 1.6, words, ha="center", va="center", linespacing=1.25)
        if k < 3:
            arrow(ax, (left + 3.85, 1.6), (left + 4.33, 1.6), width=1.5, head=9)
    return fig
