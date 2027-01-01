"""Drawings for T02: cooling in two dimensions."""

import numpy as np
from scipy.special import erf

from .common import BLUE, FULL, GREEN, GREY, HOT, INK, LOWER_CRUST, ORANGE, PALE, PINK, RED, SEDIMENT, TEXT, UPPER_CRUST, WARM, arrow, bare, figure, letters


def t02_scene():
    """Sills in a sedimentary basin, and what they do to the rock around them."""
    from matplotlib.patches import Polygon

    fig, ax = figure(FULL, 6.6)
    bare(ax, (0, 100), (30, -7))
    x = np.linspace(0, 100, 200)
    layers = [0, 4.5, 9, 13, 17.5, 22, 30]
    colours = [SEDIMENT, "#d9c48f", "#8f8a80", "#e3cf9d", "#cdb887", UPPER_CRUST]
    bend = lambda depth: depth + depth / 22 * 1.6 * np.cos(2 * np.pi * (x - 50) / 130)  # noqa: E731
    for top, bottom, colour in zip(layers[:-1], layers[1:], colours):
        ax.fill_between(x, bend(top) if top else 0 * x, bend(bottom) if bottom < 30 else 30 + 0 * x, color=colour, lw=0)
    for left, right, depth, thick in ((12, 47, 11.3, 1.5), (40, 88, 16.6, 1.9)):
        middle = depth + depth / 22 * 1.6 * np.cos(2 * np.pi * (x - 50) / 130)
        inside = (x > left) & (x < right)
        for k in range(12, 0, -1):
            ax.fill_between(x[inside], (middle - thick / 2 - k * 0.17)[inside], (middle + thick / 2 + k * 0.17)[inside], color="#e0742f", alpha=0.055, lw=0)
        ax.fill_between(x[inside], (middle - thick / 2)[inside], (middle + thick / 2)[inside], color="#7d1111", lw=0)
    for start, end in (((63, 30), (63.4, 18.9)), ((43.5, 17.9), (44.2, 13.7))):
        ax.plot(*zip(start, end), color="#7d1111", lw=3)
    for foot, depth in ((14.0, 10.6), (85.0, 14.8)):
        ax.add_patch(Polygon([(foot - 0.7, depth), (foot + 0.7, depth), (foot + 1.7, 0), (foot - 1.7, 0)], color="#6d675c", lw=0))
        for shift in (-1.3, 0, 1.3):
            arrow(ax, (foot + shift, -0.7), (foot + 1.6 * shift, -4.6), colour=GREY, width=1.1, head=7)
    ax.plot([0, 100], [0, 0], color=INK, lw=1)
    ax.text(19, -3.0, "gas", va="center")
    ax.text(30, 16.3, "sill", ha="center", va="center")
    ax.text(74, 9.7, "baked rock", ha="center", va="center")
    arrow(ax, (74, 10.9), (74, 13.7), width=0.9, head=7)
    ax.text(97.5, 2.5, "sediments", ha="right", va="center")
    ax.text(97.5, 27, "basement", ha="right", va="center")
    return fig


def t02_star():
    """The neighbours of a point in one and in two dimensions."""
    fig, (a, b) = figure(TEXT, 4.9, 1, 2)
    for ax, both in ((a, False), (b, True)):
        bare(ax, (-2.6, 2.6), (2.45, -2.45), equal=True)
        for row in (range(-2, 3) if both else [0]):
            ax.plot(range(-2, 3), [row] * 5, "o", color=PALE, ms=7, zorder=1)
        joined = [(-1, 0), (1, 0)] + ([(0, -1), (0, 1)] if both else [])
        for x, z in joined:
            ax.plot([0, x], [0, z], color=ORANGE, lw=2.4, zorder=2)
            ax.plot(x, z, "o", color=BLUE, ms=9, zorder=3)
        ax.plot(0, 0, "o", color=RED, ms=9, zorder=3)
    letters([a, b], ["along a line: two neighbours", "in a section: four"])
    return fig


def excess(z, t, half=2.0, depth=30.0):
    """What a hot sheet adds to the geotherm, for z in km and t in thousand years; kappa = 31.56 km^2 per million years."""
    spread = 2 * np.sqrt(31.56 * max(t, 1e-6) / 1000)
    return 837 / 2 * (erf((half - (z - depth)) / spread) + erf((half + (z - depth)) / spread))


def t02_sum():
    """The temperature is the sum of the geotherm and of what the sill adds."""
    fig, axes = figure(FULL, 6.4, 1, 3, sharey=True)
    z = np.linspace(0, 70, 400)
    geotherm = 1300 * z / 100
    for t, colour in ((0.001, RED), (200, ORANGE)):
        axes[1].plot(excess(z, t), z, color=colour)
        axes[2].plot(geotherm + excess(z, t), z, color=colour)
    axes[0].plot(geotherm, z, color=INK)
    axes[1].axvline(0, color=GREY, lw=0.7)
    axes[2].plot(geotherm, z, color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=0)
    axes[0].set(ylim=(70, 0), ylabel="depth (km)", xlabel="temperature (°C)", xlim=(-60, 1350))
    axes[1].set(xlabel="excess (degrees)", xlim=(-60, 1350))
    axes[2].set(xlabel="temperature (°C)", xlim=(-60, 1350))
    axes[1].plot([], [], color=RED, label="at first")
    axes[1].plot([], [], color=ORANGE, label="after 200 000 years")
    axes[1].legend(frameon=False, loc="lower right")
    letters(axes, ["the geotherm", "plus the sill", "gives the temperature"])
    return fig


def t02_shapes():
    """How the middle of a sheet, a cylinder and a ball of the same radius cools."""
    fig, ax = figure(TEXT, 5.8)
    t = np.linspace(1e-3, 3, 600)
    sheet = erf(1 / (2 * np.sqrt(t)))
    for values, colour, words, where in ((sheet, BLUE, "sheet", 1.9), (1 - np.exp(-1 / (4 * t)), GREEN, "cylinder", 1.35),
                                         (sheet - np.exp(-1 / (4 * t)) / np.sqrt(np.pi * t), RED, "ball", 0.62)):
        ax.plot(t, values, color=colour, lw=1.9)
        ax.text(where, np.interp(where, t, values) + 0.035, words, color=colour, ha="left", va="bottom")
    ax.axvline(1, color=GREY, lw=0.8, ls=(0, (4, 3)))
    ax.set(xlim=(0, 3), ylim=(0, 1.02), xlabel=r"time, in units of $a^2/\kappa$", ylabel="excess left in the middle", yticks=[0, 0.5, 1], yticklabels=["0", "half", "all"], xticks=[0, 1, 2, 3])
    return fig


def t02_aureole():
    """The highest temperature that the rock beside a sill ever reaches."""
    fig, ax = figure(TEXT, 5.4)
    t = np.logspace(-5, 3, 4000)[None]
    y = np.concatenate([np.linspace(0.5001, 0.8, 40), np.linspace(0.8, 3.5, 80)])[:, None]
    peak = (0.5 * (erf((0.5 - y) / (2 * np.sqrt(t))) + erf((0.5 + y) / (2 * np.sqrt(t))))).max(axis=1)
    ax.axvspan(-0.5, 0, color="#7d1111", lw=0)
    ax.text(-0.25, 0.5, "sill", color="white", rotation=90, ha="center", va="center")
    ax.fill_between(y[:, 0] - 0.5, peak, color=WARM, alpha=0.3, lw=0)
    ax.plot(y[:, 0] - 0.5, peak, color=HOT, lw=2)
    for where, words in ((0.5, "a quarter"), (1.0, "a sixth"), (2.0, "a tenth")):
        value = np.interp(where + 0.5, y[:, 0], peak)
        ax.plot([where, where], [0, value], color=GREY, lw=0.8)
        ax.plot(where, value, "o", color=HOT, ms=5)
        ax.text(where + 0.05, value + 0.025, words, va="bottom")
    ax.set(xlim=(-0.5, 3), ylim=(0, 0.62), xlabel="distance from the contact, in thicknesses of the sill", ylabel="highest excess ever reached",
           yticks=[0, 0.25, 0.5], yticklabels=["0", "¼", "½"], xticks=[0, 1, 2, 3])
    return fig


def t02_matrix():
    """A small grid whose points have been numbered, and the matrix that couples them."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Circle

    fig, (a, b) = figure(TEXT, 6.2, 1, 2)
    nx, nz = 6, 5
    bare(a, (-0.6, nx - 0.4), (nz - 0.4, -0.6), equal=True)
    middle = 2 * nx + 2
    near = {middle - 1: BLUE, middle + 1: BLUE, middle - nx: GREEN, middle + nx: GREEN, middle: RED}
    for k in range(nx * nz):
        a.add_patch(Circle((k % nx, k // nx), 0.34, color=near.get(k, PALE), lw=0, zorder=2))
        a.text(k % nx, k // nx, str(k), ha="center", va="center", color="white" if k in near else INK, zorder=3, fontsize=7.8)
    matrix = np.zeros((nx * nz, nx * nz))
    for k in range(nx * nz):
        matrix[k, k] = 3
        for step, kind in ((1, 1), (nx, 2)):
            if k + step < nx * nz and (step == nx or (k + 1) % nx):
                matrix[k, k + step] = matrix[k + step, k] = kind
    b.imshow(matrix, cmap=ListedColormap(["white", BLUE, GREEN, RED]), interpolation="nearest")
    b.axhspan(middle - 0.5, middle + 0.5, color=ORANGE, alpha=0.25, lw=0)
    b.set(xticks=[0, 10, 20, 29], yticks=[0, 10, 20, 29], xlabel="temperature of point", ylabel="equation of point")
    for side in b.spines.values():
        side.set_visible(True)
    letters([a, b])
    return fig
