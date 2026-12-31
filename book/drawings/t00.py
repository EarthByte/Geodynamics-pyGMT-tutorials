"""Drawings for T00: pictures of model output."""

import numpy as np
from cmcrameri import cm

from .common import BLUE, FULL, GREY, INK, LOWER_CRUST, PALE, PLATE, TEXT, UPPER_CRUST, WARM, arrow, bare, figure, letters, plt


def cells(nz, nx):
    """The temperature of the notebook, on a grid of any size."""
    x, z = np.meshgrid(np.linspace(0, 1000, nx), np.linspace(0, 400, nz))
    return 1350 * z / 400 + 120 * np.cos(2 * np.pi * x / 500) * np.sin(np.pi * z / 400)


def t00_numbers():
    """From numbers to a picture."""
    fig, (a, b, c) = figure(FULL, 4.4, 1, 3, width_ratios=[1.12, 1, 1])
    table = cells(7, 8)
    bare(a, (-0.5, 7.5), (6.5, -0.5))
    for i, row in enumerate(table):
        for k, value in enumerate(row):
            a.text(k, i, f"{value:.0f}", ha="center", va="center", fontsize=7.8)
    b.imshow(table, cmap=cm.roma_r, extent=(0, 1000, 400, 0), aspect="auto", vmin=0, vmax=1350)
    c.imshow(cells(200, 300), cmap=cm.roma_r, extent=(0, 1000, 400, 0), aspect="auto", vmin=0, vmax=1350)
    fine = cells(200, 300)
    c.contour(np.linspace(0, 1000, 300), np.linspace(0, 400, 200), fine, levels=range(200, 1350, 200), colors=INK, linewidths=0.6)
    for ax in (b, c):
        ax.set(xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_visible(True)
    letters([a, b, c])
    return fig


def t00_exaggeration():
    """The same section to scale, and stretched upwards three times."""
    fig, (a, b) = figure(FULL, 6.7, 1, 2, width_ratios=[1, 1])
    for ax, stretch in ((a, 1), (b, 3)):
        bare(ax, (-20, 620), (640, -45), equal=True)
        s = lambda z: np.asarray(z, float) * stretch  # noqa: E731
        ax.fill([0, 600, 600, 0], s([0, 0, 200, 200]), color=WARM, alpha=0.35, lw=0)
        dip = np.tan(np.radians(30))
        ax.fill([0, 250, 250 + 200 / dip, 250 + 200 / dip - 80 / np.sin(np.radians(30)), 250 - 80 * np.tan(np.radians(15)), 0],
                s([0, 0, 200, 200, 80, 80]), color=PLATE, lw=0)
        ax.fill([250, 600, 600, 250 + 35 / dip], s([0, 0, 35, 35]), color=UPPER_CRUST, lw=0)
        ax.fill([250 + 35 / dip, 600, 600, 250 + 80 / dip], s([35, 35, 80, 80]), color=LOWER_CRUST, alpha=0.6, lw=0)
        ax.plot([0, 600, 600, 0, 0], s([0, 0, 200, 200, 0]), color=GREY, lw=0.8)
        angle = np.degrees(np.arctan(dip * stretch))
        turn = np.radians(np.linspace(0, angle, 40))
        ax.plot(250 + 95 * np.cos(turn), 95 * np.sin(turn), color=INK, lw=1)
        ax.text(250 + 122 * np.cos(np.radians(angle * 0.42)), 122 * np.sin(np.radians(angle * 0.42)), f"{angle:.0f}°", ha="center", va="center")
    letters([a, b], ["to scale", "heights stretched three times"])
    return fig


def lightness(colours):
    """How light colours look, from 0 for black to 100 for white (CIE L*)."""
    rgb = np.asarray(colours)[..., :3]
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = linear @ [0.2126, 0.7152, 0.0722]
    return np.where(y > 216 / 24389, 116 * np.cbrt(y) - 16, y * 24389 / 27)


def t00_colour():
    """The same numbers in the colours of the rainbow and in even ones, and what is left of both in grey."""
    fig, axes = figure(FULL, 8.2, 2, 3, width_ratios=[1, 1, 0.95])
    x, z = np.meshgrid(np.linspace(-1.5, 1.5, 300), np.linspace(-1, 1, 200))
    field = np.exp(-(x**2 + z**2) / 0.8)
    for row, colours in zip(axes, (plt.get_cmap("jet"), cm.batlow)):
        picture = colours(field)
        row[0].imshow(picture, aspect="auto")
        row[1].imshow(lightness(picture), cmap="gray", vmin=0, vmax=100, aspect="auto")
        for ax in row[:2]:
            ax.set(xticks=[], yticks=[])
        value = np.linspace(0, 1, 400)
        row[2].scatter(value, lightness(colours(value)), c=colours(value), s=14, lw=0)
        row[2].set(ylim=(0, 100), xlim=(0, 1), yticks=[0, 50, 100], xticks=[0, 0.5, 1], ylabel="lightness")
    axes[1, 2].set_xlabel("value")
    letters(axes, ["rainbow", "in grey", "", "an even map", "in grey", ""])
    return fig


def t00_maps():
    """The colour maps of the suite, and what each of them is for."""
    fig, ax = figure(TEXT, 4.6)
    bare(ax, (0, 12.4), (4.35, -0.15))
    rows = [("strain rate, velocity", cm.batlow, ("little", "much")), ("viscosity", cm.lajolla, ("soft", "stiff")),
            ("temperature", cm.roma_r, ("cold", "hot")), ("temperature anomaly", cm.vik, ("colder", "0", "hotter"))]
    for k, (name, colours, ends) in enumerate(rows):
        top = k * 1.1
        ax.imshow(np.linspace(0, 1, 256)[None], cmap=colours, extent=(4.1, 12.3, top + 0.5, top + 0.05), aspect="auto")
        ax.text(3.8, top + 0.28, name, ha="right", va="center")
        for place, word in zip(np.linspace(4.1, 12.3, len(ends)), ends):
            ax.text(place, top + 0.72, word, ha={4.1: "left", 12.3: "right"}.get(round(place, 1), "center"), va="center", color=GREY, fontsize=8)
    ax.set(xlim=(0, 12.4), ylim=(4.35, -0.15))
    return fig


def t00_logarithm():
    """The same numbers on an ordinary and on a logarithmic axis."""
    fig, (a, b) = figure(TEXT, 2.9, 2, 1)
    numbers = [1e21, 1e22, 1e23, 1e24]
    for ax, scale in ((a, "linear"), (b, "log")):
        ax.set_xscale(scale)
        ax.plot(numbers, [0] * 4, "o", color=BLUE, ms=6.5, clip_on=False, zorder=3)
        ax.set(yticks=[], ylim=(-1, 1), xlim=(0, 1.04e24) if scale == "linear" else (7e20, 1.4e24))
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_position(("data", 0))
        ax.minorticks_off()
    a.set_xticks([0, 2.5e23, 5e23, 7.5e23, 1e24], ["0", r"2.5$\times$10$^{23}$", r"5$\times$10$^{23}$", r"7.5$\times$10$^{23}$", r"10$^{24}$"])
    b.set_xticks(numbers, [r"10$^{21}$", r"10$^{22}$", r"10$^{23}$", r"10$^{24}$"])
    letters([a, b])
    return fig
