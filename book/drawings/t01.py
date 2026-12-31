"""Drawings for T01: heat conduction."""

import json
import re

import numpy as np

from .common import (BLUE, COLD, FULL, GREEN, GREY, HOT, INK, LOWER_CRUST, ORANGE, PALE, PLATE, RED, TEXT, UPPER_CRUST, WARM, WATER,
                     arrow, bare, figure, letters, pathlib)

KAPPA, YEAR = 1e-6, 365.25 * 24 * 3600


def t01_where():
    """Three places where heat moves by conduction: beside a dyke, under the sea and in a continent."""
    from matplotlib.colors import LinearSegmentedColormap

    fig, (a, b, c) = figure(FULL, 5.9, 1, 3, width_ratios=[1, 1.25, 1])
    rock = LinearSegmentedColormap.from_list("rock", ["#cbb79b", "#d99a5b", "#c8452f", "#8f1212"])

    # (a) a dyke some weeks old
    x, z = np.meshgrid(np.linspace(-20, 20, 300), np.linspace(0, 26, 120))
    bare(a, (-20, 20), (26, 0))
    a.imshow(np.exp(-(np.abs(x).clip(3.4) - 3.4) ** 2 / 22), cmap=rock, extent=(-20, 20, 26, 0), aspect="auto", vmin=0, vmax=1, interpolation="bilinear")
    for depth in (5, 10.5, 15, 21.5):
        for side in (-1, 1):
            a.plot([side * 5.2, side * 20], [depth, depth - side * 1.1], color="#8a745a", lw=0.5, alpha=0.7)
    a.text(0, 13, "dyke", rotation=90, ha="center", va="center", color="white", fontsize=9)
    a.text(-13.8, 25.2, "cold rock", ha="center", color=INK)
    for side in (-1, 1):
        arrow(a, (side * 4.2, 8), (side * 12.5, 8), colour="white", width=1.4)

    # (b) an ocean floor that cools with age, as the square root of time has it
    age = np.linspace(0, 100, 200)
    floor, base = 2.6 + 0.35 * np.sqrt(age), 2.6 + 0.35 * np.sqrt(age) + 1.35 * np.sqrt(age)
    bare(b, (0, 100), (24, -1.5))
    b.fill_between(age, 24, base, color="#e08a5e", lw=0)
    b.fill_between(age, base, floor, color=PLATE, lw=0)
    b.fill_between(age, floor, 0, color=WATER, lw=0)
    for part in (0.33, 0.66):
        b.plot(age, floor + part * (base - floor), color="white", lw=0.8, ls=(0, (4, 2)))
    b.plot(age, floor, color=INK, lw=0.9)
    b.text(78, 2.9, "sea", ha="center", va="center", color="#1c5876")
    b.text(62, 14.1, "plate", ha="center", va="center")
    b.text(38, 20.8, "hot mantle", ha="center", va="center", color="#6d2410")
    arrow(b, (12, -0.8), (36, -0.8), width=1.2)
    b.text(39, -0.75, "away from the ridge", va="center")

    # (c) temperature with depth in a continent
    depth = np.linspace(0, 120, 200)
    temperature = 1330 * (1 - np.exp(-depth / 47)) / (1 - np.exp(-120 / 47))
    for top, bottom, colour, name in ((0, 18, UPPER_CRUST, "upper crust"), (18, 36, LOWER_CRUST, "lower crust"), (36, 120, PLATE, "mantle")):
        c.axhspan(top, bottom, color=colour, alpha=0.75, lw=0)
        c.text(1370, 0.5 * (top + bottom) if top < 36 else 47, name, ha="right", va="center")
    c.plot(temperature, depth, color=HOT, lw=2)
    c.set(xlim=(0, 1400), ylim=(120, 0), xlabel="temperature (°C)", ylabel="depth (km)", xticks=[0, 500, 1000], yticks=[0, 40, 80, 120])
    letters([a, b, c])
    return fig


def bump(x):
    return np.exp(-(x**2))


def t01_flux():
    """Heat flows down the slope of the temperature, and a place cools where more leaves than arrives."""
    fig, (a, b) = figure(TEXT, 8.6, 2, 1, sharex=True, height_ratios=[1.35, 1])
    x = np.linspace(-3, 3, 400)
    a.fill_between(x, bump(x), color=WARM, alpha=0.25, lw=0)
    a.plot(x, bump(x), color=HOT, lw=2)
    for where in (-1.75, -1.2, -0.7, -0.3, 0.3, 0.7, 1.2, 1.75):
        slope = -2 * where * bump(where)
        arrow(a, (where, bump(where) + 0.09), (where - 0.85 * slope, bump(where) + 0.09), width=1.6)
    a.set(ylabel="temperature", ylim=(0, 1.28), yticks=[], xticks=[])

    gain = (4 * x**2 - 2) * bump(x) / 2
    b.fill_between(x, gain, 0, where=gain > 0, color="#e9a58c", lw=0)
    b.fill_between(x, gain, 0, where=gain < 0, color="#a9c6e0", lw=0)
    b.plot(x, gain, color=INK, lw=1.2)
    b.axhline(0, color=GREY, lw=0.7)
    b.text(0, -0.45, "cools", ha="center", va="center")
    for side in (-1, 1):
        b.text(side * 1.95, 0.55, "warms", ha="center", va="center")
        for ax in (a, b):
            ax.axvline(side / np.sqrt(2), color=GREY, lw=0.7, ls=(0, (4, 3)))
    b.set(ylabel="rate of change", xlabel="position in the rock", yticks=[], ylim=(-1.12, 0.78), xlim=(-3, 3))
    letters([a, b])
    return fig


def t01_times():
    """How long heat takes to cross a distance, from a pebble to the mantle."""
    fig, ax = figure(FULL, 8.0)
    size = np.logspace(-2.4, 7, 50)
    ax.loglog(size, size**2 / KAPPA / YEAR, color=INK, lw=1.4)
    things = [(0.01, "a pebble of 1 cm: two minutes"), (1, "a boulder of 1 m: twelve days"), (30, "a dyke of 30 m: thirty years"),
              (1e3, "an intrusion of 1 km: thirty thousand years"), (2e4, "a batholith of 20 km: thirteen million years"),
              (1e5, "a plate of 100 km: three hundred million years"), (2.89e6, "the mantle, 2900 km: 260 billion years")]
    for (where, words), colour in zip(things, (COLD, COLD, BLUE, BLUE, ORANGE, RED, HOT)):
        time, right = where**2 / KAPPA / YEAR, where < 1e4
        ax.plot(where, time, "o", ms=6.5, color=colour, zorder=3)
        ax.annotate(words, (where, time), xytext=(9, -4) if right else (-9, 4), textcoords="offset points", ha="left" if right else "right", va="center")
    for time, words in ((1, "a year"), (1e3, "a thousand years"), (1e6, "a million years"), (4.5e9, "the age of the Earth")):
        ax.axhline(time, color=PALE, lw=0.9, zorder=0)
        ax.text(5e-3, time * 1.5, words, color=GREY, fontsize=8.2)
    ax.set(xlabel="distance", ylabel="time for heat to cross it", xlim=(4e-3, 1.3e7), ylim=(3e-7, 4e12), xticks=[1e-2, 1, 1e2, 1e4, 1e6], yticks=[])
    ax.set_xticklabels(["1 cm", "1 m", "100 m", "10 km", "1000 km"])
    ax.minorticks_off()
    return fig


def t01_points():
    """A curve as a computer has it, and what decides whether a point warms or cools."""
    fig, (a, b) = figure(TEXT, 4.8, 1, 2, width_ratios=[1.25, 1])
    x, k = np.linspace(-2.4, 2.4, 300), np.linspace(-2.4, 2.4, 13)
    a.plot(x, bump(x), color=PALE, lw=5, solid_capstyle="round", zorder=0)
    a.plot(k, bump(k), "o", color=BLUE, ms=5.5)
    a.set(xticks=[], yticks=[], xlabel="position", ylabel="temperature", ylim=(-0.08, 1.12))
    a.annotate("", (k[9], 0.16), (k[8], 0.16), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    a.text(0.5 * (k[8] + k[9]), 0.05, r"$\Delta x$", ha="center", va="center")

    bare(b, (-1.75, 1.85), (-0.35, 1.72))
    height = [1.35, 0.35, 0.65]
    b.plot([-1, 1], [height[0], height[2]], color=GREY, lw=1, ls=(0, (4, 3)))
    b.plot([-1, 0, 1], height, color=PALE, lw=2.5, zorder=0)
    b.plot([-1, 0, 1], height, "o", color=BLUE, ms=8, zorder=3)
    b.plot(0, 1.0, "o", ms=7, mfc="white", mec=ORANGE, mew=1.6, zorder=3)
    arrow(b, (0, 0.47), (0, 0.88), colour=ORANGE, width=1.8, head=9)
    b.text(0.12, 1.12, "the average of\nits neighbours", va="bottom")
    for where, name in zip((-1, 0, 1), ("$T_{i-1}$", "$T_i$", "$T_{i+1}$")):
        b.text(where, height[where + 1] - 0.17, name, ha="center", va="top")
    letters([a, b])
    return fig


def t01_stencil():
    """Which values an explicit and an implicit step join."""
    fig, axes = figure(TEXT, 4.6, 1, 2)
    for ax, implicit in zip(axes, (False, True)):
        bare(ax, (-2.9, 2.9), (-0.55, 1.5))
        for row, words in ((0, "now"), (1, "next")):
            ax.plot([-2.6, 2.6], [row, row], color=PALE, lw=1, zorder=0)
            ax.text(-2.85, row + 0.17, words, color=GREY)
        links = [((0, 0), (0, 1))] + ([((-1, 1), (0, 1)), ((1, 1), (0, 1))] if implicit else [((-1, 0), (0, 1)), ((1, 0), (0, 1))])
        for start, end in links:
            ax.plot(*zip(start, end), color=ORANGE, lw=2.4, zorder=1)
        for k in range(-2, 3):
            ax.plot(k, 0, "o", ms=9, color=BLUE, zorder=2)
            ax.plot(k, 1, "o", ms=9, mfc="white", mec=BLUE, mew=1.5, zorder=2)
        ax.text(0, -0.28, "$i$", ha="center", va="top")
        ax.text(-1, -0.28, "$i-1$", ha="center", va="top")
        ax.text(1, -0.28, "$i+1$", ha="center", va="top")
    letters(axes, ["explicit", "implicit"])
    return fig


def march(share, steps):
    """A single warm point in a row of cold ones, after every step."""
    rows = [np.where(np.arange(-4, 5) == 0, 1.0, 0.0)]
    for _ in range(steps):
        old = np.pad(rows[-1], 1)
        rows.append(old[1:-1] + share * (old[2:] - 2 * old[1:-1] + old[:-2]))
    return rows


def t01_spike():
    """One warm point after one, two and three steps, for three sizes of the step."""
    fig, axes = figure(FULL, 5.6, 1, 3, sharey=True)
    for ax, share in zip(axes, (0.25, 0.5, 0.75)):
        ax.axhline(0, color=GREY, lw=0.7)
        for step, (row, colour) in enumerate(zip(march(share, 3), (PALE, BLUE, ORANGE, RED))):
            ax.plot(range(-4, 5), row, "o-", color=colour, ms=4.5, lw=1.5, label="start" if step == 0 else f"step {step}", zorder=step)
        ax.set(xlabel="point", xticks=range(-4, 5, 2), ylim=(-2.1, 2.1), yticks=[-2, -1, 0, 1, 2])
    axes[0].set_ylabel("temperature")
    axes[0].legend(frameon=False, loc="lower center", ncols=2, columnspacing=1.2, handlelength=1.6)
    letters(axes, ["$r$ = 0.25", "$r$ = 0.5", "$r$ = 0.75"])
    return fig


def t01_slices():
    """Three views of one array, each shifted by one place."""
    fig, ax = figure(TEXT, 3.5)
    bare(ax, (-3.1, 9.2), (-0.35, 3.05))
    for row, (name, first, colour) in enumerate((("T[2:]", 2, ORANGE), ("T[1:-1]", 1, BLUE), ("T[:-2]", 0, GREEN))):
        ax.text(-0.35, row + 0.4, name, ha="right", va="center", family="Source Code Pro", fontsize=8.6)
        for k in range(8):
            inside = first <= k < first + 6
            ax.add_patch(matplotlib_box((k, row), colour if inside else "white", inside))
            ax.text(k + 0.42, row + 0.4, str(k), ha="center", va="center", color="white" if inside else GREY)
    return fig


def matplotlib_box(corner, colour, inside):
    from matplotlib.patches import Rectangle

    return Rectangle(corner, 0.84, 0.8, facecolor=colour, edgecolor=colour if inside else PALE, lw=1)


def printed(tag):
    """What the executed notebook printed."""
    notebook = json.loads(next((pathlib.Path(__file__).resolve().parents[2] / "Notebooks").glob(f"{tag}_*.ipynb")).read_text(encoding="utf-8"))
    return "\n".join("".join(o.get("text", "")) for c in notebook["cells"] for o in c.get("outputs", []))


def t01_orders():
    """The two tables of errors that T01 prints, as pictures."""
    text = printed("T01")
    space = [(float(m[1]), float(m[2])) for m in re.finditer(r"^ +\d+ +([\d.]+) +\d+ +([\d.]+) +(?:nan|[\d.]+)$", text, re.M)]
    time = [(float(m[1]), float(m[2])) for m in re.finditer(r"^ +([\d.]+) +\d+ +([\d.]+) +[\d.]+ +(?:nan|[\d.]+)$", text, re.M)]
    time = [row for row in time if row not in space]
    fig, (a, b) = figure(TEXT, 5.8, 1, 2)
    for ax, rows, order, colour, label in ((a, space, 2, BLUE, "grid spacing (km)"), (b, time, 1, RED, "timestep (parts of the limit)")):
        size, error = np.array(sorted(rows)).T
        guide = error[-1] * (size / size[-1]) ** order
        ax.loglog(size, guide, color=PALE, lw=5, solid_capstyle="round", zorder=0)
        ax.loglog(size, error, "o-", color=colour, ms=5)
        ax.set(xlabel=label, ylabel="largest error (K)")
        ax.minorticks_off()
    a.set(xticks=[0.25, 0.5, 1, 2], xticklabels=["0.25", "0.5", "1", "2"], yticks=[0.01, 0.1], yticklabels=["0.01", "0.1"], ylim=(0.004, 0.7))
    b.set(xticks=[0.4, 2, 10, 50], xticklabels=["0.4", "2", "10", "50"], yticks=[0.1, 1, 10], yticklabels=["0.1", "1", "10"], ylim=(0.08, 40))
    a.text(0.33, 0.26, "half the spacing,\na quarter of the error")
    b.text(0.42, 9.5, "half the step,\nhalf the error")
    letters([a, b], ["explicit", "implicit"])
    return fig
