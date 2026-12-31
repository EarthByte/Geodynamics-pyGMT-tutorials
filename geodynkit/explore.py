"""
Figures with sliders, for a lecture and for trying things out.

    from geodynkit import explore

    explore.strength()      # how strong a plate is, from the heat at its Moho (T10, T13, T18)
    explore.bending()       # a plate that is bent by a mountain range and pushed (T17)
    explore.wedge()         # how steep a mountain front is, and what that says about its fault (T20)

In a notebook each of these opens a figure under a row of sliders and draws it anew when one of them is let
go. Nothing is stored: the functions that the notebooks use work it out, in a few hundredths of a second.

The figures can be had without sliders as well. ``strength_figure(moho=700)`` returns one, and the numbers
that go with it.
"""

import numpy as np

from . import flexure, lithosphere, sandbox
from .plotting import LINES, letter

TIBET = 7.0             # TN/m: the push between Tibet and the lowlands (Schmalholz et al., 2014)
ACROSS_KM = 400.0       # the width over which a plate is shortened, as in T13 and T18
WEDGES = {"Nankai": (2.5, 1.6), "Hikurangi": (3.0, 2.2)}      # dip and slope, degrees, from T20


def _legend(ax, **how):
    """The legend of a panel, above its right corner, where no slider can push a curve through it."""
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2, ncols=2, fontsize=9, frameon=False, **how)


def _open(draw, tell, **controls):
    """Show the figure ``draw`` makes under ``controls``, and under it what ``tell`` says of its numbers."""
    import matplotlib.pyplot as plt
    from IPython.display import display
    from ipywidgets import HBox, Label, VBox, interactive_output

    def show(**values):
        try:
            fig, numbers = draw(**values)
        except ValueError as why_not:
            print(why_not)
            return
        fig.tight_layout()
        plt.show()
        print(tell(**numbers))

    rows = []
    for control in controls.values():
        # The names stand in a column of their own, so that sliders and buttons line up.
        name = Label(control.description, layout=dict(width="13em", display="flex", justify_content="flex-end"))
        control.description, control.layout.width = "", "26em"
        rows.append(HBox([name, control]))
    display(VBox(rows), interactive_output(show, controls))


# --------------------------------------------------------------------------
# How strong is a plate?
# --------------------------------------------------------------------------
def strength_figure(moho=550, crust=35, way="pushed", faults="sound", speed=0.5):
    """The geotherm and the strength envelope of a plate.

    ``moho`` is the temperature at the Moho (°C), ``crust`` the thickness of the crust (km), ``way`` is
    "pushed" or "pulled" and ``faults`` "sound" or "weak". The walls close at ``speed`` cm/yr, 400 km apart.
    Returns the figure and ``force`` (TN/m), ``plate`` (km), ``heat_flow`` (mW/m2), ``mantle`` (the mantle's
    share of the force) and ``way``.
    """
    import matplotlib.pyplot as plt

    column = lithosphere.scaled_column(crust)
    z = np.linspace(0.0, 120.0, 1201)
    T, plate = lithosphere.plate_geotherm(z, moho + 273.15, column)
    envelope = lithosphere.strength_envelope(
        z, strain_rate=speed * 1e-2 / (365.25 * 86400) / (ACROSS_KM * 1e3), column=column, temperature=T,
        mode={"pushed": "shortening", "pulled": "extension"}[way], plastic_strain={"sound": 0.0, "weak": 2.0}[faults])
    stress, breaks = envelope["strength_MPa"], envelope["brittle_MPa"] <= envelope["ductile_MPa"]
    force = np.trapezoid(stress, z) * 1e-3                        # MPa km is 1e9 N/m
    below = z >= crust

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    a.plot(T - 273.15, z, "k", lw=1.8)
    b.fill_betweenx(z, stress, where=breaks, color=LINES[1], lw=0, label="breaks")
    b.fill_betweenx(z, stress, where=~breaks, color=LINES[0], lw=0, label="flows")
    b.plot(stress, z, "k", lw=1.0)
    for ax in (a, b):
        ax.axhline(crust, color="0.4", lw=0.8, ls="--")
        ax.axhline(crust / 2, color="0.7", lw=0.8)
        ax.grid(alpha=0.3)
    a.set(xlabel="temperature (°C)", ylabel="depth (km)", xlim=(0, 1400), ylim=(100, 0))
    b.set(xlabel=f"strength when {way} (MPa)", xlim=(0, max(1.05 * stress.max(), 100)))
    _legend(b)
    letter([a, b])
    return fig, dict(force=force, plate=plate["lithosphere_km"], heat_flow=1e3 * plate["surface_heat_flow"],
                     mantle=np.trapezoid(stress[below], z[below]) * 1e-3 / force, way=way)


def _tell_strength(force, plate, heat_flow, mantle, way):
    word = "shorten" if way == "pushed" else "stretch"
    return (f"It takes {force:.1f} TN/m to {word} this plate, {100 * mantle:.0f} % of that for its mantle. "
            f"What holds up Tibet is about {TIBET:.0f} TN/m.\n"
            f"The plate is {plate:.0f} km thick and gives off {heat_flow:.0f} mW/m².")


def strength():
    """Sliders for the strength of a plate. The dashed line is the Moho, the grey one the base of the upper crust."""
    from ipywidgets import FloatLogSlider, IntSlider, ToggleButtons

    _open(strength_figure, _tell_strength,
          moho=IntSlider(550, 400, 900, 25, description="Moho (°C)", continuous_update=False),
          crust=IntSlider(35, 25, 60, 5, description="crust (km)", continuous_update=False),
          way=ToggleButtons(options=["pushed", "pulled"], description="the plate is", style=dict(button_width="7em")),
          faults=ToggleButtons(options=["sound", "weak"], description="its faults are", style=dict(button_width="7em")),
          speed=FloatLogSlider(0.5, base=10, min=-1, max=1, step=0.1, description="speed (cm/yr)", continuous_update=False,
                               readout_format=".2g"))


# --------------------------------------------------------------------------
# How does a plate bend?
# --------------------------------------------------------------------------
def bending_figure(elastic=25, width=200, height=3.0, push=0):
    """A mountain range on an elastic plate that floats on the mantle.

    ``elastic`` is the elastic thickness (km). Rock is laid on the plate, ``width`` km wide and ``height`` km
    high in the middle, and the plate is pushed with ``push`` per cent of the force that folds it. Returns the
    figure and these numbers in km: ``middle`` and ``afloat``, the height of the middle of the range and the height
    at which it would float by itself; ``low`` and ``low_at``, ``high`` and ``high_at``, the lowest and the highest
    point of the plain beside it and how far from the middle they are. ``pushed`` and ``folds`` are in TN/m.
    """
    import matplotlib.pyplot as plt

    rock, mantle = 2700.0, 3300.0
    x = np.linspace(-1500.0, 1500.0, 3001)
    laid = np.where(np.abs(x) < width / 2, height * np.cos(np.pi * x / width) ** 2, 0.0)
    D = flexure.rigidity(elastic)
    folds = flexure.critical_push(D, mantle)
    sunk = flexure.deflection(x, rock * flexure.G * laid * 1e3, D, push=0.01 * push * folds, density=mantle)
    surface, afloat = laid - sunk, laid * (1 - rock / mantle)
    plain, away = surface[x >= width / 2], x[x >= width / 2]
    low, high = int(np.argmin(plain)), int(np.argmax(plain))

    fig, (a, b) = plt.subplots(2, 1, figsize=(9.5, 5.4), sharex=True, height_ratios=(1, 1.1))
    a.axhline(0, color="0.6", lw=0.8)
    a.plot(x, surface, "k", lw=1.8, label="the surface")
    a.plot(x, afloat, color=LINES[0], lw=1.4, ls="--", label="the range, afloat by itself")
    a.set(ylabel="height (km)", ylim=(min(1.15 * surface.min(), -0.25), 1.15 * max(surface.max(), afloat.max(), 0.5)))
    b.fill_between(x, -surface, sunk, color=LINES[1], lw=0, label="the rock laid on it")
    b.fill_between(x, sunk, sunk + elastic, color="0.75", lw=0, label="the plate")
    b.set(xlabel="distance (km)", ylabel="depth (km)", xlim=(-600, 600), ylim=(1.15 * (elastic + sunk.max()), -1.3 * height))
    for ax in (a, b):
        ax.grid(alpha=0.3)
        _legend(ax)
    letter([a, b])
    middle = x.size // 2
    return fig, dict(middle=surface[middle], afloat=afloat[middle], low=plain[low], low_at=away[low],
                     high=plain[high], high_at=away[high], pushed=0.01 * push * folds / 1e12, folds=folds / 1e12)


def _tell_bending(middle, afloat, low, low_at, high, high_at, pushed, folds):
    return (f"The middle of the range is at {1e3 * middle:+.0f} m. Afloat by itself it would be at {1e3 * afloat:+.0f} m.\n"
            f"The plain is lowest {low_at:.0f} km from the middle ({1e3 * low:+.0f} m) and highest {high_at:.0f} km from it "
            f"({1e3 * high:+.0f} m).\nThe plate is pushed with {pushed:.0f} TN/m. It would fold by itself under {folds:.0f} TN/m.")


def bending():
    """Sliders for a plate that is bent by a mountain range and pushed."""
    from ipywidgets import FloatSlider, IntSlider

    _open(bending_figure, _tell_bending,
          elastic=IntSlider(25, 5, 100, 5, description="elastic thickness (km)", continuous_update=False),
          width=IntSlider(200, 20, 600, 20, description="width of the range (km)", continuous_update=False),
          height=FloatSlider(value=3.0, min=1, max=8, step=0.5, description="rock laid on (km)", continuous_update=False,
                             readout_format=".1f"),
          push=IntSlider(0, 0, 95, 5, description="push (% of folding)", continuous_update=False))


# --------------------------------------------------------------------------
# How steep is a mountain front?
# --------------------------------------------------------------------------
def wedge_figure(rock=30, fault=20, dip=3):
    """A mountain front that is about to break everywhere (Dahlen, 1984).

    ``rock`` and ``fault`` are friction angles, ``dip`` is that of the fault, all in degrees. Returns the figure
    and ``slope``, the slope of the surface in degrees, with ``dip`` and ``weaker``, the friction of the fault over that of
    the rock.
    """
    import matplotlib.pyplot as plt

    if fault >= rock:
        raise ValueError(f"A fault with a friction angle of {fault}° does not slip under rock of {rock}°: the rock breaks first.")
    slope = sandbox.critical_slope(rock, fault, dip)
    dips = np.linspace(0.0, 10.0, 41)

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.9), width_ratios=(1.5, 1))
    back, down = 10 * np.tan(np.radians(slope)), -10 * np.tan(np.radians(dip))
    a.fill([0, 10, 0], [down, 0, back], color="#ecd19c", ec="k", lw=1.2)
    a.plot([0, 0], [min(down, back) - 0.4, max(down, back) + 0.6], "k", lw=4)
    a.plot([0, 12], [0, 0], color="0.5", lw=0.8, ls=":")
    a.text(12, 0.2, f"surface {slope:.1f}°", ha="right", va="bottom", fontsize=9)
    a.text(12, -0.2, f"fault {dip:g}°", ha="right", va="top", fontsize=9)
    a.set(xlim=(-0.4, 12), ylim=(-2.4, 4.4), aspect="equal")
    a.axis("off")
    b.plot(dips, [sandbox.critical_slope(rock, fault, value) for value in dips], "k", lw=1.6)
    b.plot(dip, slope, "o", color="k", ms=8)
    for (name, (x, y)), side in zip(WEDGES.items(), (-1, 1)):
        b.plot(x, y, "D", color=LINES[3], ms=7)
        b.annotate(name, (x, y), (side * 9, side * 9), textcoords="offset points", fontsize=9, color=LINES[3],
                   ha="right" if side < 0 else "left", va="center",
                   bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
    b.axhline(0, color="0.7", lw=0.8)
    b.set(xlabel="dip of the fault (degrees)", ylabel="slope of the surface (degrees)", xlim=(-0.3, 10), ylim=(-6, 16))
    b.grid(alpha=0.3)
    letter([a, b])
    return fig, dict(slope=slope, dip=dip, weaker=np.tan(np.radians(fault)) / np.tan(np.radians(rock)))


def _tell_wedge(slope, dip, weaker):
    return (f"The surface slopes by {slope:.1f}°, which makes an angle of {slope + dip:.1f}° with the fault.\n"
            f"The fault has {100 * weaker:.0f} % of the friction of the rock.")


def wedge():
    """Sliders for a mountain front. The diamonds are two real ones, off Japan and off New Zealand (T20)."""
    from ipywidgets import FloatSlider, IntSlider

    _open(wedge_figure, _tell_wedge,
          rock=IntSlider(30, 15, 45, 1, description="friction of the rock (°)", continuous_update=False),
          fault=IntSlider(20, 1, 40, 1, description="... and of the fault (°)", continuous_update=False),
          dip=FloatSlider(value=3.0, min=0, max=10, step=0.5, description="dip of the fault (°)", continuous_update=False,
                          readout_format=".1f"))
