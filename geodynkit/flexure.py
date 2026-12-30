"""
A plate on a fluid, bent by what it carries and by what pushes it.

The lithosphere has strength, so a mountain does not stand on its own column of
crust alone: the plate around it bends and helps to carry it. The simplest plate
that does so is a thin elastic one,

    D w'''' + N w'' + rho_m g w = q ,

with w the deflection, positive downwards, D the rigidity of the plate, q the load
and rho_m g w the upward push of the mantle it displaces. N is a horizontal force
per metre along strike, positive when the plate is being squeezed. On a plate that
is already bent it does work of its own: it makes every bend a little deeper, and
beyond ``critical_push`` it folds the plate without any load at all.

A cosine load of wavenumber k is answered by a cosine deflection,

    w = q / (rho_m g + D k^4 - N k^2) ,

so an arbitrary load is taken apart into cosines and put together again. The ends
of the profile are mirrors, as the walls of the models are.
"""

from types import SimpleNamespace

import numpy as np

__all__ = ["rigidity", "elastic_thickness", "stack", "critical_push", "deflection",
           "thickening", "surface_of", "fit_plate"]

G = 9.81
YOUNG, POISSON = 70e9, 0.25          # Pa; the usual values for the lithosphere


def rigidity(thickness_km):
    """Flexural rigidity (N m) of an elastic plate of this thickness (km)."""
    return YOUNG * (np.asarray(thickness_km) * 1e3) ** 3 / (12.0 * (1.0 - POISSON**2))


def elastic_thickness(D):
    """Thickness (km) of the elastic plate with rigidity ``D``: its "effective
    elastic thickness", whatever the plate is really made of."""
    return (12.0 * (1.0 - POISSON**2) * np.asarray(D) / YOUNG) ** (1.0 / 3.0) / 1e3


def stack(sheets_km):
    """Elastic thickness (km) of a stack of sheets that slide on each other.

    Each sheet bends by itself, so the rigidities add up, and rigidity goes with
    the cube of the thickness: (h1^3 + h2^3 + ...)^(1/3), after Burov & Diament
    (1995), https://doi.org/10.1029/94JB02770.
    """
    return float(np.sum(np.asarray(sheets_km, float) ** 3) ** (1.0 / 3.0))


def critical_push(D, density=3300.0):
    """The horizontal force (N/m) at which a plate folds of its own accord."""
    return 2.0 * np.sqrt(np.asarray(D) * density * G)


def deflection(x_km, load, D, push=0.0, density=3300.0):
    """How far (km, positive downwards) a load (Pa) bends a plate of rigidity D.

    ``x_km`` is evenly spaced, and both ends are mirrors. ``push`` is N, in N/m;
    a pull is negative. ``density`` is that of the fluid, the mantle.
    """
    if push >= critical_push(D, density):
        raise ValueError(f"a push of {push / 1e12:.0f} TN/m folds this plate: it can take "
                         f"{critical_push(D, density) / 1e12:.0f}")
    x_km, load = np.asarray(x_km, float), np.asarray(load, float)
    n = x_km.size
    k = np.pi * np.arange(n) / ((x_km[-1] - x_km[0]) * 1e3)
    mirrored = np.concatenate([load, load[-2:0:-1]])
    w = np.fft.rfft(mirrored) / (density * G + D * k**4 - push * k**2)
    return np.fft.irfft(w, mirrored.size)[:n] / 1e3


def thickening(fields, column):
    """What a model has added to each layer of its crust: (km along x, density) pairs.

    ``fields`` are the final fields of a run of `gadopt_orogen_case.py`, and
    ``column`` its two crustal layers and the mantle, before it started.
    """
    upper = fields["upper_km"] + fields["topography_km"]
    lower = fields["moho_km"] - fields["upper_km"]
    return [(now - layer.thickness_km, layer.density)
            for now, layer in zip((upper, lower), column)]


def surface_of(x_km, layers, D, share, push=0.0, density=3300.0):
    """Height (km) of the surface of a plate whose layers have been thickened.

    ``layers`` is a list of (added thickness in km, density) for each layer of the
    crust. If nothing could sink, the part ``share`` of the thickening would stand
    on top of the plate and the rest hang below it. That is a load, downwards
    where rock was added on top and upwards where crust has taken the place of
    mantle, and the plate gives way to it.

    A plate without rigidity gives the height at which every column floats, and an
    infinitely rigid one ``share`` times the added thickness.
    """
    added = sum(np.asarray(h, float) for h, _ in layers)
    weight = sum(np.asarray(h, float) * rho for h, rho in layers)
    load = G * 1e3 * (weight - (1.0 - share) * added * density)
    return share * added - deflection(x_km, load, D, push, density)


def fit_plate(x_km, surface_km, layers, push=0.0, density=3300.0):
    """The plate whose surface comes closest to ``surface_km``.

    Two numbers are looked for, the rigidity and the share of `surface_of`; the
    push is given. Returns them with the surface they predict, the root mean square
    misfit (km) and the part of the surface's variance that is explained.
    """
    from scipy.optimize import minimize

    surface_km = np.asarray(surface_km, float)
    softest = max(push, 0.0) ** 2 / (4.0 * density * G)      # would fold under this push

    def plate(p):
        return softest * (1.0 + 1e-9) + np.exp(p[0]), p[1]

    def misfit(p):
        D, share = plate(p)
        return np.mean((surface_of(x_km, layers, D, share, push, density) - surface_km) ** 2)

    starts = [(np.log(rigidity(t)), s) for t in (5.0, 15.0, 40.0) for s in (0.3, 0.7)]
    best = min((minimize(misfit, p, method="Nelder-Mead",
                         options=dict(xatol=1e-5, fatol=1e-12, maxiter=2000)) for p in starts),
               key=lambda r: r.fun)
    D, share = plate(best.x)
    return SimpleNamespace(
        D=float(D), elastic_km=float(elastic_thickness(D)), share=float(share), push=push,
        surface_km=surface_of(x_km, layers, D, share, push, density),
        misfit_km=float(np.sqrt(best.fun)),
        explained=float(1.0 - best.fun / np.var(surface_km)))
