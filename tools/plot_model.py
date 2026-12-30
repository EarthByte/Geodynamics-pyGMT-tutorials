#!/usr/bin/env python3
"""
Pictures of models that were run from the command line.

Reads the fields that `gadopt_rift_case.py`, `gadopt_orogen_case.py` and
`gadopt_annulus_case.py` write and draws them with the panels of
`geodynkit.plotting`. Several files make one picture, one panel each, on one
colour scale. For the lithosphere the base of the upper crust and the Moho are
drawn as white lines and the surface where it has gone to.

    python3 tools/plot_model.py rift.npz
    python3 tools/plot_model.py coarse.npz fine.npz --show viscosity --out compared.png
    python3 tools/plot_model.py orogen.npz --step 20 --show temperature

``--step`` draws a state that the run was told to ``--keep``. Run this in the
container, or wherever pyGMT is installed.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from geodynkit import plotting  # noqa: E402

#: name: (what to draw from the fields, colour map, label, unit)
SHOW = {
    "strain_rate": (lambda f: np.log10(f["strain_rate"]), "strain_rate", "log@-10@- strain rate", "1/s"),
    "viscosity": (lambda f: np.log10(f["viscosity"]), "viscosity", "log@-10@- viscosity", "Pa s"),
    "strain": (lambda f: f["strain"], "strain_rate", "plastic strain", ""),
    "temperature": (lambda f: f["temperature"] - 273.15, "temperature", "temperature", "@.C"),
    "density": (lambda f: f["density"], "density", "density", "kg/m@+3@+"),
    "melt": (lambda f: f["melt"], "temperature", "melt fraction", ""),
}


def read(path, step=None):
    """The fields of one file: the last state, or the one kept after ``step``."""
    with np.load(path) as saved:
        fields = {k: saved[k] for k in saved.files}
    if step is None:
        return fields
    prefix = f"step{step}_"
    kept = {k[len(prefix):]: v for k, v in fields.items() if k.startswith(prefix)}
    if not kept:
        there = sorted({int(k[4:k.index("_")]) for k in fields if k.startswith("step")})
        raise SystemExit(f"{path} has no state after step {step}; it has {there or 'only the last one'}")
    return {**{k: fields[k] for k in ("theta_deg", "radius") if k in fields}, **kept}


def lithosphere(models, names, show):
    """Panels one above the other, with the interfaces and the surface."""
    draw, kind, label, unit = SHOW[show]
    x, depth = models[0]["x_km"], models[0]["depth_km"]

    def lines(fig, i):
        f = models[i]
        for key in ("upper_km", "moho_km"):
            fig.plot(x=f["x_km"], y=f[key], pen="0.8p,white")
        if "topography_km" in f:
            fig.plot(x=f["x_km"], y=-f["topography_km"], pen="1p,black", no_clip=True)

    def on(f):
        """The field on the grid of the first file, so that meshes can differ."""
        from scipy.interpolate import RegularGridInterpolator
        field = draw(f)
        if field.shape == (depth.size, x.size):
            return field
        points = np.stack(np.meshgrid(depth, x, indexing="ij"), axis=-1)
        return RegularGridInterpolator((f["depth_km"], f["x_km"]), field, bounds_error=False,
                                       fill_value=None)(points)

    return plotting.field_stack([on(f) for f in models], x, depth, stamps=names, kind=kind, label=label,
                                unit=unit, each=lines, width_cm=16.0, gap_cm=0.8,
                                stamp_colour="black" if show in ("density", "temperature") else "white")


def annuli(models, names):
    """Annuli side by side, with the flow."""
    return plotting.annulus_panels([f["temperature"] for f in models], models[0]["theta_deg"], models[0]["radius"],
                                   stamps=names, series=[0, 1, 0.02], label="temperature",
                                   u_r=[f["u_r"] for f in models], u_theta=[f["u_theta"] for f in models],
                                   columns=min(3, len(models)), angles=None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="npz files, all from the same kind of model")
    p.add_argument("--show", choices=SHOW, default="strain_rate", help="what to draw of a lithosphere")
    p.add_argument("--step", type=int, help="the state kept after this step, instead of the last one")
    p.add_argument("--out", help="name of the picture; by default that of the first file and what it shows")
    p.add_argument("--dpi", type=int, default=200)
    a = p.parse_args()

    plotting.set_headless()
    models = [read(f, a.step) for f in a.files]
    names = [os.path.splitext(os.path.basename(f))[0] for f in a.files]
    if "radius" in models[0]:
        fig, shown = annuli(models, names), "temperature"
    else:
        fig, shown = lithosphere(models, names, a.show), a.show
    out = a.out or f"{os.path.splitext(a.files[0])[0]}_{shown}.png"
    fig.savefig(out, dpi=a.dpi)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
