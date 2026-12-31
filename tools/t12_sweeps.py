#!/usr/bin/env python3
"""
The map behind T12: the width of a rift against crustal thickness and heat.

T12 runs four models, thin and thick crust, each cold and hot. This script
fills in the map between them, twenty columns in all, and does it twice, with
two different fields of random weakness, because a map drawn from one field
could not say which of its details mean anything. It also repeats the four
corners on a finer mesh. What it measures goes to `tools/t12_sweeps.json`,
which the notebook reads for its map.

    python3 tools/t12_sweeps.py                 # all of it, two models at a time
    python3 tools/t12_sweeps.py --jobs 8        # on a machine with more cores
    python3 tools/t12_sweeps.py --report        # the tables from the saved numbers

It takes about an hour and a half on two cores. An interrupted sweep carries on
where it stopped if it is started again with the same --workdir. Run it in the
container.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from geodynkit import launch  # noqa: E402

DRIVER = os.path.join(HERE, "gadopt_orogen_case.py")
RECORD = os.path.join(HERE, "t12_sweeps.json")

CRUST_KM = (30, 35, 40, 45)
MOHO_C = (500, 550, 600, 650, 700)
NOISE = (1, 2)                                     # seeds of the random fields
CORNERS = [(c, t) for c in (30, 45) for t in (500, 700)]
MODEL = dict(mode="extension", base="open", width_km=400, seed_mode="random",
             dt_max=5e-3, steps=60)


def models():
    """Every model of the sweep: its name, and what sets it apart."""
    # Cold columns take longest; start with them.
    cases = {f"crust{c}_moho{t}_noise{rng}":
             dict(crust_km=c, moho_c=t, rng=rng, nx=128, ny=32)
             for rng in NOISE for t in MOHO_C for c in reversed(CRUST_KM)}
    cases.update({f"crust{c}_moho{t}_fine":
                  dict(crust_km=c, moho_c=t, rng=NOISE[0], nx=192, ny=48)
                  for c, t in CORNERS})
    return cases


def measure(run, case):
    """What the map needs to know about one model."""
    f, r = run.fields, run.result
    crust = f["moho_km"] + f["topography_km"]
    return dict(
        crust_km=case["crust_km"], moho_c=case["moho_c"], rng=case["rng"], nx=case["nx"],
        time_myr=r["time_myr"], failure=r["failure"],
        width_first_km=run.steps[0]["half_width_km"],
        width_km=r["half_width_km"],
        # where the two sides part: the surface there stays put
        centre_km=round(float(np.interp(0.0, f["vx"][0], f["x_km"])), 1),
        crust_min_km=round(float(crust.min()), 2),
        crust_max_km=round(float(crust.max()), 2),
        moho_min_km=round(float(f["moho_km"].min()), 2),
        moho_max_km=round(float(f["moho_km"].max()), 2),
        topography_km=r["topography_km"],
        largest_residual=max(s["residuals"][-1] for s in run.steps),
        seconds=r["seconds"])


def report(rows):
    width = {(r["crust_km"], r["moho_c"], r["rng"], r["nx"]): r["width_km"] for r in rows}
    print(f"width (km) that takes up half of the stretching after {rows[0]['time_myr']:.0f} Myr, "
          "for two random fields\n")
    print("crust \\ Moho " + "".join(f"{t:>10} °C" for t in MOHO_C))
    for c in CRUST_KM:
        print(f"{c:>9} km  " + "".join(
            f"{width[c, t, NOISE[0], 128]:>8.0f} {width[c, t, NOISE[1], 128]:4.0f}" for t in MOHO_C))
    print(f"\n{'':>22} 128 cells  192 cells")
    for c, t in CORNERS:
        print(f"{c:>9} km, {t} °C {width[c, t, NOISE[0], 128]:12.0f} {width[c, t, NOISE[0], 192]:10.0f}")
    print(f"\n{len(rows)} models, {sum(r['seconds'] for r in rows) / 3600:.1f} hours of computing; "
          f"largest residual of any step {max(r['largest_residual'] for r in rows):.0e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=2, help="models at a time")
    ap.add_argument("--workdir", default="t12-sweeps",
                    help="where the models' output goes; what is there already "
                         "and still valid is not computed again")
    ap.add_argument("--report", action="store_true",
                    help="print the tables from the saved numbers and stop")
    args = ap.parse_args()
    if args.report:
        with open(RECORD, encoding="utf-8") as fh:
            report(json.load(fh))
        return

    cases = models()
    runs = launch.launch_all(DRIVER, cases, jobs=args.jobs, reuse=True,
                             folder=args.workdir, **MODEL)
    rows = [measure(run, cases[name]) for name, run in runs.items()]
    rows.sort(key=lambda r: (r["nx"], r["rng"], r["crust_km"], r["moho_c"]))
    with open(RECORD, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    report(rows)


if __name__ == "__main__":
    main()
