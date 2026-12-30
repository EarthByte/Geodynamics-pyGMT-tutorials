#!/usr/bin/env python3
"""
Lithospheric shortening and extension, after Spiegelman, May & Wilson (2016).

This is G-ADOPT's `Drucker_Prager` demo with one thing changed: the sign of the
horizontal boundary velocity. That single flip turns the canonical shear-band
*shortening* benchmark into a *rifting* model, which is what notebook T09 is
built on.

    left  ux = +1, right ux = -1   ->  material driven inward   ->  SHORTENING
    left  ux = -1, right ux = +1   ->  material driven outward  ->  EXTENSION

Physics, unchanged from the benchmark:
  * 120 x 30 km box (4 x 1 non-dimensional), driven at 5 mm/yr
  * strong upper layer (1e23 Pa s) over a weak substrate (1e21 Pa s)
  * pressure-dependent Drucker-Prager yielding, friction angle 30 deg,
    cohesion 100 MPa, harmonically combined with the ductile viscosity
  * a small notch in the layer interface to seed localisation
  * free upper surface, free-slip base

The problem is *instantaneous*: one nonlinear Stokes solve, no timestepping.
That is what makes it cheap enough to teach with.

The solve is the benchmark's three-stage one: an isoviscous solve, because at
u = 0 the strain-rate invariant is zero and the plastic viscosity divides by it;
then Picard iterations, which converge slowly from anywhere; then Newton, which
converges fast from nearby.

    python3 tools/gadopt_lithosphere_case.py --mode extension --nx 128
"""

import argparse
import json
import os
import sys
import time

import numpy as np

# PETSc reads `sys.argv` when it is imported and complains about flags it does
# not know, so ours are hidden from it meanwhile. G-ADOPT announces every solve
# at its default log level.
_ARGV = sys.argv[:]
sys.argv = sys.argv[:1]
os.environ.setdefault("GADOPT_LOGLEVEL", "WARNING")
from gadopt import *  # noqa: E402,F403
from pyop2 import op2  # noqa: E402
sys.argv = _ARGV


def build(mode, nx, ny, visc_floor=1e21, notch_km=5.0, dynamic_pressure=1.0,
          strong_viscosity=1e23):
    H = 30e3
    year = 86400 * 365
    U0 = Constant(5e-3 / year)
    mu0 = 1e22
    mu1 = Constant(strong_viscosity / mu0)    # strong upper layer
    mu2 = Constant(1e21 / mu0)          # weak substrate
    # Floor on the yielded viscosity inside the strong layer. The benchmark
    # sets this equal to the substrate viscosity. It is exposed so that T09 can
    # lower it and show that it never binds.
    mu_floor = Constant(visc_floor / mu0)

    g = Constant(9.81)
    rho0 = Constant(2700)
    phi = Constant(30 / 180 * pi)       # friction angle
    C = Constant(1e8 / (mu0 * U0 / H))  # cohesion
    # alpha weights the dynamic pressure in the yield stress: 1 is
    # Drucker-Prager, 0 leaves a yield stress that depends on depth alone.
    A, B, alpha = Constant(C * cos(phi)), Constant(sin(phi)), Constant(dynamic_pressure)

    mesh = RectangleMesh(nx, ny, 4, 1, quadrilateral=True)
    mesh.cartesian = True
    boundary = get_boundary_ids(mesh)

    V = VectorFunctionSpace(mesh, "CG", 2)
    W = FunctionSpace(mesh, "CG", 1)
    Z = MixedFunctionSpace([V, W])
    z = Function(Z)
    u, p = split(z)
    z.subfunctions[0].rename("Velocity")
    z.subfunctions[1].rename("Pressure")

    # Layer interface, with a notch at the centre to seed localisation. Without
    # the seed the solution is translation-invariant and bands appear only from
    # discretisation noise — which is a bad lesson to teach.
    H1 = 0.75
    r, h = 0.02, 1 / 12
    ww = notch_km * 1e3 / H            # notch width, non-dimensionalised by H
    X = SpatialCoordinate(mesh)
    x = X[0]
    d = 1 - X[1]                        # depth, 0 at top

    dx0 = abs(x - 2)
    interface_depth = H1 - conditional(dx0 < ww / 2, h, 0)
    dx1 = ww / 2 + r - dx0
    interface_depth += conditional(And(dx1 > 0, dx1 < r), sqrt(r**2 - dx1**2) - r, 0)
    dx2 = dx0 - (ww / 2 - r)
    interface_depth -= conditional(And(dx2 > 0, dx2 < r), sqrt(r**2 - dx2**2) - r, 0)

    plith = g * rho0 * d * H / (U0 * mu0 / H)

    switch = Constant(1.0)

    def eta(epsii, p_):
        mu_plast = (A + B * (plith + alpha * p_)) / (2 * epsii)
        mu1_eff = conditional(switch > 0.5, mu1 * mu_plast / (mu1 + mu_plast), mu1)
        mu1_eff = max_value(mu1_eff, mu_floor)
        return conditional(d < interface_depth, mu1_eff, mu2)

    # ---- the one line that distinguishes the two experiments ----
    sgn = 1.0 if mode == "shortening" else -1.0
    bcs = {
        boundary.left: {"ux": sgn * 1},
        boundary.right: {"ux": -sgn * 1},
        boundary.bottom: {"uy": 0},
    }

    eps = sym(grad(u))
    epsii = sqrt(0.5 * inner(eps, eps))

    z_picard = Function(Z)
    u_pic, p_pic = split(z_picard)
    eps_pic = sym(grad(u_pic))
    epsii_pic = sqrt(0.5 * inner(eps_pic, eps_pic))

    newton = StokesSolver(z, BoussinesqApproximation(0, mu=eta(epsii, p)), bcs=bcs)
    picard = StokesSolver(
        z, BoussinesqApproximation(0, mu=eta(epsii_pic, p_pic)), bcs=bcs
    )
    return dict(mesh=mesh, Z=Z, z=z, z_picard=z_picard, switch=switch,
                newton=newton, picard=picard, u=u, p=p, nx=nx, ny=ny,
                epsii=epsii, eta=eta, V=V, W=W, mu0=mu0, U0=U0, H=H)


def solve(m, picard_iters=50, tol=1e-5):
    """Isoviscous solve, up to ``picard_iters`` Picard steps, then Newton.

    The Picard loop stops early once the velocity changes by less than ``tol``
    in the L2 norm. T09 measures how many of its steps are worth taking. Returns
    a summary, and the change of the velocity in each Picard step.
    """
    z, zp, switch = m["z"], m["z_picard"], m["switch"]
    u = m["u"]

    t0 = time.perf_counter()
    switch.assign(0.0)          # isoviscous warm-up: epsii = 0 at u = 0
    m["picard"].solve()

    switch.assign(1.0)
    hist = []
    for i in range(picard_iters):
        zp.assign(z)
        m["picard"].solve()
        du = norm(u - split(zp)[0])
        hist.append(du)
        if du < tol:
            break
    picard_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    converged = True
    try:
        m["newton"].solve()
    except ConvergenceError:
        converged = False
    newton_time = time.perf_counter() - t1

    return dict(picard_iterations=len(hist), picard_seconds=round(picard_time, 2),
                newton_converged=converged, newton_seconds=round(newton_time, 2),
                newton_iterations=int(m["newton"].solver.snes.getIterationNumber()),
                ), [dict(step=i, change=float(du)) for i, du in enumerate(hist)]


def sample(m, n=None):
    """Sample onto a regular grid for pyGMT. Returns non-dimensional fields.

    **The sampling grid follows the mesh**, two points to an element along each
    axis. A shear band narrows as the mesh is refined, and a grid that did not
    refine with it would step over the band's crest.

    **Export through CG1, not CG2.** The strain-rate invariant and the effective
    viscosity both have ridges a couple of elements wide, and a quadratic
    interpolant through a ridge overshoots on one side and undershoots on the
    other: it can return a negative strain-rate invariant, which is a square
    root, and a viscosity below its own floor. A linear interpolant cannot
    leave the range of the values at its nodes.

    **At a corner, the mean over the cells that meet there.** Strain rate and
    viscosity jump from one cell to the next, so a corner has as many values as
    it has cells, and interpolation alone would keep the one written last. Both
    vary by orders of magnitude, so it is their logarithms that are averaged.

    **One PointEvaluator for all three fields**, so the points are located in
    the mesh once.
    """
    if n is None:                       # two sample points per element, per axis
        n = (2 * m["nx"] + 1, 2 * m["ny"] + 1)
    nx, ny = n
    xs = np.linspace(0.0, 4.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])

    Q = FunctionSpace(m["mesh"], "CG", 1)
    cells = assemble(interpolate(Constant(1.0), Q, access=op2.INC))

    def at_corners(expr):
        total = assemble(interpolate(ln(max_value(expr, 1e-12)), Q, access=op2.INC))
        return Function(Q).interpolate(exp(total / cells))

    eii = at_corners(m["epsii"])
    visc = at_corners(m["eta"](m["epsii"], m["p"]))
    uvec = m["z"].subfunctions[0]

    ev = PointEvaluator(m["mesh"], pts, tolerance=1e-8)
    E = np.asarray(ev.evaluate(eii)).reshape(ny, nx)
    M = np.asarray(ev.evaluate(visc)).reshape(ny, nx)
    U = np.asarray(ev.evaluate(uvec)).reshape(ny, nx, 2)

    return dict(x_km=xs * m["H"] / 1e3, depth_km=(1.0 - ys[::-1]) * m["H"] / 1e3,
                strain_rate=E[::-1], viscosity=M[::-1],
                vx=U[::-1, :, 0], vz=-U[::-1, :, 1])


def band_crest(flds, zmin=4.0, zmax=16.0):
    """The crest of the band left of the notch: ``(x_km, depth_km)`` arrays.

    In each row of the grid between two depths, the largest strain rate in the
    left half of the box, placed between grid points by a parabola through the
    three samples around it. With the default depths the crest is followed
    through the strong layer, clear of the free surface and of the notch.
    """
    E, x, z = flds["strain_rate"], flds["x_km"], flds["depth_km"]
    left = x < 0.5 * (x[0] + x[-1])
    xs, zs = [], []
    for i in np.where((z >= zmin) & (z <= zmax))[0]:
        j = int(np.argmax(np.where(left, E[i], -np.inf)))
        shift = 0.0
        if 0 < j < x.size - 1:
            a, b, c = E[i, j - 1 : j + 2]
            if a - 2.0 * b + c < 0:
                shift = 0.5 * (a - c) / (a - 2.0 * b + c)
        xs.append(x[j] + np.clip(shift, -1.0, 1.0) * (x[1] - x[0]))
        zs.append(z[i])
    return np.array(xs), np.array(zs)


def band_dip_deg(flds, zmin=4.0, zmax=16.0):
    """Mean dip of the left-hand band between two depths, in degrees.

    From a straight line through the band's crest, fitted as distance against
    depth, because the rows of the grid are what is sampled.
    """
    xs, zs = band_crest(flds, zmin, zmax)
    if zs.size < 3:
        return None
    slope = np.polyfit(zs, xs, 1)[0]                     # km sideways per km of depth
    return round(float(np.degrees(np.arctan2(1.0, abs(slope)))), 1)


def band_profile(flds, depth_km=10.0):
    """``(largest strain rate, full width at half maximum in km)`` of the band.

    Both from the row of the grid at ``depth_km``, half way down the strong
    layer. The half height is taken above the median strain rate of that row,
    and the width is interpolated between grid points.
    """
    E, x, z = flds["strain_rate"], flds["x_km"], flds["depth_km"]
    row = E[int(np.argmin(np.abs(z - depth_km)))]
    left = x < 0.5 * (x[0] + x[-1])
    j = int(np.argmax(np.where(left, row, -np.inf)))
    base = float(np.median(row))
    half = base + 0.5 * (row[j] - base)
    a, b = j, j
    while a > 0 and row[a] > half:
        a -= 1
    while b < row.size - 1 and row[b] > half:
        b += 1
    if row[j] <= base or row[a] > half or row[b] > half:
        return float(row[j]), None
    xa = np.interp(half, [row[a], row[a + 1]], [x[a], x[a + 1]])
    xb = np.interp(half, [row[b], row[b - 1]], [x[b], x[b - 1]])
    return float(row[j]), float(xb - xa)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["shortening", "extension"], required=True)
    ap.add_argument("--nx", type=int, default=128, help="cells across the box")
    ap.add_argument("--ny", type=int, help="cells from top to bottom; by default half as many")
    ap.add_argument("--notch-km", type=float, default=5.0,
                    help="width of the seeding notch in km (benchmark value 5)")
    ap.add_argument("--visc-floor", type=float, default=1e21,
                    help="lower bound on yielded viscosity in the strong layer (Pa s)")
    ap.add_argument("--picard-iters", type=int, default=50,
                    help="most Picard steps to take before handing over to "
                         "Newton; the loop stops sooner once it has converged")
    ap.add_argument("--strong-viscosity", type=float, default=1e23,
                    help="ductile viscosity of the strong layer, Pa s (the "
                         "benchmark uses 1e23, 1e24 and 5e24)")
    ap.add_argument("--dynamic-pressure", type=float, default=1.0,
                    help="weight of the dynamic pressure in the yield stress "
                         "(1: Drucker-Prager; 0: yield stress set by depth alone)")
    ap.add_argument("--out", default="lithosphere.npz",
                    help="where the fields go, sampled on a regular grid")
    ap.add_argument("--history", help="write the record of the Picard steps to this JSON file")
    args = ap.parse_args()
    args.ny = args.ny or args.nx // 2

    m = build(args.mode, args.nx, args.ny, visc_floor=args.visc_floor,
              notch_km=args.notch_km, dynamic_pressure=args.dynamic_pressure,
              strong_viscosity=args.strong_viscosity)
    res, steps = solve(m, picard_iters=args.picard_iters)
    res["mode"], res["nx"], res["ny"] = args.mode, args.nx, args.ny

    flds = sample(m)
    np.savez(args.out, **flds)
    res["output"] = args.out
    if args.history:
        with open(args.history, "w", encoding="utf-8") as f:
            json.dump(steps, f, indent=1)

    E = flds["strain_rate"]
    i, j = np.unravel_index(E.argmax(), E.shape)
    band_max, band_width = band_profile(flds)
    res["strain_rate_max"] = round(float(E.max()), 4)
    res["strain_rate_max_at_km"] = [round(float(flds["x_km"][j]), 1),      # distance, depth
                                    round(float(flds["depth_km"][i]), 1)]
    res["strain_rate_median"] = round(float(np.median(E)), 4)
    res["band_strain_rate"] = round(band_max, 4)
    res["band_width_km"] = None if band_width is None else round(band_width, 2)
    res["band_dip_deg"] = band_dip_deg(flds)
    res["cell_width_km"] = round(120.0 / args.nx, 3)
    res["visc_floor"] = args.visc_floor
    res["notch_km"] = args.notch_km
    res["dynamic_pressure"] = args.dynamic_pressure
    res["strong_viscosity"] = args.strong_viscosity

    print("RESULT " + json.dumps(res), flush=True)
