#!/usr/bin/env python3
"""
Convection in an annulus, a slice through a mantle: the model behind T14 and T15.

The slice lies between circles of radius 1.22 and 2.22. It is one unit deep, and
the ratio of its radii is that of the Earth's core and surface. The viscosity is
the same everywhere, the base is held at a temperature of 1 and the surface at 0,
and the Rayleigh number is the only parameter of the equations. Lengths are in
units of the depth L of the mantle, times in L^2 / kappa and velocities in
kappa / L.

The base slips freely. The surface either does the same (T14), as in G-ADOPT's
`2d_cylindrical` demo, whose equations and function spaces these are, or it moves
as plates do (T15): ``--plates`` names a file with the velocity along the surface,
at one time or at many.

    python3 tools/gadopt_annulus_case.py --ra 1e5 --tol 1e-2 --refine 3

One factorisation serves the whole run
--------------------------------------
With a constant viscosity the matrix of the Stokes equations never changes. What
changes from step to step is the right-hand side: the buoyancy and the motion of
the plates. So the matrix is factorised once, in the first step, and every later
step only substitutes into the factors. On a mesh of 64 by 16 cells that takes
5 ms, where the iterative solver of the demo takes 300.

What the equations leave open
-----------------------------
The pressure is known up to a constant, and an annulus with two slippery
boundaries can spin as a whole at no cost. Neither the constant nor the spin is
determined, so the matrix is singular, and the solver has to be told in which
directions (`create_stokes_nullspace`). Plates settle the spin: with ``--plates``
only the constant of the pressure is open.

Benchmarks
----------
``--ra 0`` leaves conduction alone, and ``--forcing N`` solves once for the flow
that the temperature cos(N theta) / r drives. `geodynkit.annulus` has the exact
answers to both.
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
from gadopt import *  # noqa: E402
from mpi4py import MPI  # noqa: E402
sys.argv = _ARGV

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from geodynkit.annulus import RMAX, RMIN  # noqa: E402

ROOT = COMM_WORLD.rank == 0


def layer_heights(n, refine):
    """Thickness of the layers from base to surface, `refine` times larger in the middle than at the edges."""
    middle = (np.arange(n) + 0.5) / n
    h = 1.0 + (refine - 1.0) * np.sin(np.pi * middle) ** 2
    return h / h.sum() * (RMAX - RMIN)


def start_temperature(a, X):
    """The temperature a run starts from, as an expression."""
    r, theta = sqrt(X[0] ** 2 + X[1] ** 2), atan2(X[1], X[0])
    if a.forcing is not None:
        return cos(a.forcing * theta) / r
    if a.start == "flat":                       # what a flat layer would settle to
        T = RMAX - r
    elif a.start == "conduction":               # what this one does
        T = ln(RMAX / r) / ln(RMAX / RMIN)
    else:                                       # a mixed interior between boundary layers
        T = (a.interior * erf((RMAX - r) / a.layer)
             + (1.0 - a.interior) * (1.0 - erf((r - RMIN) / a.layer)))
    return T + a.amplitude * cos(a.wavenumber * theta) * sin((r - RMIN) * pi)


class Plates:
    """The velocity of the surface: what the file says, interpolated in angle and time."""

    def __init__(self, path, V, X):
        with np.load(path) as f:
            self.theta = f["theta_deg"]
            self.time, self.along = np.atleast_1d(f["time"]), np.atleast_2d(f["velocity"])
        self.u = Function(V, name="Plates")
        xy = Function(V).interpolate(X).dat.data_ro
        self.at = np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360.0
        self.tangent = np.column_stack([-xy[:, 1], xy[:, 0]]) / np.hypot(*xy.T)[:, None]

    def move_to(self, t):
        i = int(np.clip(np.searchsorted(self.time, t), 1, max(self.time.size - 1, 1)))
        now = self.along[0]
        if self.time.size > 1:
            w = np.clip((t - self.time[i - 1]) / (self.time[i] - self.time[i - 1]), 0.0, 1.0)
            now = (1.0 - w) * self.along[i - 1] + w * self.along[i]
        self.u.dat.data[:] = self.tangent * np.interp(self.at, self.theta, now, period=360.0)[:, None]


class HeatFlow:
    """Mean heat flow through the surface and the base, from the energy equation itself.

    Tested with a function that is one on a boundary and zero at every other node, the
    discrete equation has the heat flow through that boundary as its only unknown. That
    is more accurate than the slope of the temperature there (T14 compares the two).
    """

    def __init__(self, T, u, dt, energy, side):
        Q = T.function_space()
        self.before = Function(Q)
        middle = 0.5 * (T + self.before)
        self.forms = {}
        for name, where, over, sign in (("top", side.top, ds_t, -1.0), ("base", side.bottom, ds_b, 1.0)):
            one = Function(Q)
            DirichletBC(Q, 1.0, where).apply(one)
            carried = one
            if energy.su_advection:             # the test function of the stabilised scheme
                carried = one + energy.eq_attrs["su_nubar"] / (dot(u, u) + 1e-12) * dot(u, grad(one))
            length = assemble(Constant(1.0) * over(domain=Q.mesh()))
            self.forms[f"heat_{name}"] = Constant(sign / length) * (
                one * (T - self.before) / dt + carried * dot(u, grad(middle)) + dot(grad(middle), grad(one))) * dx

    def __call__(self):
        return {name: float(assemble(form)) for name, form in self.forms.items()}


def build(a):
    circle = CircleManifoldMesh(a.ncells, radius=RMIN, degree=2)
    mesh = ExtrudedMesh(circle, layers=a.nlayers, layer_height=layer_heights(a.nlayers, a.refine),
                        extrusion_type="radial")
    mesh.cartesian = False
    side = get_boundary_ids(mesh)
    X = SpatialCoordinate(mesh)

    V, W, Q = VectorFunctionSpace(mesh, "CG", 2), FunctionSpace(mesh, "CG", 1), FunctionSpace(mesh, "CG", 2)
    Z = MixedFunctionSpace([V, W])
    z = Function(Z)
    u, _ = split(z)
    T = Function(Q, name="Temperature").interpolate(start_temperature(a, X))

    plates = Plates(a.plates, V, X) if a.plates else None
    top = {"un": 0} if plates is None else {"u": plates.u}
    undetermined = create_stokes_nullspace(Z, closed=True, rotational=plates is None)
    approximation = BoussinesqApproximation(Constant(a.ra))
    dt = Constant(a.dt_first)
    stokes = StokesSolver(z, approximation, T, bcs={side.bottom: {"un": 0}, side.top: top},
                          nullspace=undetermined, transpose_nullspace=undetermined,
                          solver_parameters="direct", constant_jacobian=True)
    # The diffusivity decides how much diffusion upwinding has to add, and the solver works
    # that out before it looks at `approximation`.
    energy = EnergySolver(T, u, approximation, dt, ImplicitMidpoint, eq_attrs={"diffusivity": 1.0},
                          bcs={side.bottom: {"T": 1.0}, side.top: {"T": 0.0}}, su_advection=a.su)
    return dict(mesh=mesh, X=X, z=z, T=T, Q=Q, plates=plates, stokes=stokes, energy=energy, dt=dt,
                adapt=TimestepAdaptor(dt, u, V, target_cfl=a.courant, maximum_timestep=a.dt_max),
                heat=HeatFlow(T, u, dt, energy, side),
                gd=GeodynamicalDiagnostics(z, T, side.bottom, side.top, quad_degree=6))


def run(m, a, out):
    """Step until steady, or until the time or the steps are up. Returns the record and how it ended."""
    before = m["heat"].before
    rows, now, kept = [], 0.0, []
    stops = sorted({t for t in a.keep_at if 0.0 < t < a.time} | {a.time})
    for step in range(a.max_steps):
        if m["plates"]:
            m["plates"].move_to(now)
        m["stokes"].solve()
        if step:
            m["adapt"].update_timestep()
        stop = next(t for t in stops if t > now)
        arrives = now + float(m["dt"]) >= stop * (1.0 - 1e-9)
        if arrives:
            m["dt"].assign(stop - now)
        dt = float(m["dt"])
        before.assign(m["T"])
        m["energy"].solve()
        now = stop if arrives else now + dt

        change = float(sqrt(assemble((m["T"] - before) ** 2 * dx))) / dt
        lowest = m["mesh"].comm.allreduce(m["T"].dat.data_ro.min(), MPI.MIN)
        highest = m["mesh"].comm.allreduce(m["T"].dat.data_ro.max(), MPI.MAX)
        rows.append(dict(step=step, time=now, dt=dt, change_rate=change, u_rms=float(m["gd"].u_rms()),
                         **m["heat"](), slope_top=float(m["gd"].Nu_top()), slope_base=float(m["gd"].Nu_bottom()),
                         T_mean=float(m["gd"].T_avg()), T_min=float(lowest), T_max=float(highest)))
        steady = change < a.tol
        last = steady or now >= a.time or step == a.max_steps - 1
        if ROOT and (step % a.report_every == 0 or last):
            print("  step {step:5d}  t {time:.6f}  dt {dt:.2e}  dT/dt {change_rate:.2e}  u_rms {u_rms:9.3f}  "
                  "heat {heat_base:7.4f} in, {heat_top:7.4f} out".format(**rows[-1]), flush=True)
        if last:
            return rows, steady, kept
        if arrives:
            kept.append(step)
            out.update({f"step{step}_{k}": v for k, v in sample(m, a).items()})


def sample(m, a):
    """The state on a regular grid of angle and radius, the form GMT's polar projection wants."""
    theta, r = np.linspace(0.0, 360.0, a.ntheta), np.linspace(RMIN, RMAX, a.nr)
    TH, R = np.meshgrid(np.radians(theta), r)
    # Between its nodes the edge of the mesh is a hair off the circle, which the tolerance covers.
    at = PointEvaluator(m["mesh"], np.column_stack([(R * np.cos(TH)).ravel(), (R * np.sin(TH)).ravel()]),
                        tolerance=0.1)
    T = np.asarray(at.evaluate(m["T"])).reshape(TH.shape)
    u = np.asarray(at.evaluate(m["z"].subfunctions[0])).reshape(*TH.shape, 2)
    outward = m["X"] / sqrt(dot(m["X"], m["X"]))
    slope = Function(FunctionSpace(m["mesh"], "DQ", 1)).interpolate(-dot(grad(m["T"]), outward))
    q = np.asarray(at.evaluate(slope)).reshape(TH.shape)
    return dict(temperature=T, u_r=u[..., 0] * np.cos(TH) + u[..., 1] * np.sin(TH),
                u_theta=u[..., 1] * np.cos(TH) - u[..., 0] * np.sin(TH),
                heat_flow_top=q[-1], heat_flow_base=q[0])


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ncells", type=int, default=64, help="cells around the annulus")
    p.add_argument("--nlayers", type=int, default=16, help="cells across it")
    p.add_argument("--refine", type=float, default=1.0,
                   help="how many times thicker the cells in the middle are than those at the boundaries")
    p.add_argument("--ra", type=float, default=1e5, help="Rayleigh number")
    p.add_argument("--plates", help="npz file with the velocity of the surface: theta_deg, time and velocity "
                                    "(time by angle), the last two without dimensions")
    p.add_argument("--start", choices=["conduction", "flat", "mixed"], default="conduction",
                   help="temperature at the start: the conductive state of the annulus, that of a flat layer, "
                        "or a mixed interior between boundary layers")
    p.add_argument("--interior", type=float, default=0.4, help="temperature inside, for --start mixed")
    p.add_argument("--layer", type=float, default=0.05, help="scale of the boundary layers, for --start mixed")
    p.add_argument("--wavenumber", type=int, default=4, help="bulges of the first disturbance")
    p.add_argument("--amplitude", type=float, default=0.02, help="size of the first disturbance")
    p.add_argument("--forcing", type=int, help="benchmark: the flow driven by the temperature cos(FORCING theta) / r")
    p.add_argument("--su", action="store_true", help="streamline-upwind stabilisation of the energy equation")
    p.add_argument("--tol", type=float, default=0.0,
                   help="stop when the temperature changes by less than this (L2 norm) per unit of time")
    p.add_argument("--time", type=float, default=np.inf, help="stop at this time")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--courant", type=float, default=1.0, help="cells that the flow may cross in a timestep")
    p.add_argument("--dt-first", type=float, default=1e-6)
    p.add_argument("--dt-max", type=float, default=0.1)
    p.add_argument("--keep-at", type=float, nargs="*", default=[], help="times at which to keep the state")
    p.add_argument("--ntheta", type=int, default=361, help="angles of the output grid")
    p.add_argument("--nr", type=int, default=101, help="radii of the output grid")
    p.add_argument("--report-every", type=int, default=50)
    p.add_argument("--out", default="annulus.npz")
    p.add_argument("--history", help="json file for the record of the steps")
    return p.parse_args()


def main():
    a = parse()
    began = time.perf_counter()
    m = build(a)
    out = {}
    if a.forcing is None:
        rows, steady, kept = run(m, a, out)
    else:
        m["stokes"].solve()
        rows, steady, kept = [], True, []
    seconds = time.perf_counter() - began
    out.update(sample(m, a), theta_deg=np.linspace(0.0, 360.0, a.ntheta), radius=np.linspace(RMIN, RMAX, a.nr))
    unknowns = m["z"].function_space().dim() + m["Q"].dim()
    if not ROOT:
        return
    np.savez_compressed(a.out, **out)
    if a.history:
        with open(a.history, "w", encoding="utf-8") as f:
            json.dump(dict(steps=rows, kept=kept), f)
    last = {k: v for k, v in rows[-1].items() if k not in ("step", "dt", "T_min", "T_max")} if rows else {}
    print("RESULT " + json.dumps(dict(
        ncells=a.ncells, nlayers=a.nlayers, ra=a.ra, unknowns=unknowns, procs=COMM_WORLD.size, steady=steady,
        steps=len(rows), seconds=round(seconds, 1), **last,
        T_min=min((r["T_min"] for r in rows), default=None), T_max=max((r["T_max"] for r in rows), default=None))),
        flush=True)


if __name__ == "__main__":
    main()
