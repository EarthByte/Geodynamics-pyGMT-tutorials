#!/usr/bin/env python3
"""
What a timestep costs: the measurements behind T08.

The model is the convecting box of T06 and T07, with quadratic velocity and
temperature and linear pressure, or with ``--dim 3`` a cube of the same kind. For
each grid (``--nx``) and each way of solving the Stokes equations (``--stokes``)
this script takes a few steps and times each one, so that a notebook can compare
them:

direct      factorise the matrix, at every step. G-ADOPT's choice in two dimensions.
iterative   conjugate gradients with algebraic multigrid for the velocity, inside an
            iteration for the pressure. G-ADOPT's choice in three dimensions.
once        factorise at the first step and only substitute afterwards, which is right
            as long as the viscosity does not change.

    python3 tools/gadopt_scaling_case.py --nx 32 64
    mpiexec -n 2 python3 tools/gadopt_scaling_case.py --nx 32 64

What is timed
-------------
Only the solves, and only from the third step on. The first pays for things that are done
once, such as the compilation of kernels and the plan of the factorisation, and the second
still takes longer than those that follow. Every configuration gets the same time
(``--seconds``) and at least five steps, and what is reported is the fastest of them: every
step is the same work, and another program on the machine can slow one down but not speed it up.
"""

import argparse
import json
import os
import statistics
import sys
import time

# PETSc reads `sys.argv` when it is imported and complains about flags it does
# not know, so ours are hidden from it meanwhile. G-ADOPT announces every solve
# at its default log level.
_ARGV = sys.argv[:]
sys.argv = sys.argv[:1]
os.environ.setdefault("GADOPT_LOGLEVEL", "WARNING")
from gadopt import *  # noqa: E402
sys.argv = _ARGV

WAYS = {"direct": dict(solver_parameters="direct"),
        "iterative": dict(solver_parameters="iterative"),
        "once": dict(solver_parameters="direct", constant_jacobian=True)}


def build(nx, way, ra, dim):
    """A box of nx cells a side, with free-slip walls. Returns its two solvers and what they need."""
    mesh = UnitSquareMesh(nx, nx, quadrilateral=True)
    if dim == 3:
        mesh = ExtrudedMesh(mesh, nx)
    mesh.cartesian = True
    side = get_boundary_ids(mesh)
    walls = {side.left: {"ux": 0}, side.right: {"ux": 0}}
    if dim == 3:
        walls |= {side.front: {"uy": 0}, side.back: {"uy": 0}}
    floors = {b: {"uz" if dim == 3 else "uy": 0} for b in (side.bottom, side.top)}
    V, W, Q = VectorFunctionSpace(mesh, "CG", 2), FunctionSpace(mesh, "CG", 1), FunctionSpace(mesh, "CG", 2)
    Z = MixedFunctionSpace([V, W])
    z = Function(Z)
    u, _ = split(z)
    X = SpatialCoordinate(mesh)
    T = Function(Q).interpolate((1.0 - X[dim - 1]) + 0.05 * cos(pi * X[0]) * sin(pi * X[dim - 1]))
    dt = Constant(1e-6)
    approximation = BoussinesqApproximation(Constant(ra))
    constant = create_stokes_nullspace(Z, closed=True, rotational=False)
    rigid = create_stokes_nullspace(Z, closed=False, rotational=True, translations=list(range(dim)))
    stokes = StokesSolver(z, approximation, T, bcs=walls | floors, nullspace=constant,
                          transpose_nullspace=constant, near_nullspace=rigid, **WAYS[way])
    energy = EnergySolver(T, u, approximation, dt, ImplicitMidpoint, eq_attrs={},    # its own, not the shared default
                          bcs={side.bottom: {"T": 1.0}, side.top: {"T": 0.0}})
    return dict(stokes=stokes, energy=energy, adapt=TimestepAdaptor(dt, u, V, maximum_timestep=0.1),
                comm=mesh.comm, unknowns=Z.dim(), unknowns_energy=Q.dim())


def measure(nx, way, ra, dim, seconds):
    """Shortest time of a Stokes and of an energy solve, and how far the middle half of the steps spreads."""
    m = build(nx, way, ra, dim)
    comm = m["comm"]

    def timed(solver):
        comm.Barrier()
        began = time.perf_counter()
        solver.solve()
        comm.Barrier()
        return time.perf_counter() - began

    for _ in range(2):
        timed(m["stokes"]), timed(m["energy"])
    stokes, energy = [], []
    began = time.perf_counter()
    while comm.bcast(len(stokes) < 5 or time.perf_counter() - began < seconds):
        m["adapt"].update_timestep()
        stokes.append(timed(m["stokes"]))
        energy.append(timed(m["energy"]))
    low, _, high = statistics.quantiles(stokes, n=4)
    return dict(dim=dim, nx=nx, stokes=way, procs=comm.size, unknowns=m["unknowns"], unknowns_energy=m["unknowns_energy"],
                steps=len(stokes), seconds_stokes=min(stokes), seconds_energy=min(energy),
                spread=(high - low) / statistics.median(stokes))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nx", type=int, nargs="+", default=[32], help="cells per side of the box, one or more")
    p.add_argument("--stokes", nargs="+", choices=list(WAYS), default=list(WAYS))
    p.add_argument("--dim", type=int, choices=[2, 3], default=2)
    p.add_argument("--ra", type=float, default=1e4)
    p.add_argument("--seconds", type=float, default=1.0, help="how long to measure each configuration")
    a = p.parse_args()
    rows = [measure(nx, way, a.ra, a.dim, a.seconds) for nx in a.nx for way in a.stokes]
    if COMM_WORLD.rank == 0:
        print("RESULT " + json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
