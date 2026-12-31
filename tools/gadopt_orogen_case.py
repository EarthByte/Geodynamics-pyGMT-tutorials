#!/usr/bin/env python3
"""
A mountain belt in a box that floats.

The model is the rift driver's (`gadopt_rift_case.py`, which this file imports
rather than repeats): three advected layers, visco-plastic rheology with strain
weakening, an evolving geotherm and a free surface. Two things differ. The walls
move together; and the base of the box is open, so the lithosphere floats on
what lies beneath it and thickened crust grows a root instead of standing on a
rigid floor.

    python3 tools/gadopt_orogen_case.py --steps 40 --out orogen.npz
    python3 tools/gadopt_orogen_case.py --base rigid ...        # T13's box
    python3 tools/gadopt_orogen_case.py --moho-c 700 ...        # a hotter plate

A third kind of run starts from an orogen that already exists: thick, hot crust
on the left of the box and the reference lithosphere on the right, floating in
balance, with walls that do not move. What happens next is the crust's own
doing, and `--melt` decides whether partial melt takes part in it:

    python3 tools/gadopt_orogen_case.py --mode static --plateau-km 150 \
        --plateau-geotherm hot.txt --melt ramp --time-myr 1 ...

A model can also go on from where another one stopped, after a rest. This is how
a rift is turned into a mountain belt: the first run stretches the plate and
keeps its state, the second lets it cool for 100 million years, forgets which
rocks were broken, and pushes:

    python3 tools/gadopt_orogen_case.py --mode extension --time-myr 6 \
        --save-state rift_state.npz ...
    python3 tools/gadopt_orogen_case.py --mode shortening --time-myr 6 \
        --start rift_state.npz --wait-myr 100 --heal ...

Two benchmarks check the two boundaries before any mountain is built on them:

    python3 tools/gadopt_orogen_case.py --benchmark relaxation
        the free surface: a cosine load in an isoviscous box decays with an
        analytic time constant, and the measured one gives the density the
        surface actually loads the flow with;
    python3 tools/gadopt_orogen_case.py --benchmark slab-drop
        the open base: a slab of rock laid on the layered column sinks until
        (1 - rho_crust / rho_mantle) of it is left standing -- Airy isostasy,
        as a ratio of two densities.

Every run ends with one line, `RESULT {...}`, which is what the notebooks read.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

# As in the rift driver: hide our flags from PETSc, and keep G-ADOPT quiet.
_ARGV = sys.argv[:]
sys.argv = sys.argv[:1]
os.environ.setdefault("GADOPT_LOGLEVEL", "WARNING")
from gadopt import *  # noqa: E402,F401,F403

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gadopt_rift_case as R  # noqa: E402

sys.argv = _ARGV

G = 9.81
LI_MANTLE_DENSITY = R.LI.MANTLE_LITHOSPHERE.density     # the driver's rho in rho*cp


# ---------------------------------------------------------------------------
# Benchmark 1: the free surface
# ---------------------------------------------------------------------------
def relaxation(nx=64, ny=32, steps=40, rho=2700.0, rho_ref=3300.0, theta=0.5):
    """Decay of a cosine load on an isoviscous box, against the analytic time.

    Free-slip walls and base, one wavelength across a box twice as wide as it
    is deep. For viscosity mu, wavenumber k and depth D the amplitude decays as
    exp(-t / tau) with (Kramer et al. 2012)

        tau = 2 k mu / (rho g) * (D k + sinh(D k) cosh(D k)) / sinh(D k)^2

    where rho is the density of the load. So the measured tau is a measurement
    of the density the free surface loads the flow with, whatever was meant.
    The interior has density ``rho`` throughout and buoyancy is written against
    ``rho_ref``, exactly as the drivers write it; the answer must be ``rho``
    whatever ``rho_ref`` is.
    """
    mesh = RectangleMesh(nx, ny, 2.0, 1.0, quadrilateral=True)
    mesh.cartesian = True
    bnd = get_boundary_ids(mesh)
    V = VectorFunctionSpace(mesh, "CG", 2)
    W = FunctionSpace(mesh, "CG", 1)
    z = Function(MixedFunctionSpace([V, W, W]))
    X = SpatialCoordinate(mesh)

    buoy = G * R.H**2 / (R.MU0 * R.U0)       # per kg/m3, as in the driver
    k, depth, eta0 = pi, 1.0, 1e-3            # 100 m of relief on a 100 km box
    z.subfunctions[2].interpolate(eta0 * cos(k * X[0]))

    shape = ((depth * k + np.sinh(depth * k) * np.cosh(depth * k))
             / np.sinh(depth * k) ** 2)
    tau_analytic = 2.0 * k / (buoy * rho) * shape
    dt = Constant(tau_analytic / 20.0)

    approximation = BoussinesqApproximation(
        0, mu=1.0, g=1.0, RaB=buoy, delta_rho=Constant(rho - rho_ref))
    bcs = {bnd.left: {"ux": 0}, bnd.right: {"ux": 0}, bnd.bottom: {"uy": 0},
           bnd.top: R.free_surface_bc(buoy, rho_ref)}
    solver = StokesSolver(z, approximation, bcs=bcs, dt=dt, theta=theta)

    eta = z.subfunctions[2]
    mode = cos(k * X[0])
    norm_mode = assemble(mode**2 * ds(bnd.top))
    amplitude = [eta0]
    for _ in range(steps):
        solver.solve()
        amplitude.append(float(assemble(eta * mode * ds(bnd.top)) / norm_mode))
    t = float(dt) * np.arange(len(amplitude))
    tau = -1.0 / np.polyfit(t, np.log(np.abs(amplitude)), 1)[0]
    return dict(
        benchmark="relaxation", nx=nx, ny=ny, steps=steps, theta=theta,
        rho=rho, rho_ref=rho_ref,
        tau_over_analytic=round(float(tau / tau_analytic), 5),
        load_density=round(float(rho * tau_analytic / tau), 1),
        tau_analytic_kyr=round(float(tau_analytic * R.T_SCALE / R.YEAR / 1e3), 3),
        time_kyr=[round(float(v * R.T_SCALE / R.YEAR / 1e3), 4) for v in t],
        amplitude_m=[round(float(a * R.H), 4) for a in amplitude],
    )


# ---------------------------------------------------------------------------
# The model, and what is measured on it
# ---------------------------------------------------------------------------
def surface_nodes(m):
    """Indices of the free-surface unknowns that lie on the top boundary."""
    if "_top_nodes" not in m:
        height = m["z"].function_space().sub(2)
        nodes = DirichletBC(height, 0.0, m["boundary"].top).nodes
        m["_top_nodes"] = nodes[nodes < height.node_set.size]    # those we own
    return m["_top_nodes"]


def topography_km(m):
    """Surface displacement at the nodes of the top boundary, in km."""
    eta = m["z"].subfunctions[2].dat.data_ro[surface_nodes(m)]
    return eta * R.H / 1e3


def fastest_flow(m):
    """The largest velocity in the box: ``(speed, x, y, ux, uy)``, model units."""
    if "_u_xy" not in m:
        V = m["u"].function_space()
        m["_u_xy"] = Function(V).interpolate(m["X"]).dat.data_ro.copy()
    u, xy = m["u"].dat.data_ro, m["_u_xy"]
    speed = np.hypot(u[:, 0], u[:, 1])
    k = int(np.argmax(speed)) if speed.size else None
    here = (-1.0,) * 5 if k is None else (
        float(speed[k]), float(xy[k, 0]), float(xy[k, 1]),
        float(u[k, 0]), float(u[k, 1]))
    return max(m["mesh"].comm.allgather(here))


def record_topography(n, m, rec):
    comm, top = m["mesh"].comm, m["boundary"].top
    if m.get("_fill_to_km") is not None:
        m["_deposited"] = m.get("_deposited", 0.0) + deposit(m, m["_fill_to_km"])
        rec["deposited_km2"] = round(m["_deposited"], 4)
    topo = topography_km(m)
    mean = assemble(m["z"].subfunctions[2] * ds(top)) / m["aspect"]
    speed, x, y, ux, uy = fastest_flow(m)
    rec.update(topo_min_km=round(R.smallest(topo, comm), 4),
               topo_max_km=round(R.largest(topo, comm), 4),
               topo_mean_km=round(float(mean) * R.H / 1e3, 5),
               time_myr=round(model_time_myr(m), 6),
               u_max_cm_yr=round(speed * R.RATE_CM_YR, 4),
               u_max_at_km=[round(x * R.H / 1e3, 1),
                            round((1.0 - y) * R.H / 1e3, 1)],
               u_max_direction=[round(ux, 3), round(uy, 3)])
    if n + 1 in m.get("_keep", ()):
        m["_kept"].update({f"step{n + 1}_{name}": field for name, field
                           in state(m, *m["_cells"]).items()})
    every = m.get("_snapshot_every")
    if every and (n + 1) % every == 0:
        x_km = np.concatenate(comm.allgather(m["_top_x_km"]))
        profile = np.concatenate(comm.allgather(topo))
        order = np.argsort(x_km)
        m.setdefault("_snapshots", []).append(dict(
            time_myr=rec["time_myr"], x_km=np.round(x_km[order], 3).tolist(),
            topography_km=np.round(profile[order], 4).tolist()))


def model_time_myr(m):
    return m.get("time", 0.0) * R.T_SCALE / R.YEAR / 1e6


def set_topography(m, eta_km):
    """Start from a surface displaced by `eta_km` (a number or a UFL expression)."""
    value = eta_km * 1e3 / R.H
    for f in (m["z"], m["z_old"]):
        f.subfunctions[2].interpolate(value)


def deposit(m, level_km):
    """Fill whatever lies below ``level_km`` with sediment; returns the area filled, km2.

    The sediment is rock of the upper crust in every respect: density, strength
    and heat production. It weighs on the plate from the next step on, the plate
    goes down under it, and there is room for more.
    """
    top = surface_nodes(m)
    before = assemble(m["z"].subfunctions[2] * ds(m["boundary"].top))
    for f in (m["z"], m["z_old"]):
        eta = f.subfunctions[2].dat
        eta.data[top] = np.maximum(m["z"].subfunctions[2].dat.data_ro[top], level_km * 1e3 / R.H)
    after = assemble(m["z"].subfunctions[2] * ds(m["boundary"].top))
    return (after - before) * (R.H / 1e3) ** 2


def surface_x_km(m):
    """Horizontal position, in km, of every unknown of the surface height."""
    W = m["z"].function_space().sub(2).collapse()
    return Function(W).interpolate(m["X"][0]).dat.data_ro * R.H / 1e3


# ---------------------------------------------------------------------------
# An orogen that already exists
# ---------------------------------------------------------------------------
def plateau(m, nx, ny, width_km, ramp_km, factor, geotherm):
    """Thick, hot crust on the left of a freshly built model; returns its height.

    `m` comes from `R.build` with flat layers and the reference geotherm, and
    keeps both on the right. Left of ``width_km`` each crustal layer is
    ``factor`` times as thick, with a cosine ramp ``ramp_km`` wide centred on
    ``width_km`` between the two. ``geotherm`` (depth below the plateau's own
    surface in km, kelvin) is the temperature on the left, blended across the
    same ramp.

    The mesh ends at the reference level, and a plateau stands above that. So
    the thickened column is hung from its own surface: if the plateau is h
    high, its layers sit h shallower in the mesh than their thicknesses add up
    to, and the rock at depth z of the mesh has the temperature the column has
    at z + h. The part above the reference level is carried as the surface
    height, which is a load and nothing more. h is the height at which the
    column floats, found from the model's own density field (melt included, if
    there is any), so the run starts in Airy balance and nothing moves unless
    rock can flow sideways. The reference column, against which buoyancy and
    the open base are written, stays the lithosphere on the right.

    Returns ``(x_km, floating_km)``, the starting topography.
    """
    X, H = m["X"], R.H
    x0 = (width_km - 0.5 * ramp_km) * 1e3 / H
    span = ramp_km * 1e3 / H
    z_col = np.asarray(geotherm[0], float)
    T_col = np.asarray(geotherm[1], float)

    xi = max_value(min_value((X[0] - x0) / span, 1.0), 0.0)
    s = 0.5 * (1.0 + cos(pi * xi))            # 1 on the plateau, 0 on the foreland
    ds_dx = -0.5 * pi / span * sin(pi * xi)

    Q = m["Q"]
    xq = Function(Q).interpolate(X[0]).dat.data_ro
    zq_km = (1.0 - Function(Q).interpolate(X[1]).dat.data_ro) * H / 1e3
    w = 0.5 * (1.0 + np.cos(np.pi * np.clip((xq - x0) / span, 0.0, 1.0)))
    T_reference = m["Tfield"].dat.data_ro.copy()
    crust = m["crust_km"] * 1e3 / H
    x_km, depth_km, grid, _ = R.sampler(m, nx, ny)

    def lay_out(h_km):
        """Layers and temperature for a plateau h_km high; its floating height."""
        h = h_km * 1e3 / H
        # The two interfaces, as signed distances. A level set wants the
        # distance normal to the interface; on the ramp the vertical distance
        # is longer than that by sqrt(1 + slope^2), which is divided out.
        for psi, depth in zip(m["ls"], (crust, 0.5 * crust)):    # Moho, mid-crust
            y = 1.0 - (depth * (1.0 + (factor - 1.0) * s) - h * s)
            slope = (h - depth * (factor - 1.0)) * ds_dx
            assign_level_set_values(psi, m["epsilon"],
                                    (X[1] - y) / sqrt(1.0 + slope**2))
        hot = np.interp(zq_km + h_km, z_col, T_col)
        m["Tfield"].dat.data[:] = (1.0 - w) * T_reference + w * hot
        deficit = np.trapezoid(grid(m["rho_buoyant"]) - grid(m["rho_ref"]),
                               depth_km, axis=0)
        return -deficit / m["layers"][2].density

    def settle():
        """Find the height at which the plateau floats, and put the surface there."""
        h_km = 0.0
        for _ in range(12):
            floating = lay_out(h_km)
            if abs(floating[0] - h_km) < 1e-4:
                break
            h_km = float(floating[0])
        eta = np.interp(surface_x_km(m), x_km, floating) * 1e3 / H
        for f in (m["z"], m["z_old"]):
            f.subfunctions[2].dat.data[:] = eta
        return floating

    floating = settle()
    if m.get("lagged_stokes"):
        # The melt law reads the pressure of the last Stokes solve, and there
        # has not been one. Solve once at rest, take its pressure, undo the
        # surface's first move, and settle again with the melt that pressure
        # gives. One pass is enough: the second changes the load by metres.
        R.solve_stokes(m, max_iters=4 * m["max_iters"], cold=True)
        for copy, field in m["lagged_stokes"]:
            copy.assign(field)
        floating = settle()
    # The temperature at the top of the mesh is that of rock h below a plateau
    # surface, and stays so.
    m["T_top"].assign(m["Tfield"])
    return x_km, floating


# ---------------------------------------------------------------------------
# A model that goes on from another one
# ---------------------------------------------------------------------------
def unknowns(m):
    """What a model remembers from one step to the next: the height of its surface,
    its two interfaces, how much its rocks have been broken, and their temperature."""
    return dict(height=m["z"].subfunctions[2], moho=m["ls"][0], upper=m["ls"][1],
                strain=m["strain"], temperature=m["Tfield"])


def save_state(m, path):
    """Keep the state of a model, unknown by unknown, for `take_over`."""
    if m["mesh"].comm.size > 1:
        raise SystemExit("the state of a model can only be kept by a run on one process")
    np.savez(path, **{name: f.dat.data_ro for name, f in unknowns(m).items()})


def take_over(m, path):
    """Put a freshly built model into the state that another run has kept.

    The two have to have the same mesh and the same layers to start from. The
    layers matter because the undeformed plate is what buoyancy and the open
    base are measured against, and that is built again here. The flow is not
    taken over. It is found from nothing at the first step, as in any run, so
    the walls may move at another speed, or the other way.
    """
    if m["mesh"].comm.size > 1:
        raise SystemExit("the state of a model can only be taken over by a run on one process")
    kept = np.load(path)
    for name, f in unknowns(m).items():
        if kept[name].shape != f.dat.data_ro.shape:
            raise SystemExit(f"{path} belongs to another mesh: {name} has {kept[name].size} values "
                             f"there and {f.dat.data_ro.size} here")
        f.dat.data[...] = kept[name]
    m["z_old"].subfunctions[2].assign(m["z"].subfunctions[2])


def rest(m, time_myr, step_myr=1.0):
    """Let a model conduct heat for a while, with its walls and its rocks standing still.

    Density in these models depends on the kind of rock and on melt, and not on
    temperature, so a plate that floats goes on floating while it cools.
    """
    steps = max(1, int(np.ceil(time_myr / step_myr)))
    m["z"].subfunctions[0].assign(0.0)
    usual = float(m["dt"])
    m["dt"].assign(time_myr * 1e6 * R.YEAR / R.T_SCALE / steps)
    for _ in range(steps):
        m["energy"].solve()
    m["dt"].assign(usual)


def slab_drop(nx=32, ny=16, steps=12, eta0_km=2.0, theta=1.0, crust_km=35.0):
    """A slab of rock laid on the column, and how much of it is left standing.

    The walls do not move and nothing is seeded. The surface starts `eta0_km`
    above its reference level everywhere, which is a slab of upper crust of
    that thickness added to a column that was in balance. On an open base the
    column sinks as a whole, mantle leaving through the bottom, until the
    weight of what still stands above the reference level equals the weight of
    the mantle its root has displaced:

        rho_c * eta = (rho_m - rho_c) * (eta0 - eta)
        eta / eta0  = 1 - rho_c / rho_m

    Nothing deforms, so no viscosity enters and the answer is a ratio of two
    densities. It is also the test of the time stepping, because the surface is
    advanced implicitly and the interfaces below it explicitly.
    """
    m = R.build(nx, ny, free_surface=True, thermal=False, crust_km=crust_km,
                mode="static", base="open", fs_theta=theta,
                seed_mode="random", seed_amp=0.0)
    set_topography(m, eta0_km)
    hist, secs = R.run(m, steps, each_step=record_topography)
    rho_c = m["layers"][2].density
    rho_m = m["layers"][0].density
    series = [eta0_km] + [h["topo_mean_km"] for h in hist]
    return dict(
        benchmark="slab-drop", nx=nx, ny=ny, steps=steps, theta=theta,
        eta0_km=eta0_km, rho_crust=rho_c, rho_mantle=rho_m,
        expected_ratio=round(1.0 - rho_c / rho_m, 5),
        measured_ratio=round(series[-1] / eta0_km, 5),
        ratio_by_step=[round(v / eta0_km, 5) for v in series],
        spread_km=round(hist[-1]["topo_max_km"] - hist[-1]["topo_min_km"], 6),
        level_set_excursion=max(h["ls_excursion"] for h in hist),
        seconds=round(secs, 1),
    )


def still_column(geotherm, crust_km=70.0, heat_production=None, time_myr=10.0,
                 ny=50, latent=True, dt_max=4e-3):
    """A column in which nothing moves, heating from within: the energy equation alone.

    The lithosphere is the same from wall to wall, the walls stand still, and
    melt is allowed to do one thing only -- take up latent heat (or, with
    ``latent=False``, nothing at all). So the flow solver has no work to do
    and what is left is conduction, heat production and melting, in a model
    that is otherwise the full driver. Its answer can be laid beside the
    one-dimensional column of `geodynkit.column`, which conserves enthalpy to
    one part in a hundred thousand and is itself checked against a similarity
    solution (T16).

    Returns the temperature (K) and melt fraction against depth (km) at
    ``time_myr``, with the start for reference.
    """
    nx = 4
    m = R.build(nx, ny, aspect=nx / ny, free_surface=True, thermal=True,
                crust_km=crust_km, mode="static", base="open",
                seed_mode="random", seed_amp=0.0, geotherm=geotherm,
                heat_production=heat_production, melt="ramp",
                melt_feedbacks=("latent",) if latent else (), dt_max=dt_max)
    x_km, depth_km, grid, _ = R.sampler(m, nx, ny)
    mid = x_km.size // 2
    start_T = grid(m["Tfield"])[:, mid]
    start_M = grid(m["melt_fraction"], positive=True)[:, mid]
    until = time_myr * 1e6 * R.YEAR / R.T_SCALE
    hist, secs = R.run(m, int(np.ceil(until / dt_max)) + 2, until=until)
    return dict(
        depth_km=depth_km, temperature=grid(m["Tfield"])[:, mid],
        melt=grid(m["melt_fraction"], positive=True)[:, mid],
        start_temperature=start_T, start_melt=start_M,
        steps=len(hist), seconds=round(secs, 1),
        time_myr=round(model_time_myr(m), 6),
        u_max=R.largest(np.abs(m["u"].dat.data_ro), m["mesh"].comm),
        thermal=dict(conductivity=2.5, density=float(LI_MANTLE_DENSITY),
                     heat_capacity=1000.0,
                     heat_production=[l.heat_production for l in m["column"]],
                     T_top=m["T_surface"], T_bottom=m["T_base"]),
    )


def floating_height(fields):
    """Where the surface of each column would stand (km) if the column were on its own.

    One that weighs less than the column the model started from rises, and mantle
    follows from below, until the two weigh the same. It goes up by the mass that it
    lacks, divided by the density at the base. Where the surface of the model is there
    already, the column is in Airy balance. Where it is not, stresses in the plate
    carry the difference.
    """
    lacks = np.trapezoid(fields["rho_ref"] - fields["density"], fields["depth_km"], axis=0)
    lacks -= fields["density"][0] * fields["topography_km"]      # the rock above the top of the box
    return fields["topography_km"] + lacks / fields["density"][-1]


def state(m, nx, ny):
    """The fields of the model on a regular grid, and how high each column would float."""
    rho_ref = m["rho_ref"]
    if isinstance(rho_ref, float):            # rigid base: a single number
        rho_ref = Constant(rho_ref)
    out = R.sample(m, nx, ny, extra={"rho_ref": rho_ref, "pressure": m["p"] * R.STRESS})
    out["isostatic_km"] = floating_height(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark",
                    choices=["relaxation", "slab-drop", "still-column"],
                    help="run one of the benchmarks and stop: the two "
                         "boundaries, or a column in which nothing moves, "
                         "for the energy equation with melting")
    ap.add_argument("--nx", type=int, default=48, help="cells across the box")
    ap.add_argument("--ny", type=int, default=24, help="cells from top to bottom")
    ap.add_argument("--steps", type=int, default=40, help="number of timesteps")
    ap.add_argument("--out", default="orogen.npz",
                    help="where the fields go, sampled on a regular grid")
    ap.add_argument("--history", default=None,
                    help="write the per-step record to this JSON file")
    ap.add_argument("--mode", choices=["shortening", "extension", "static"],
                    default="shortening",
                    help="drive the walls together, apart, or not at all")
    ap.add_argument("--base", choices=["open", "rigid"], default="open",
                    help="open: the lithosphere floats (isostasy). rigid: the "
                         "floor of T13, on which nothing can sink")
    ap.add_argument("--fs-theta", type=float, default=1.0,
                    help="implicitness of the free-surface step. 1 is backward "
                         "Euler, which the open base needs; 0.5 is G-ADOPT's "
                         "default and is the more accurate on a rigid one")
    ap.add_argument("--width-km", type=float, default=200.0,
                    help="width of the box; its depth is 100 km. Keep nx/ny "
                         "equal to width/depth for square cells")
    ap.add_argument("--crust-km", type=float, default=35.0,
                    help="thickness of the crust, half of it upper crust")
    ap.add_argument("--moho-c", type=float, default=None,
                    help="temperature at the Moho, degC. Sets the geotherm, "
                         "the surface heat flow and the thickness of the "
                         "lithosphere together. Default: the base of the box "
                         "held at --t-base instead")
    ap.add_argument("--t-base", type=float, default=1613.0,
                    help="temperature at the base of the box, K")
    ap.add_argument("--rate-cm-yr", type=float, default=0.25,
                    help="half-rate on each wall, cm/yr")
    ap.add_argument("--dt-max", type=float, default=4e-3,
                    help="longest timestep, in units of depth over wall velocity: "
                         "at the default rate 0.004 is 0.16 Myr")
    ap.add_argument("--seed-mode", choices=["centre", "random"], default="centre",
                    help="centre: one weak patch in the middle. random: weakness "
                         "spread at random through the whole crust")
    ap.add_argument("--seed-km", type=float, default=10.0,
                    help="half-width of the patch, km")
    ap.add_argument("--seed-amp", type=float, default=1.0,
                    help="upper bound of the random initial plastic strain")
    ap.add_argument("--seed-scale-km", type=float, default=5.0,
                    help="distance over which the random seed varies, km")
    ap.add_argument("--rng", type=int, default=0,
                    help="which random seed: another number, another realisation")
    ap.add_argument("--weakest", type=float, default=0.25,
                    help="fraction of friction and cohesion left after a "
                         "plastic strain of 1.5; 1 switches strain weakening off")
    ap.add_argument("--damper", type=float, default=3e21,
                    help="viscosity of the plastic damper, Pa s; it sets the "
                         "width of shear zones (see the rift driver)")
    ap.add_argument("--pressure-scale-km", type=float, default=3.0,
                    help="length over which the pressure in the friction law is "
                         "averaged, km; 0 takes the pressure of the solve as it is")
    ap.add_argument("--no-thermal", action="store_true",
                    help="hold the geotherm fixed instead of solving for it")
    ap.add_argument("--max-iters", type=int, default=40,
                    help="most iterations for the flow in one step; the first "
                         "step gets four times as many")
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="the iteration for the flow stops when one more solve "
                         "changes the velocity by less than this fraction, and the "
                         "pressure by less than ten times this fraction")
    ap.add_argument("--ls-tol", type=float, default=0.05,
                    help="how far a level set may stray outside [0, 1] before the "
                         "run is abandoned")
    ap.add_argument("--no-strict", action="store_true",
                    help="report a level set outside its range but keep going")
    ap.add_argument("--eta0-km", type=float, default=2.0,
                    help="slab-drop: thickness of the slab")
    ap.add_argument("--time-myr", type=float, default=None,
                    help="stop at this model time; --steps is then the most "
                         "steps that will be taken")
    ap.add_argument("--dt-first", type=float, default=None,
                    help="timestep of the first step, in the driver's units. "
                         "With --dt-growth, for a model that starts out of "
                         "balance: a short first step that lengthens as the "
                         "flow dies down")
    ap.add_argument("--dt-growth", type=float, default=None,
                    help="largest factor by which the timestep may grow from "
                         "one step to the next (1.3 is thirty percent)")
    ap.add_argument("--keep", type=int, nargs="*", default=[],
                    help="keep the fields after these steps as well; they are "
                         "saved with the last ones, as step12_strain and so on")
    ap.add_argument("--snapshots", type=int, default=0,
                    help="keep the surface profile every this many steps, in "
                         "the --history file")
    ap.add_argument("--heat-production", type=float, nargs=2, default=None,
                    metavar=("UPPER", "LOWER"),
                    help="radiogenic heat production of the two crustal "
                         "layers, W/m3")
    ap.add_argument("--mu-min", type=float, default=1e20,
                    help="lower limit on viscosity, Pa s")
    ap.add_argument("--mu-max", type=float, default=1e26,
                    help="upper limit on viscosity, Pa s")
    ap.add_argument("--melt", choices=["ramp", "log-ramp"], default=None,
                    help="let the crust melt (geodynkit.melting.CRUST). ramp: "
                         "viscosity falls linearly with melt fraction between "
                         "0.15 and 0.30, the published rule; log-ramp: the "
                         "same factor spread evenly in log-viscosity")
    ap.add_argument("--melt-feedbacks", nargs="*",
                    default=["viscosity", "density", "latent"],
                    choices=["viscosity", "density", "latent"],
                    help="which effects of melt act; none listed means melt "
                         "fraction is computed and nothing responds to it")
    ap.add_argument("--plateau-km", type=float, default=None,
                    help="start with thickened crust from the left wall to "
                         "here")
    ap.add_argument("--plateau-ramp-km", type=float, default=60.0,
                    help="width of the ramp between plateau and foreland")
    ap.add_argument("--plateau-factor", type=float, default=2.0,
                    help="how many times thicker the plateau's crust is")
    ap.add_argument("--plateau-geotherm", default=None,
                    help="text file of depth below the plateau's surface (km) "
                         "and temperature (K), e.g. from "
                         "geodynkit.column.incubate")
    ap.add_argument("--fill-to-km", type=float, default=None,
                    help="after every step, fill whatever lies below this height with "
                         "sediment, which is rock of the upper crust")
    ap.add_argument("--save-state", default=None,
                    help="keep the state in which the run ends in this file")
    ap.add_argument("--start", default=None,
                    help="go on from the state that another run, with the same mesh "
                         "and the same crust, has kept in this file")
    ap.add_argument("--wait-myr", type=float, default=0.0,
                    help="with --start: conduct heat for this long before the walls move")
    ap.add_argument("--heal", action="store_true",
                    help="with --start: make broken rock as good as new before the walls move")
    args = ap.parse_args()
    if (args.wait_myr or args.heal) and not args.start:
        raise SystemExit("--wait-myr and --heal need a state to --start from")

    R.set_rate(args.rate_cm_yr)               # before anything reads the scales

    if args.benchmark == "relaxation":
        R.say("RESULT " + json.dumps(relaxation(theta=args.fs_theta)))
        return
    if args.benchmark == "slab-drop":
        R.say("RESULT " + json.dumps(slab_drop(
            eta0_km=args.eta0_km, theta=args.fs_theta, crust_km=args.crust_km)))
        return
    if args.benchmark == "still-column":
        table = np.loadtxt(args.plateau_geotherm)
        r = still_column((table[:, 0], table[:, 1]), crust_km=args.crust_km,
                         heat_production=args.heat_production,
                         time_myr=args.time_myr, ny=args.ny,
                         latent="latent" in args.melt_feedbacks,
                         dt_max=args.dt_max)
        arrays = {k: v for k, v in r.items() if isinstance(v, np.ndarray)}
        if COMM_WORLD.rank == 0:
            np.savez(args.out, **arrays)
        R.say("RESULT " + json.dumps({k: v for k, v in r.items()
                                      if k not in arrays} | dict(output=args.out)))
        return

    m = R.build(args.nx, args.ny, aspect=args.width_km * 1e3 / R.H,
                seed_halfwidth_km=args.seed_km,
                crust_km=args.crust_km, t_base=args.t_base, moho_c=args.moho_c,
                seed_mode=args.seed_mode, seed_amp=args.seed_amp,
                seed_scale_km=args.seed_scale_km, rng=args.rng,
                weakest=args.weakest, damper=args.damper,
                pressure_scale_km=args.pressure_scale_km,
                dt_max=args.dt_max, mode=args.mode, free_surface=True,
                thermal=not args.no_thermal, base=args.base,
                fs_theta=args.fs_theta,
                heat_production=args.heat_production,
                melt=args.melt, melt_feedbacks=tuple(args.melt_feedbacks),
                mu_window=(args.mu_min, args.mu_max))
    m.update(max_iters=args.max_iters, tol=args.tol)
    layering = R.check_layering(m)
    if not all(v["ok"] for v in layering.values()):
        raise SystemExit(f"layer ordering wrong: {layering}")

    start = {}
    if args.plateau_km is not None:
        if args.plateau_geotherm is None:
            raise SystemExit("--plateau-km needs --plateau-geotherm")
        table = np.loadtxt(args.plateau_geotherm)
        x0, floating = plateau(m, args.nx, args.ny, args.plateau_km,
                               args.plateau_ramp_km, args.plateau_factor,
                               (table[:, 0], table[:, 1]))
        m["strain_initial"].assign(m["strain"])
        first = R.sample(m, args.nx, args.ny)
        start = {f"start_{k}": first[k] for k in
                 ("temperature", "density", "melt", "topography_km", "moho_km", "upper_km")
                 if k in first}
    if args.start:
        take_over(m, args.start)
        if args.wait_myr:
            rest(m, args.wait_myr)
        if args.heal:
            m["strain"].assign(0.0)
        m["strain_initial"].assign(m["strain"])
        first = state(m, args.nx, args.ny)
        start = {f"start_{k}": first[k] for k in
                 ("temperature", "density", "strain", "topography_km", "moho_km", "upper_km")}
    if args.dt_first is not None:
        m["dt"].assign(min(args.dt_first, args.dt_max))
    m.update(_keep=args.keep, _kept={}, _cells=(args.nx, args.ny), _fill_to_km=args.fill_to_km)
    if args.snapshots:
        m["_snapshot_every"] = args.snapshots
        m["_top_x_km"] = surface_x_km(m)[surface_nodes(m)]

    failure = None
    t0 = time.perf_counter()
    try:
        until = (None if args.time_myr is None
                 else args.time_myr * 1e6 * R.YEAR / R.T_SCALE)
        hist, secs = R.run(m, args.steps, ls_tol=args.ls_tol,
                           strict=not args.no_strict,
                           each_step=record_topography, until=until,
                           growth=args.dt_growth)
    except (R.AdvectionBroke, R.MaterialNotConserved, R.FlowDiverged) as exc:
        failure = f"{type(exc).__name__}: {exc}"
        hist, secs = m.setdefault("_hist", []), time.perf_counter() - t0
        R.say(f"\nRUN STOPPED: {failure}\nSaving the state it stopped in.")

    if args.save_state:
        save_state(m, args.save_state)
    out = state(m, args.nx, args.ny)
    moho, isostatic = out["moho_km"], out["isostatic_km"]
    out.update(start)
    out.update(m["_kept"])
    first = m["mesh"].comm.rank == 0             # one process does the writing
    if first:
        np.savez(args.out, **out)
    if args.history and first:
        with open(args.history, "w", encoding="utf-8") as fh:
            json.dump(dict(steps=hist, snapshots=m.get("_snapshots", [])),
                      fh, indent=1)

    topo = out["topography_km"]
    ls_range = R.level_set_range(m)
    excursion = max(max(-lo for lo, _ in ls_range),
                    max(hi - 1.0 for _, hi in ls_range), 0.0)
    done = len(hist)
    R.say("RESULT " + json.dumps(dict(
        failure=failure, steps_completed=done, steps_requested=args.steps,
        mode=args.mode, base=args.base, fs_theta=args.fs_theta,
        nx=args.nx, ny=args.ny, width_km=args.width_km,
        crust_km=args.crust_km, moho_c=args.moho_c,
        rate_cm_yr=R.RATE_CM_YR, dt_max=args.dt_max,
        shortening_percent=round(
            {"shortening": 200.0, "extension": -200.0, "static": 0.0}[args.mode]
            * m.get("time", 0.0) / m["aspect"], 2),
        time_myr=round(model_time_myr(m), 4), start=args.start,
        wait_myr=args.wait_myr, healed=args.heal,
        melt=args.melt, melt_feedbacks=list(args.melt_feedbacks),
        mu_min=args.mu_min,
        melt_max=(round(float(out["melt"].max()), 4) if "melt" in out else None),
        u_max_cm_yr=(hist[-1].get("u_max_cm_yr") if hist else None),
        surface_heat_flow=round(float(m["heat_flow"]), 5),
        lithosphere_km=(None if m["lithosphere_km"] is None
                        else round(float(m["lithosphere_km"]), 1)),
        topography_km=[round(float(topo.min()), 3), round(float(topo.max()), 3)],
        topography_mean_km=round(float(np.trapezoid(topo, out["x_km"])
                                       / np.ptp(out["x_km"])), 4),
        isostatic_mean_km=round(float(np.trapezoid(isostatic, out["x_km"])
                                      / np.ptp(out["x_km"])), 4),
        moho_km=[round(float(moho.min()), 2), round(float(moho.max()), 2)],
        root_km=round(float(moho.max() - args.crust_km), 2),
        half_width_km=hist[-1]["half_width_km"] if hist else None,
        strain_max_final=round(hist[-1]["strain_max"], 3) if hist else None,
        level_set_excursion=round(excursion, 5),
        iterations_per_step=(round(float(np.mean([h["iterations"] for h in hist])), 1)
                             if hist else None),
        steps_not_converged=sum(not h["converged"] for h in hist),
        seconds=round(secs, 1), output=args.out,
    )))


if __name__ == "__main__":
    main()
