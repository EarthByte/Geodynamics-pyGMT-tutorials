#!/usr/bin/env python3
"""
A lithosphere that stretches, yields and weakens: the model behind T10 to T19.

Three materials (upper crust, lower crust and mantle lithosphere) are carried
through a visco-plastic flow by two level sets. Rock that yields accumulates
plastic strain, and plastic strain lowers its yield stress. That feedback is
what turns even stretching into a rift, and it takes time to act, so it cannot
be seen in a single solution of the kind T09 computes:

    yielding -> plastic strain -> weaker rock -> more yielding

Each timestep solves for the flow and then moves everything the flow carries:

1. the Stokes equations, with a viscosity that depends on the strain rate and
   the pressure, iterated until the velocity stops changing (`solve_stokes`);
2. the two level sets, advected and then reinitialised to keep the interfaces
   between the layers equally sharp;
3. the plastic strain, advected with the plastic strain rate as its source;
4. with ``--thermal``, the temperature, advected, conducted and heated from
   within.

``--free-surface`` lets the top of the box move and brings buoyancy with it.
`gadopt_orogen_case.py` adds the two things the orogens of Part 5 need: a base
on which the lithosphere floats, and partial melting of the crust.

The layers, their flow laws and the weakening rule come from
`geodynkit.lithosphere`; see that module for their sources. Equations are
non-dimensional in the convention of Spiegelman et al. (2016): lengths are
scaled by the depth H of the box, velocities by the velocity U0 of its walls
and viscosities by a reference mu0, so stresses are scaled by mu0 U0 / H.

    python3 tools/gadopt_rift_case.py --steps 36 --nx 64 --ny 32

A run checks itself
-------------------
A level set holds the volume fraction of the rock above an interface, so its
values lie between 0 and 1, and the density and strength of a cell are blended
from those of the layers with it as the weight. Outside that range the blend
describes a rock that does not exist. The range is measured after every step,
and a run that leaves it by more than ``--ls-tol`` stops there with its fields
saved (`AdvectionBroke`).

The record of each step (``--history``) holds the number of iterations the flow
took and the residual it stopped at, the range of the level sets, the change in
the volume of each material, the Courant number and the plastic strain.

What a level top does to a long run
-----------------------------------
Without ``--free-surface`` the top of the box is a level that rock can cross,
and the base is closed. The walls carry rock out through both sides, so as much
has to come in through the top, at the speed of the walls, as if every basin
were filled the moment it opened. After a time t (in units of H / U0) a layer
t H thick is rock from above: 7 km at t = 0.07. A longer run needs the free
surface, under which the box subsides instead.
"""

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

# PETSc reads `sys.argv` when it is imported and complains about flags it does
# not know, so ours are hidden from it meanwhile. G-ADOPT announces every solve
# at its default log level, which would bury the one line per step this driver
# prints.
_ARGV = sys.argv[:]
sys.argv = sys.argv[:1]
os.environ.setdefault("GADOPT_LOGLEVEL", "WARNING")
from gadopt import *  # noqa: E402
from firedrake.petsc import PETSc  # noqa: E402
from mpi4py import MPI  # noqa: E402
from pyop2 import op2  # noqa: E402
sys.argv = _ARGV

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from geodynkit import lithosphere as LI  # noqa: E402
from geodynkit import melting as ME  # noqa: E402

# --- scales -------------------------------------------------------------
H = 100e3                       # domain depth, m
YEAR = 86400 * 365.25
MU0 = 1e22                      # reference viscosity, Pa s
RATE_CM_YR = 0.25               # half-rate on each wall; the cookbook value
U0 = RATE_CM_YR * 1e-2 / YEAR
STRESS = MU0 * U0 / H           # stress scale, Pa
SR = U0 / H                     # strain-rate scale, 1/s
T_SCALE = H / U0                # time scale, s


# --- for runs on several processes ---------------------------------------
# Each process holds a part of the mesh, so anything measured on the unknowns
# has to be put together from all of them.
def largest(values, comm):
    """The largest of ``values`` over all processes."""
    values = np.asarray(values, float)
    here = float(values.max()) if values.size else -np.inf
    return comm.allreduce(here, MPI.MAX)


def smallest(values, comm):
    """The smallest of ``values`` over all processes."""
    return -largest(-np.asarray(values, float), comm)


def say(text):
    """Print once, whatever the number of processes."""
    PETSc.Sys.Print(text, flush=True)


def set_rate(cm_per_year):
    """Change the extension rate, and every scale that depends on it.

    U0 is the velocity scale, so it is not a free knob -- it sets the stress
    scale, the strain-rate scale, the time scale, the buoyancy group and the
    Peclet number all at once, and every one of those changes for a physical
    reason:

      * `STRESS = mu0 U0 / H` rises, so the non-dimensional yield stress
        `sigma_y / STRESS` FALLS: faster extension yields more easily.
      * `SR = U0 / H` rises, so the dimensional strain rate in the creep law
        rises and the dislocation-creep viscosity falls with it (n ~ 3-4).
      * `kappa / (U0 H)` falls, so the Peclet number rises: less time for
        conduction to erase the thermal anomaly that advection creates.
      * `g H^2 / (mu0 U0)` falls, so buoyancy matters less relative to the
        driving stress.

    The first two favour localisation, the third thermal weakening, and the
    fourth makes the free surface matter less. They need not agree, which is
    what makes the rate worth experimenting with.

    `build()` reads the scales when it is called, so set the rate first.
    """
    global RATE_CM_YR, U0, STRESS, SR, T_SCALE
    RATE_CM_YR = float(cm_per_year)
    U0 = RATE_CM_YR * 1e-2 / YEAR
    STRESS = MU0 * U0 / H
    SR = U0 / H
    T_SCALE = H / U0


class MeltingEnergy(BoussinesqApproximation):
    """The Boussinesq energy equation for rock that melts as it heats.

    Melting takes up heat without raising temperature. Per unit mass the heat
    needed to warm partially molten rock by dT is (cp + L dM/dT) dT, so the
    left-hand side of the energy equation is scaled by

        rhocp = 1 + (L / cp) dM/dT

    and G-ADOPT applies that factor to the time derivative and to advection
    alike, which is what an effective heat capacity requires. Melt fraction
    also depends on pressure, so rock that moves vertically at constant
    temperature melts or freezes too; that heat is the second term here,

        source = heating - (L / cp) (dM/dP) DP/Dt,    DP/Dt = -rho g u_y

    The two coefficients are handed in already evaluated on a temperature
    field from the previous step, so the energy solve stays linear.
    """

    def __init__(self, *args, heat_capacity_ratio=1.0, depth_term=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._heat_capacity_ratio = heat_capacity_ratio
        self._depth_term = depth_term

    def rhocp(self):
        return self._heat_capacity_ratio

    def energy_source(self, u):
        return super().energy_source(u) + self._depth_term * u[1]


class Energy(EnergySolver):
    """G-ADOPT's energy solver, with upwinding that knows about conduction.

    Upwinding adds a diffusivity along the flow. What is needed is

        nu = |u| h / 2 (coth Pe - 1 / Pe),    Pe = |u| h / (2 kappa),

    next to nothing where conduction smooths the temperature by itself. G-ADOPT
    works nu out before it has asked for kappa, and with zero in its place gets
    |u| h / 2 everywhere: twice the diffusivity of the rock at Pe = 1, where a
    third on top is enough. Rock that melts as it warms carries rhocp times as
    much heat along, which counts as that much more velocity.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, eq_attrs={}, **kwargs)    # the default is shared by all solvers

    def set_su_nubar(self):
        if self.su_advection:
            carried = self.approximation.rhocp()
            self.eq_attrs["diffusivity"] = self.approximation.kappa() / carried
            super().set_su_nubar()
            self.eq_attrs["su_nubar"] = carried * self.eq_attrs["su_nubar"]


class LevelSet(LevelSetSolver):
    """G-ADOPT's level-set solver, with one matrix kept instead of rebuilt.

    Reinitialisation needs the gradient of the level set before each of its
    steps, and finds it by projection onto continuous functions. The matrix of
    that projection depends on the mesh alone, so it is factorised once.
    """

    def set_gradient_solver(self):
        super().set_gradient_solver()
        space = self.solution_grad.function_space()
        v, g = TestFunction(space), TrialFunction(space)
        normal = FacetNormal(self.mesh)
        self.gradient_solver = LinearVariationalSolver(LinearVariationalProblem(
            inner(v, g) * dx,
            -self.solution * div(v) * dx + self.solution * dot(v, normal) * ds,
            self.solution_grad, constant_jacobian=True))


def averaging(pressure, scale, mean, keep):
    """A solver that puts the average of ``pressure`` over a length into ``mean``.

    It solves mean - scale^2 lap(mean) = pressure, whose answer is a weighted
    average with weights that fall off as exp(-distance / scale). On the boundaries
    ``keep``, the top and the base, the pressure stays as it is. A pressure that is
    linear in depth then comes out as it went in, all the way to the surface. The
    side walls are mirrors, for the average as for the flow.
    """
    space = mean.function_space()
    a, test = TrialFunction(space), TestFunction(space)
    return LinearVariationalSolver(LinearVariationalProblem(
        (a * test + scale**2 * inner(grad(a), grad(test))) * dx, pressure * test * dx,
        mean, bcs=DirichletBC(space, pressure, keep), constant_jacobian=True))


class LaggedSolve:
    """A solver whose coefficients are frozen copies of fields it changes.

    ``pairs`` lists (copy, field); every copy is refreshed from its field
    immediately before each solve.
    """

    def __init__(self, solver, pairs):
        self.solver, self.pairs = solver, pairs

    def solve(self):
        for copy, field in self.pairs:
            copy.assign(field)
        self.solver.solve()


def free_surface_bc(buoy, rho_ref):
    """The boundary-condition entry for a free surface loaded by rock.

    Topography of height eta presses on the model with rho_surface * g * eta,
    the weight of the rock above the reference level. G-ADOPT assembles that
    load from two pieces (`free_surface_terms` in its approximations module):

        RaFS * delta_rho_fs * eta   +   RaB * delta_rho * eta

    The second is the interior buoyancy evaluated at the boundary, which the
    drivers here write as (rho - rho_ref). So ``delta_rho_fs`` has to be the
    REFERENCE density, and the two then sum to the density of whatever rock is
    at the surface: rho_ref + (rho - rho_ref) = rho. `relaxation()` in
    gadopt_orogen_case.py measures that sum from the decay time of a cosine
    load, and tests/test_drivers.py from the assembled surface term.
    """
    return {"free_surface": {"RaFS": buoy, "delta_rho_fs": rho_ref}}


def noise(x_km, depth_km, width_km, height_km, scale_km, rng=0):
    """Random numbers between 0 and 1 that vary smoothly over ``scale_km``.

    Independent values sit at the corners of a square lattice of that spacing
    and are joined by smooth interpolation. The lattice belongs to the box and
    not to the mesh, so models of different resolution start from the same field;
    another ``rng`` gives another one.
    """
    shape = [int(np.ceil(size / scale_km)) + 2 for size in (height_km, width_km)]
    corner = np.random.default_rng(rng).uniform(size=shape)
    row, col = (np.asarray(v, float) / scale_km for v in (depth_km, x_km))
    j, i = (np.clip(np.floor(v).astype(int), 0, n - 2)
            for v, n in zip((row, col), shape))
    t, u = (f * f * (3.0 - 2.0 * f) for f in (row - j, col - i))
    return ((1 - t) * ((1 - u) * corner[j, i] + u * corner[j, i + 1])
            + t * ((1 - u) * corner[j + 1, i] + u * corner[j + 1, i + 1]))


def build(nx, ny, aspect=2.0, mode="extension", dt_max=2e-3,
          crust_km=40.0, t_base=1613.0, heat_flow=None, moho_c=None,
          geotherm=None, heat_production=None, thermal=False,
          damper=3e21, weakest=0.25, pressure_scale_km=3.0,
          mu_window=(1e20, 1e26),
          seed_mode="centre", seed_halfwidth_km=25.0, seed_amp=1.0,
          seed_scale_km=5.0, rng=0,
          free_surface=False, base="rigid", fs_theta=None, fs_bug="none",
          melt=None, melt_feedbacks=("viscosity", "density", "latent"),
          cluster_x=0.0, cluster_y=0.0, reini_steps=12, reini_factor=0.5):
    """Assemble mesh, fields, rheology and solvers. Returns a dict of handles.

    The geotherm is set by ``t_base`` unless ``heat_flow`` (W/m2 at the
    surface) is given, in which case that is used and the basal temperature
    follows from it; or by ``moho_c``, the temperature at the Moho in degC,
    which then decides the surface heat flow and the thickness of the
    lithosphere together (`lithosphere.plate_geotherm`).

    ``free_surface`` lets the top move, and gives rock its weight. ``base`` is
    what the bottom of the box does: ``"rigid"`` holds it in place, with no flow
    across it, and ``"open"`` lets the lithosphere float (see ISOSTASY below).
    ``fs_theta`` is the implicitness of the free-surface time step.

    ``mode`` is the sign of the wall velocity: ``"extension"``, ``"shortening"``
    or ``"static"`` for walls that do not move.

    ``geotherm``, a pair of arrays ``(depth_km, T_kelvin)``, replaces the
    analytic initial temperature with one of your own -- a column that has
    been thickened and left to heat, say. ``heat_production``, a pair
    ``(upper crust, lower crust)`` in W/m3, replaces the column's own values
    before the geotherm is worked out.

    ``melt`` switches on partial melting of the crust (`geodynkit.melting`):
    ``"ramp"`` or ``"log-ramp"`` names how melt fraction lowers the viscosity,
    and ``melt_feedbacks`` says which of the three effects of melt act --
    on ``"viscosity"``, on ``"density"``, and the ``"latent"`` heat in the energy
    equation. ``mu_window`` is the range, in Pa s, the viscosity is kept within.

    ``weakest`` is the fraction of its friction and cohesion that rock keeps
    once its plastic strain has passed 1.5; with 1 there is no weakening.
    ``pressure_scale_km`` is the length over which the pressure in the friction
    law is averaged (see THE PRESSURE THAT FRICTION FEELS); 0 takes it as it is.
    """
    if base not in ("rigid", "open"):
        raise ValueError(f"base must be 'rigid' or 'open', not {base!r}")
    if base == "open" and not free_surface:
        raise ValueError("an open base needs the free surface: without it rock "
                         "has no weight, and nothing holds the column in place")
    mesh = RectangleMesh(nx, ny, aspect, 1.0, quadrilateral=True)

    # MESH GRADING. The rift opens at the seed and the crust necks there, so the
    # place that needs resolution is known in advance and the mesh can be made
    # finer towards it: `cluster_x` towards the axis, `cluster_y` towards the
    # surface. The map
    #
    #     s' = arctanh(s * tanh(b)) / b        s in [-1, 1]
    #
    # has a bounded derivative everywhere, so no cell collapses. At b = 1 the
    # widest cell is 2.4 times the narrowest, and the narrowest 0.76 of a cell
    # of the uniform mesh; b = 0 is the identity.
    def cluster(t, b):
        """Map [-1, 1] to itself, concentrating points near 0. b = 0 is uniform."""
        if b <= 0:
            return t
        return np.arctanh(np.clip(t, -1.0, 1.0) * np.tanh(b)) / b

    if cluster_x > 0 or cluster_y > 0:
        xy = mesh.coordinates.dat.data
        c = aspect / 2.0
        xy[:, 0] = c + c * cluster((xy[:, 0] - c) / c, cluster_x)
        # Vertical: one-sided, concentrating rows towards the surface at y = 1,
        # which is where the crust and every brittle-ductile transition are.
        if cluster_y > 0:
            d = np.clip(1.0 - xy[:, 1], 0.0, 1.0)
            xy[:, 1] = 1.0 - np.arctanh(d * np.tanh(cluster_y)) / cluster_y

    mesh.cartesian = True
    boundary = get_boundary_ids(mesh)

    V = VectorFunctionSpace(mesh, "CG", 2)
    W = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)          # plastic strain
    # Level sets are discontinuous between cells, so that their advection is
    # upwinded; in a continuous space it rings at the interfaces.
    K = FunctionSpace(mesh, "DQ", 2)
    # A free surface adds one scalar unknown, the surface displacement eta. It is
    # solved for together with velocity and pressure, because a surface that is
    # moved after the flow has been found is stable only for timesteps far
    # shorter than the ones used here.
    Z = MixedFunctionSpace([V, W, W] if free_surface else [V, W])

    z = Function(Z)
    u_, p_ = split(z)[:2]
    z.subfunctions[0].rename("Velocity")
    z.subfunctions[1].rename("Pressure")
    u_fn = z.subfunctions[0]

    X = SpatialCoordinate(mesh)
    depth_nd = 1.0 - X[1]                     # 0 at surface, 1 at base

    # ---- three materials from two level sets ---------------------------
    # psi_uc: 1 above the upper/lower-crust interface (20 km depth)
    # psi_lc: 1 above the crust/mantle interface       (40 km depth)
    # The base of the column is held at the temperature of the mantle adiabat
    # and the surface heat flow follows from it. A set of models that differ in
    # crustal thickness then shares one mantle; with the heat flow prescribed
    # instead, each would have a mantle of its own.
    column = LI.scaled_column(crust_km)
    if heat_production is not None:
        # (`replace` alone is UFL's here, after `from gadopt import *`.)
        column = (
            dataclasses.replace(column[0], heat_production=heat_production[0]),
            dataclasses.replace(column[1], heat_production=heat_production[1]),
            column[2])
    if heat_flow is None:
        heat_flow = LI.heat_flow_for_base_temperature(t_base, column)
    y_uc = 1.0 - (crust_km / 2.0) * 1e3 / H
    y_lc = 1.0 - crust_km * 1e3 / H

    psi_uc, psi_lc = Function(K, name="psi_uc"), Function(K, name="psi_lc")
    epsilon = interface_thickness(K, min_cell_edge_length=True)
    assign_level_set_values(psi_uc, epsilon, X[1] - y_uc)
    assign_level_set_values(psi_lc, epsilon, X[1] - y_lc)

    # THE ORDER OF THE LISTS MATTERS. `material_field` works from the end of both
    # lists, and the last level set takes the last value where it is 1. So they
    # run from the deepest interface to the shallowest. In the other order the
    # upper crust fills everything above the Moho and the lower crust vanishes,
    # in a model that runs without complaint; `check_layering` tests for it.
    layers = [column[2], column[1], column[0]]   # deepest first
    ls = [psi_lc, psi_uc]           # deepest interface first

    def mat(attr, how="arithmetic"):
        return material_field(ls, [getattr(l, attr) for l in layers], interface=how)

    rho = mat("density")
    rho_ref_buoy = float(LI.MANTLE_LITHOSPHERE.density)   # Boussinesq reference

    # ISOSTASY, as a choice of reference state.
    #
    # Buoyancy enters as (rho - rho_ref) g, and whatever rho_ref is, the
    # pressure the solver returns is the pressure in excess of the reference
    # column's weight. With a rigid base the choice is cosmetic: the base
    # supplies whatever reaction is needed, so a constant will do.
    #
    # With an OPEN base it is the whole physics. A boundary with no condition on
    # it is stress-free in G-ADOPT, and stress-free in the perturbation pressure
    # means: the pressure at the bottom of the box is always that of the
    # reference column. Take the reference to be the layered column the model
    # starts from, and the statement becomes Airy's -- every column of the
    # deformed model weighs what the undeformed one did, the difference being
    # made up by mantle crossing the base. Thicken the crust and it sinks until
    # its root displaces enough mantle to carry the mountain.
    #
    # The reference profile is built from copies of the initial level sets that
    # are never advected, so it starts out equal to the density field itself and
    # the model begins in equilibrium to round-off.
    if base == "open":
        ls_ref = [Function(K, name="psi_lc_ref").assign(psi_lc),
                  Function(K, name="psi_uc_ref").assign(psi_uc)]
        rho_ref = material_field(ls_ref, [l.density for l in layers],
                                 interface="arithmetic")
        # THE TIME STEP OF A FLOATING COLUMN.
        #
        # The surface is advanced implicitly, inside the Stokes solve; the
        # interfaces below it are advected explicitly, after it. For the one
        # motion that nothing resists -- the whole column rising or sinking --
        # that split has an amplification factor that can be written down. With
        # a = (rho_m - rho_c) / rho_c and the surface weighted theta towards the
        # new time level, a surface height eta relaxes as
        #
        #     eta_new - eta_eq = -(a + 1 - theta) / theta * (eta_old - eta_eq)
        #
        # so the scheme is stable only for theta > (1 + a) / 2 = rho_m / (2 rho_c),
        # which is 0.61 here. G-ADOPT's default of 0.5 (Crank-Nicolson) is on
        # the wrong side of that and blows up within four steps; backward Euler
        # (theta = 1) converges, alternating, at a rate of a = 0.22 per step.
        theta_min = 0.5 * layers[0].density / layers[2].density
        fs_theta = 1.0 if fs_theta is None else fs_theta
        if fs_theta <= theta_min:
            raise ValueError(
                f"fs_theta = {fs_theta} is unstable on an open base: the "
                f"surface must be weighted more than {theta_min:.2f} towards "
                "the new time level (see THE TIME STEP OF A FLOATING COLUMN)")
    else:
        rho_ref = rho_ref_buoy
    coh = mat("cohesion")
    fric = mat("friction_deg")

    # ---- geotherm ------------------------------------------------------
    # The model starts from the steady conductive profile. Without `thermal` it
    # keeps that profile for the whole run; with it, temperature is advected
    # and conducted, and the crust produces heat.
    zc = np.linspace(0.0, H / 1e3, 400)
    lithosphere_km = None
    if moho_c is not None:
        Tc, plate = LI.plate_geotherm(zc, moho_c + 273.15, column)
        heat_flow = plate["surface_heat_flow"]
        lithosphere_km = plate["lithosphere_km"]
    else:
        Tc = np.atleast_1d(LI.geotherm(zc, column=column,
                                       surface_heat_flow=heat_flow))
    if geotherm is not None:
        Tc = np.interp(zc, np.asarray(geotherm[0], float),
                       np.asarray(geotherm[1], float))
    Tfield = Function(Q, name="Temperature")
    Tfield.interpolate(Constant(0.0))
    Tfield.dat.data[:] = np.interp(
        (1.0 - Function(Q).interpolate(X[1]).dat.data_ro) * H / 1e3, zc, Tc)
    T_surface, T_base = float(Tc[0]), float(Tc[-1])
    # The temperature held at the top of the mesh. A field, not a number, so
    # that a model whose surface is not at one temperature can say so.
    T_top = Function(Q, name="SurfaceTemperature").assign(T_surface)

    # THERMAL SCALING.
    #
    # Temperature stays in kelvin; only length, velocity and time are scaled.
    # The energy equation
    #     dT/dt + u.grad T = kappa lap T + A / (rho cp)
    # then non-dimensionalises with lengths H and velocity U0 to give a
    # diffusivity kappa * / (U0 H) -- an inverse Peclet number -- and a source
    # (A / (rho cp)) * (H / U0), in kelvin per unit non-dimensional time.
    #
    #   kappa = k / (rho cp) = 2.5 / (3300 * 1000) = 7.6e-7 m2/s
    #   kappa' = 7.6e-7 / (7.92e-11 * 1e5) = 0.096,  so Pe = 10.4
    #
    # Advection is ten times faster than conduction across the depth of the box,
    # and conduction wins over short distances, so both matter.
    #
    # Conductivity and heat capacity are taken uniform (k = 2.5 W/m/K,
    # cp = 1000 J/kg/K, rho_ref); only the radiogenic production is layered,
    # since that is what actually differs between crust and mantle here.
    CP = 1000.0
    kappa_dim = 2.5 / (rho_ref_buoy * CP)
    KAPPA_ND = kappa_dim / (U0 * H)
    heat_nd = material_field(
        ls, [l.heat_production / (rho_ref_buoy * CP) * (H / U0) for l in layers],
        interface="arithmetic")

    # ---- plastic strain, advected with a source ------------------------
    strain = Function(Q, name="PlasticStrain")
    strain.interpolate(Constant(0.0))
    # Something has to break the symmetry, or every column of the box would
    # stretch alike. `noise` gives the same field on every mesh.
    #
    # `centre` puts a patch of plastic strain between 0.5 and 1.5, at or past the
    # onset of weakening, at the middle of the crust: the setting for asking how a
    # rift localises once it has a place to start, and the seed of ASPECT's
    # continental-extension cookbook in a narrower patch.
    #
    # `random` spreads noise between 0 and `seed_amp` through the whole crust, for
    # asking whether deformation gathers in one place at all, and where. It has to
    # reach past the onset of 0.5: with less, nothing has begun to weaken and
    # nothing localises.
    xc = Function(Q).interpolate(X[0]).dat.data_ro
    yc = Function(Q).interpolate(X[1]).dat.data_ro
    crust = yc > y_lc
    speckle = noise(xc * H / 1e3, (1.0 - yc) * H / 1e3, aspect * H / 1e3,
                    H / 1e3, seed_scale_km, rng)
    if seed_mode == "random":
        strain.dat.data[:] = np.where(crust, seed_amp * speckle, 0.0)
    else:
        patch = crust & (np.abs(xc - aspect / 2) < seed_halfwidth_km * 1e3 / H)
        strain.dat.data[:] = np.where(patch, 0.5 + speckle, 0.0)

    # ---- rheology ------------------------------------------------------
    # The viscosity depends on the flow it is part of, so it is written as a
    # function of a velocity and a pressure. The linear solve that `solve_stokes`
    # repeats takes it at the last iterate, in `z_lag`; plastic strain and output
    # take it at the solution.
    #
    # `switch` = 0 turns yielding off. The first solve of a run needs that: at
    # rest the strain rate is zero, and the plastic viscosity divides by it.
    switch = Constant(1.0)

    # PRESSURE. The Stokes solve returns the pressure in excess of a reference
    # state's, and the yield stress needs all of it, so the reference state's is
    # added back here. That is the weight of the layered column the model starts
    # from, with two exceptions to keep in mind:
    #
    # * without a free surface there is no buoyancy in the model and the solve
    #   knows nothing of weight; the layered column supplies all of it;
    # * with a free surface on a rigid base, buoyancy is (rho - rho_ref) g with
    #   one constant rho_ref, and the solve accounts for everything but
    #   rho_ref g z. Adding the layered column there would count the crust's
    #   deficit of mass twice.
    #
    # THE PRESSURE THAT FRICTION FEELS is the solve's, averaged over a few
    # kilometres.
    #
    # The pressure of a solution has ripples one cell long wherever the viscosity
    # jumps. Friction turns them into ripples of the yield stress, which are ripples
    # of the viscosity, and the next pressure is rippled again. In a warm plate this
    # dies out. In a cold, strong one it never does: the iteration stalls with
    # changes of one part in a thousand, at a flow that is a few percent off. What
    # presses the two sides of a shear zone together is the pressure of the zone as
    # a whole, so the average is taken over about the width of the narrowest shear
    # zones the damper allows. The answer is the same for lengths from 1 to 3 km;
    # from 2 km up the iteration settles.
    z_m = depth_nd * H
    d_uc, d_moho = 0.5 * crust_km * 1e3, crust_km * 1e3
    plith_layered = 9.81 / STRESS * (
        layers[2].density * min_value(z_m, d_uc)
        + layers[1].density * min_value(max_value(z_m - d_uc, 0.0),
                                        d_moho - d_uc)
        + layers[0].density * max_value(z_m - d_moho, 0.0))
    if free_surface and base == "rigid":
        plith = rho_ref_buoy * 9.81 * z_m / STRESS
    else:
        plith = plith_layered

    # PARTIAL MELTING of the crust, and its three feedbacks.
    #
    # Melt fraction is a function of temperature and pressure alone
    # (`geodynkit.melting`): zero at the solidus, rising along McKenzie &
    # Bickle's cubic towards the liquidus, capped where melt would in reality
    # be extracted. The pressure is the total one, as in the yield criterion:
    # the weight of the reference column plus what the Stokes solve returns,
    # which under a mountain includes the weight of the mountain. The solver's
    # part is taken from the previous step, so that the melt field stands
    # still while the flow is solved for; before the first solve it is zero.
    # Only crust melts: the mantle here is far below its own solidus, and the
    # crust's would be the wrong curve for it.
    #
    # Everything below is the same algebra as `MeltModel`, written in UFL so
    # that it is evaluated on the model's own temperature field.
    #
    # Across the Moho the level set blends crust into mantle over a cell or so,
    # and each feedback is blended the way the property it acts on already is:
    # the viscosity factor geometrically (factor ** crust fraction), density and
    # heat capacity arithmetically. Blending the melt fraction itself and then
    # applying the published ramp would not do, because that ramp gives nearly
    # all of its weakening in the last few percent of melt below the cap, and a
    # crust fraction of 0.95 would be enough to take most of it away.
    melt_fraction, melt_factor, rho_buoyant = None, 1.0, rho
    lagged_stokes = []       # (copy, field) pairs refreshed before each Stokes solve
    if melt is not None:
        if melt not in ("ramp", "log-ramp"):
            raise ValueError(f"melt must be 'ramp' or 'log-ramp', not {melt!r}")
        mm = ME.CRUST
        p_lag = Function(W, name="PressureLagged")
        lagged_stokes.append((p_lag, z.subfunctions[1]))
        P_static = (plith + p_lag) * STRESS                     # Pa
        T_sol = mm.solidus[0] + mm.solidus[1] * P_static + mm.solidus[2] * P_static**2
        T_liq = mm.liquidus[0] + mm.liquidus[1] * P_static + mm.liquidus[2] * P_static**2
        fertile = max_value(min_value(psi_lc, 1.0), 0.0)         # 1 in the crust

        def melting(T):
            """(melt fraction, 1 where it changes with T and P else 0, dM/dtheta)."""
            theta = max_value(min_value((T - T_sol) / (T_liq - T_sol), 1.0), 0.0)
            tp = theta - 0.5
            uncapped = 0.5 + tp + (tp**2 - 0.25) * (0.4256 + 2.988 * tp)
            slope = 1.0 + 2.0 * tp * (0.4256 + 2.988 * tp) + 2.988 * (tp**2 - 0.25)
            changing = (conditional(theta > 0.0, 1.0, 0.0)
                        * conditional(theta < 1.0, 1.0, 0.0)
                        * conditional(uncapped < mm.cap, 1.0, 0.0))
            return min_value(uncapped, mm.cap), changing, slope

        melt_crust = melting(Tfield)[0]              # of crust at this T and P
        melt_fraction = fertile * melt_crust         # of the rock that is here
        weak = max_value(min_value(
            (melt_crust - mm.weak_start) / (mm.weak_end - mm.weak_start),
            1.0), 0.0)
        if "viscosity" in melt_feedbacks:
            # "ramp" is linear in viscosity, the published rule; "log-ramp"
            # spreads the same three decades evenly over the same interval.
            log_factor = (ln(1.0 + (mm.weak_factor - 1.0) * weak) if melt == "ramp"
                          else weak * float(np.log(mm.weak_factor)))
            melt_factor = exp(fertile * log_factor)
        if "density" in melt_feedbacks:
            rho_buoyant = rho * (1.0 - mm.density_change * melt_fraction)

    # The linear weakening of Naliboff & Buiter (2015): friction and cohesion fall
    # to a quarter between plastic strains of 0.5 and 1.5. Strain is updated once
    # a step, after the flow, so it stands still while the flow is solved for.
    w = conditional(strain < 0.5, 1.0,
                    conditional(strain > 1.5, weakest,
                                1.0 + (weakest - 1.0) * (strain - 0.5)))

    def creep(lay, epsii):
        """`lithosphere.dislocation_creep_viscosity`, in UFL and model units.

        The activation volume multiplies the weight of the layered column. What
        the flow adds to the pressure is left out there: at the strongest depths
        it would change the enthalpy by one or two percent.
        """
        n, A = lay.stress_exponent, lay.prefactor
        enthalpy = (lay.activation_energy
                    + lay.activation_volume * plith_layered * STRESS)
        return (0.5 * A ** (-1.0 / n) * (epsii * SR) ** ((1.0 - n) / n)
                * exp(enthalpy / (n * LI.R_GAS * Tfield))) / MU0

    def rheology(uu, pp):
        """(mu, mu_creep, mu_plast, epsii) for a given velocity/pressure pair."""
        e = sym(grad(uu))
        epsii = sqrt(0.5 * inner(e, e) + 1e-10)      # finite where rock is at rest
        mu_c = melt_factor * material_field(
            ls, [creep(l, epsii) for l in layers], interface="geometric")
        # Friction needs something to press the rock together, so the pressure
        # counts only where it is compressive. Above a deep basin it is not:
        # the mesh keeps its level top, and the part of it the surface has left
        # carries less than nothing.
        phi = fric * pi / 180.0 * w
        sigma_y = (coh * w / STRESS * cos(phi)
                   + max_value(plith + pp, 0.0) * sin(phi))
        # THE PLASTIC DAMPER, a viscosity in parallel with the plastic element,
        # gives shear zones a width of their own (Duretz et al. 2019). A zone of
        # width w across which the velocity changes by dV carries an extra
        # stress damper * dV / w, and it narrows until that makes up for the
        # strength dsigma it has lost: w = damper * dV / dsigma. With dV around
        # 0.25 cm/yr and dsigma around 25 MPa that is 3 km for 1e21 Pa s, the
        # value of ASPECT's cookbook, and 10 km for 3e21. A zone narrower than
        # a cell gets the width of the cell instead, and a finer mesh another
        # rift.
        mu_damp = damper / MU0
        mu_p = sigma_y / (2 * epsii) + mu_damp

        mu_eff = conditional(switch > 0.5, min_value(mu_c, mu_p), mu_c)
        return (max_value(min_value(mu_eff, mu_window[1] / MU0),
                          mu_window[0] / MU0),
                mu_c, mu_p, epsii)

    z_lag = Function(Z)
    if pressure_scale_km > 0:
        p_mean = Function(W, name="MeanPressure")
        average = averaging(z_lag.subfunctions[1], pressure_scale_km * 1e3 / H,
                            p_mean, (boundary.top, boundary.bottom))
    else:
        p_mean, average = None, None

    def flow_law(solution):
        """`rheology` at a solution, with the pressure that friction feels."""
        u, p = split(solution)[:2]
        return rheology(u, p if p_mean is None else p_mean)

    mu, mu_creep, mu_plast, epsii = flow_law(z)

    # ---- solvers -------------------------------------------------------
    dt = Constant(dt_max)
    # The sign of the wall velocity decides between a rift and an orogen.
    sgn = {"extension": -1.0, "shortening": 1.0, "static": 0.0}[mode]
    bcs = {boundary.left: {"ux": sgn * 1}, boundary.right: {"ux": -sgn * 1},
           boundary.bottom: {"uy": 0}}          # top is stress-free
    if base == "open":
        del bcs[boundary.bottom]                # and now so is the bottom

    # BUOYANCY appears together with the free surface. Without one the top is a
    # level that rock crosses freely, density differences are left out, and the
    # walls alone drive the flow. With one, topography has a weight that the
    # rock beneath has to hold up.
    #
    # In these units a body force rho g becomes rho g H^2 / (mu0 U0). The factor
    # in front of rho is BUOY, 0.124 per kg/m3 at 0.25 cm/yr. In dimensional
    # terms, a kilometre of topography weighs about 26 MPa and the unit of
    # stress, mu0 U0 / H, is 8 MPa.
    BUOY = 9.81 * H**2 / (MU0 * U0)
    def approx(viscosity):
        if not free_surface:
            return BoussinesqApproximation(0, mu=viscosity)
        return BoussinesqApproximation(
            0, mu=viscosity, g=1.0, RaB=BUOY, delta_rho=rho_buoyant - rho_ref)

    if free_surface:
        bcs[boundary.top] = free_surface_bc(BUOY, rho_ref)

    kw = dict(bcs=bcs)
    if free_surface:
        kw["dt"] = dt                    # the free-surface balance needs it
        if fs_theta is not None:
            kw["theta"] = fs_theta

    # The flow with the viscosity held at a given iterate `z_lag`: one linear
    # solve. `solve_stokes` repeats it until iterate and solution agree.
    stokes = StokesSolver(z, approx(flow_law(z_lag)[0]), **kw)

    # The pseudo-timestep of the reinitialisation is tied to the thickness of the
    # interface, which scales with the cell size; a fixed one is unstable on fine
    # meshes. It follows every advection step (left to itself G-ADOPT would skip
    # some on fine meshes), which keeps the level sets within [0, 1].
    eps_min = smallest(epsilon.dat.data_ro, mesh.comm)
    reini = {"epsilon": epsilon, "timestep": reini_factor * eps_min,
             "steps": reini_steps, "frequency": 1}
    ls_solver = [LevelSet(psi, adv_kwargs={"u": u_fn, "timestep": dt},
                          reini_kwargs=reini)
                 for psi in ls]

    # Energy: advection, conduction and radiogenic heat, with the temperature held
    # at top and base. The values held are the starting geotherm's own, so a model
    # that does not move keeps it.
    energy = None
    if thermal:
        lagged = []
        if melt is not None and "latent" in melt_feedbacks:
            # The two coefficients of `MeltingEnergy`, on a copy of the
            # temperature that is refreshed once a step.
            T_lag = Function(Q, name="TemperatureLagged").assign(Tfield)
            lagged.append((T_lag, Tfield))
            _, changing, slope = melting(T_lag)
            changing = fertile * changing
            span = T_liq - T_sol
            dMdT = changing * slope / span                       # 1/K
            dTs = mm.solidus[1] + 2.0 * mm.solidus[2] * P_static
            dTl = mm.liquidus[1] + 2.0 * mm.liquidus[2] * P_static
            dthetadP = (-dTs * span - (T_lag - T_sol) * (dTl - dTs)) / span**2
            dMdP = changing * slope * dthetadP                   # 1/Pa
            L_cp = mm.latent_heat / CP                           # K
            thermal_approx = MeltingEnergy(
                0, rho=1.0, kappa=KAPPA_ND, H=heat_nd,
                heat_capacity_ratio=1.0 + L_cp * dMdT,
                # DP/Dt = -rho g u_y; in model units of time that is
                # -(rho g H) u_y, so the source -(L/cp) dM/dP DP/Dt is
                depth_term=L_cp * dMdP * rho * 9.81 * H)
        else:
            thermal_approx = BoussinesqApproximation(
                0, rho=1.0, kappa=KAPPA_ND, H=heat_nd)
        energy = Energy(
            Tfield, u_fn, thermal_approx, dt, DIRK33,
            bcs={boundary.top: {"T": T_top},
                 boundary.bottom: {"T": T_base}},
            su_advection=True,
        )
        if lagged:
            energy = LaggedSolve(energy, lagged)

    # Plastic strain: advected, and growing at the plastic strain rate wherever
    # rock yields.
    yielding = conditional(mu_plast < mu_creep, 1.0, 0.0)
    strain_solver = GenericTransportSolver(
        ["advection", "mass", "source"], strain, dt, DIRK33,
        eq_attrs={"u": u_fn, "source": yielding * epsii},
        su_advection=True,
    )

    return dict(mesh=mesh, z=z, u=u_fn, dt=dt, stokes=stokes, ls=ls,
                ls_solver=ls_solver, strain=strain, strain_solver=strain_solver,
                mu=mu, epsii=epsii, Q=Q, K=K, w=w, aspect=aspect, rho=rho,
                mu_creep=mu_creep, mu_plast=mu_plast, X=X, H=H,
                fs_bug=fs_bug, thermal=thermal, energy=energy,
                heat_flow=heat_flow, crust_km=crust_km, column=column,
                dt_max=dt_max, base=base, rho_ref=rho_ref, layers=layers,
                melt_fraction=melt_fraction, melt_factor=melt_factor,
                rho_buoyant=rho_buoyant,
                epsilon=epsilon, p=z.subfunctions[1],
                total_pressure=(plith + p_) * STRESS,
                # horizontal compressive stress, less the weight of the column
                # the model starts from; `horizontal_force` adds it up
                squeeze=plith + p_ - plith_layered - 2 * mu * grad(u_)[0, 0],
                lagged_stokes=lagged_stokes, T_top=T_top,
                lithosphere_km=lithosphere_km, boundary=boundary, buoy=BUOY,
                strain_initial=Function(Q).assign(strain),
                Tfield=Tfield, T_surface=T_surface, T_base=T_base,
                # the narrowest cell, for the Courant number: on a graded mesh
                # not aspect / nx
                h_min=smallest(np.diff(np.unique(np.round(
                    mesh.coordinates.dat.data_ro_with_halos[:, 0], 9))), mesh.comm),
                free_surface=free_surface,
                z_old=Function(Z), z_lag=z_lag, average=average, switch=switch,
                max_iters=40, tol=1e-4, memory=2)


def check_layering(m):
    """Assert the three materials land at the depths they should.

    The densities 2700, 2900 and 3300 kg/m3 are far enough apart that lists given
    to `material_field` in the wrong order show at once. The check is for the
    start of a run; later the layers have moved.
    """
    Q = m["Q"]
    rho_fn = Function(Q).interpolate(m["rho"])
    y = Function(Q).interpolate(m["X"][1]).dat.data_ro
    depth_km = (1.0 - y) * H / 1e3
    rho = rho_fn.dat.data_ro

    out = {}
    ck = m["crust_km"]
    for label, lo, hi, expect in (
            ("upper crust", 0.1 * ck, 0.4 * ck, 2700.0),
            ("lower crust", 0.6 * ck, 0.9 * ck, 2900.0),
            ("mantle lithosphere", ck + 5, 95.0, 3300.0)):
        sel = (depth_km > lo) & (depth_km < hi)
        total, count = m["mesh"].comm.allreduce(
            np.array([rho[sel].sum(), sel.sum()]))
        got = float(total / count)
        out[label] = dict(expected=expect, got=round(got, 1),
                          ok=abs(got - expect) < 25.0)
    return out


class AdvectionBroke(RuntimeError):
    """A level set has left [0, 1].

    It holds the volume fraction of the material above an interface. Outside
    that range the blend of layer properties extrapolates to a rock that does
    not exist, and everything computed from it is meaningless, so the run stops.
    """


class MaterialNotConserved(RuntimeError):
    """The volume of a material has changed by more than was allowed.

    ``\\int psi dx`` is the volume of the rock above an interface. In a closed box
    it is constant, since the flow is incompressible. A box that is stretched
    through its walls loses and gains rock, so there the change is recorded but
    not limited.
    """


class FlowDiverged(RuntimeError):
    """The iteration for the flow has run away.

    The walls move at a speed of one, and velocities a thousand times larger
    are not a solution, whatever the residual says.
    """


PRESSURE_WEIGHT = 0.1          # of the change in pressure, next to that in velocity


class AndersonMixer:
    """Anderson acceleration of a fixed-point iteration z -> g(z).

    The plain iteration takes g(z) as the next z. When it converges slowly, the
    error that is left shrinks along the same few directions every time, and a
    weighted mean of the last few images g(z) can cancel most of it. The
    weights used are those that make the same mean of the residuals g(z) - z as
    small as possible (Anderson, 1965; Walker & Ni, 2011). They add up to one, so
    a mean of Stokes solutions is itself incompressible and honours the
    boundary conditions.

    ``memory`` is the number of earlier iterates that take part; 0 is the plain
    iteration. The residual is the change in velocity together with a tenth of the
    change in pressure, each relative to the size of its field. The pressure has to be
    in it: in a plate that deforms evenly the velocity is right from the start, the
    pressure is all there is to find, and weights that do not look at it would
    scatter it. The height of the surface takes the same weights.
    """

    def __init__(self, z, memory):
        self.z, self.memory = z, memory
        self.comm = z.function_space().mesh().comm
        self.images, self.residuals = [], []

    @staticmethod
    def values(z):
        """The unknowns this process owns, as one vector."""
        return np.concatenate([d.data_ro.ravel() for d in z.dat])

    def misfit(self, image, last):
        """What one more solve changed, from the two vectors of unknowns."""
        parts, start = [], 0
        for field, weight in zip(self.z.subfunctions[:2], (1.0, PRESSURE_WEIGHT)):
            here = slice(start, start + field.dat.data_ro.size)
            size = np.sqrt(self.comm.allreduce(float(image[here] @ image[here])))
            parts.append(weight * (image[here] - last[here]) / max(size, 1e-30))
            start = here.stop
        return np.concatenate(parts)

    def next_iterate(self, z_last):
        """Replace z, which holds g(z_last), by the iterate to try next."""
        if self.memory == 0:
            return
        image = self.values(self.z)
        residual = self.misfit(image, self.values(z_last))
        self.images = (self.images + [image])[-self.memory - 1:]
        self.residuals = (self.residuals + [residual])[-self.memory - 1:]
        if len(self.images) == 1:
            return
        # Written with differences between successive iterates, the condition
        # that the weights add up to one takes care of itself.
        dR = np.diff(self.residuals, axis=0)
        dG = np.diff(self.images, axis=0)
        gram = self.comm.allreduce(dR @ dR.T)
        rhs = self.comm.allreduce(dR @ residual)
        gamma = np.linalg.lstsq(gram, rhs, rcond=1e-14)[0]
        mixed = image - gamma @ dG
        start = 0
        for d in self.z.dat:
            size = d.data_ro.size
            d.data[...] = mixed[start:start + size].reshape(d.data_ro.shape)
            start += size


def solve_stokes(m, max_iters=None, cold=False, u_sane=1e3):
    """Find the flow and the viscosity that belong together.

    The viscosity depends on the strain rate and on the pressure, so on the
    flow it is needed for. Each iteration evaluates it on the last iterate and
    solves the linear Stokes equations with it (a Picard iteration), and
    `AndersonMixer` works out from the last few solutions where to go next. It
    ends when one more solve changes the velocity by less than ``m["tol"]`` of its
    size and the pressure by less than ten times that, so what is left in ``m["z"]``
    is always a solution of the linear equations, with a viscosity that is up to
    date to within that tolerance.

    ``cold`` starts from nothing: a first solve without yielding supplies a
    strain rate to begin with. Returns ``(iterations, converged, residuals)``. A
    residual is the larger of the relative change in velocity and a tenth of that in
    pressure.
    """
    z, z_lag, stokes = m["z"], m["z_lag"], m["stokes"]
    max_iters = m["max_iters"] if max_iters is None else max_iters

    # THE TIME LEVEL. A free surface moves inside the solve, starting from the
    # height in `solution_old`, and G-ADOPT copies the solution there at the end of
    # every solve. That is right when a timestep is one solve. Here it is many,
    # each of them the same step from the same start, so the start is put back
    # first. `fs_bug="time-level"` leaves this out, and the surface moves by a
    # whole timestep with every iteration: T11 shows the result.
    rewind = m["free_surface"] and m["fs_bug"] != "time-level"

    def linear_solve():
        z_lag.assign(z)
        if m["average"] is not None:
            m["average"].solve()
        if rewind:
            stokes.solution_old.assign(m["z_old"])
        stokes.solve()

    if cold:
        m["switch"].assign(0.0)
        linear_solve()
        m["switch"].assign(1.0)

    mixer = AndersonMixer(z, m["memory"])
    residuals, converged = [], False
    # A small seed barely disturbs the uniform stretching the cold start gives,
    # so the first few residuals are small before the seed has grown into a
    # shear zone. Do not stop there.
    at_least = 10 if cold else 1
    for i in range(max_iters):
        linear_solve()
        (u, p), (u_last, p_last) = split(z)[:2], split(z_lag)[:2]
        # relative to the flow, or to 1e-4 of the speed of the walls where the
        # model all but stands still; the pressure, to at least the unit of stress
        residuals.append(max(
            float(norm(u - u_last)) / max(float(norm(u)), 1e-4),
            PRESSURE_WEIGHT * float(norm(p - p_last)) / max(float(norm(p)), 1.0)))
        if residuals[-1] < m["tol"] and i + 1 >= at_least:
            converged = True
            break
        if i + 1 < max_iters:
            mixer.next_iterate(z_lag)

    speed = largest(np.abs(m["u"].dat.data_ro), m["mesh"].comm)
    if not speed < u_sane:                     # also true for nan
        raise FlowDiverged(f"the largest velocity is {speed:.3g} times that of "
                           f"the walls after {len(residuals)} iterations")
    return len(residuals), converged, residuals


def level_set_range(m):
    """(min, max) of every level set. The invariant is [0, 1]."""
    comm = m["mesh"].comm
    return [(smallest(p.dat.data_ro, comm), largest(p.dat.data_ro, comm))
            for p in m["ls"]]


def material_volumes(m):
    """``\\int psi dx`` for each level set — the volume of material above it."""
    return [float(assemble(p * dx)) for p in m["ls"]]


def volume_drift(m):
    """Largest relative change in any material volume since t = 0."""
    v0 = m["v0"]
    return max(abs(v - r) / max(abs(r), 1e-300)
               for v, r in zip(material_volumes(m), v0))


def surface_velocity(m):
    """``(x_km, vx)`` at the unknowns of the top of the mesh, from left to right."""
    if "_top" not in m:
        V = m["u"].function_space()
        nodes = DirichletBC(V, 0.0, m["boundary"].top).nodes
        nodes = nodes[nodes < V.node_set.size]                # those we own
        x = Function(V).interpolate(m["X"]).dat.data_ro[nodes, 0].copy()
        m["_top"] = nodes, x
    nodes, x = m["_top"]
    comm = m["mesh"].comm
    x = np.concatenate(comm.allgather(x))
    vx = np.concatenate(comm.allgather(m["u"].dat.data_ro[nodes, 0].copy()))
    order = np.argsort(x)
    return x[order] * H / 1e3, vx[order]


def horizontal_force(m):
    """The force that pushes the lithosphere together, TN per metre along strike.

    It is the horizontal compressive stress on a vertical section, less what the
    undeformed column's own weight puts there, added up over the depth of the
    box. Being pulled apart makes it negative. With no shear stress on the top
    and the base it is the same on every section, so the mean along the model
    loses nothing and is the more accurate for it. In an even model it is the
    area under the strength envelope.
    """
    return assemble(m["squeeze"] * dx) / m["aspect"] * STRESS * H / 1e12


def run(m, steps, ls_tol=0.05, vol_tol=None, strict=True, each_step=None,
        until=None, growth=None):
    """March the model through time. Returns the record of its steps and seconds.

    A step finds the flow, moves the level sets with it and reinitialises them,
    advances the plastic strain and, if the model has one, the temperature.

    ``until``, a model time in the driver's units (H / U0), stops the run when
    it is reached, with the last step shortened to land on it; ``steps`` is
    then the most that will be taken. ``m["time"]`` holds the time reached.

    ``growth`` limits how fast the timestep may grow from one step to the next
    (1.3 is thirty percent). A model that starts far from balance does most of
    its adjusting at once: start it on a short step (assign ``m["dt"]`` before
    calling) and let the step lengthen as the flow dies down, and the start is
    resolved instead of being crossed in one implicit stride.

    ``each_step(n, m, record)``, if given, is called at the end of every step
    and may add entries of its own to that step's record.

    A run stops with `AdvectionBroke` as soon as a level set strays further than
    ``ls_tol`` outside [0, 1], unless ``strict`` is False. ``vol_tol`` sets a
    limit on the change in volume of the materials in the same way; it is off by
    default because a stretched box loses and gains rock through its boundaries.
    """
    # Kept on `m`, so that the record survives a run that is stopped.
    hist = m.setdefault("_hist", [])
    m.setdefault("v0", material_volumes(m))
    t0 = time.perf_counter()
    broke_at = None
    free_surface, comm = m["free_surface"], m["mesh"].comm
    for n in range(steps):
        if until is not None:
            left = until - m.get("time", 0.0)
            if left <= 1e-9 * until:
                break
            m["dt"].assign(min(float(m["dt"]), left))
        for copy, field in m.get("lagged_stokes", ()):
            copy.assign(field)
        # The first solve starts from nothing and may take longer; the others
        # start from the flow of the step before.
        iterations, converged, res = solve_stokes(
            m, max_iters=(4 if n == 0 else 1) * m["max_iters"], cold=(n == 0))

        # The longest step the velocity just found allows: 0.4 of a cell.
        umax = max(largest(np.abs(m["u"].dat.data_ro), comm), 1e-12)
        dt_cfl = 0.4 * m["h_min"] / umax

        # ONE STEP, ONE TIMESTEP. With a free surface the Stokes solve has
        # already moved the surface by the timestep it was given, so the
        # interior must be advanced by that same step and no other. A surface
        # and an interior that take different steps drift apart by a column's
        # worth of rock -- and on an open base nothing resists a column that
        # is out of balance. If the velocity just found needs a shorter step
        # than the solve assumed, the solve is repeated with the shorter one;
        # the old time level is still in `z_old`, so nothing has been lost.
        for _ in range(3):
            if not (free_surface and dt_cfl < 0.95 * float(m["dt"])):
                break
            m["dt"].assign(dt_cfl)
            more, converged, res = solve_stokes(m)
            iterations += more
            umax = max(largest(np.abs(m["u"].dat.data_ro), comm), 1e-12)
            dt_cfl = 0.4 * m["h_min"] / umax
        if free_surface:
            m["z_old"].assign(m["z"])    # one time level per STEP, not per solve
        else:
            # Nothing in the solve depended on the timestep: take the largest
            # the velocity allows.
            m["dt"].assign(min(m["dt_max"], dt_cfl,
                               np.inf if until is None
                               else until - m.get("time", 0.0)))
        m["time"] = m.get("time", 0.0) + float(m["dt"])

        for s in m["ls_solver"]:
            s.solve()
        m["strain_solver"].solve()
        if m.get("energy") is not None:
            m["energy"].solve()

        lsr = level_set_range(m)
        lo = min(r[0] for r in lsr)
        hi = max(r[1] for r in lsr)
        excursion = max(-lo, hi - 1.0, 0.0)
        vdrift = volume_drift(m)

        strain_max = largest(m["strain"].dat.data_ro, comm)
        rec = dict(step=n, time=round(m["time"], 9),
                   time_myr=round(m["time"] * T_SCALE / YEAR / 1e6, 6),
                   iterations=iterations,
                   converged=converged, residuals=[float(f"{r:.3g}") for r in res],
                   strain_max=strain_max,
                   half_width_km=round(LI.half_width(*surface_velocity(m)), 2),
                   force_tn_m=round(float(horizontal_force(m)), 3),
                   ls_min=round(lo, 5), ls_max=round(hi, 5),
                   ls_excursion=round(excursion, 5),
                   volume_drift=round(vdrift, 6),
                   courant=round(umax * float(m["dt"]) / m["h_min"], 4))
        say(f"  step {n:3d}  {iterations:3d} iterations to {res[-1]:.1e}"
            f"{'' if converged else ' (NOT CONVERGED)'}  |u|max {umax:.2f}  "
            f"dt {float(m['dt']):.2e}  Co {rec['courant']:.3f}  "
            f"psi [{lo:+.4f}, {hi:+.4f}]  dV {vdrift:.2e}  "
            f"strain max {strain_max:.3f}")

        if excursion > ls_tol and broke_at is None:
            broke_at = n
            say(f"  ** a level set left [0, 1] by {excursion:.4f} at step {n} **")
            if strict:
                hist.append(rec)
                raise AdvectionBroke(
                    f"a level set spans [{lo:.4f}, {hi:.4f}] at step {n}; it is "
                    f"a volume fraction and has to stay within [0, 1]")

        if vol_tol is not None and vdrift > vol_tol:
            say(f"  ** the volume of a material changed by {vdrift:.3%} at step {n} **")
            if strict:
                hist.append(rec)
                raise MaterialNotConserved(
                    f"a material's volume has changed by {vdrift:.3%} at step {n}")

        if each_step is not None:
            each_step(n, m, rec)
        hist.append(rec)
        if free_surface:
            # The step for the next solve.
            m["dt"].assign(min(m["dt_max"], dt_cfl,
                               np.inf if growth is None
                               else growth * float(m["dt"])))
    return hist, time.perf_counter() - t0


def at_corners(expr, P1, log=False):
    """An expression at the corners of the cells: the mean over the cells that meet there.

    Density, strain rate and viscosity jump from one cell to the next, so at a
    corner they have as many values as there are cells. Interpolation keeps the
    one that is written last, which depends on how the cells are numbered; the
    mean does not. With ``log`` it is the mean of the logarithms, for what varies
    by orders of magnitude. Then twice the viscosity times the strain rate is
    still a stress, as it is within each cell.
    """
    total = assemble(interpolate(ln(expr) if log else expr, P1, access=op2.INC))
    cells = assemble(interpolate(Constant(1.0), P1, access=op2.INC))
    mean = total / cells
    return Function(P1).interpolate(exp(mean) if log else mean)


def sampler(m, nx, ny):
    """Sample expressions of a model on a regular grid.

    Returns ``(x_km, depth_km, grid, velocity)``. ``grid(expr)`` gives an array
    with depth increasing down the rows, four sample points per cell in each
    direction; ``velocity()`` gives the two components the same way.
    """
    # The unknowns of a quadratic field sit at corners, edge midpoints and cell
    # centres, in an order that is no picture, so fields are evaluated at the
    # points of a regular grid.
    aspect = m["aspect"]
    nxs, nys = 4 * nx + 1, 4 * ny + 1
    xs = np.linspace(0.0, aspect, nxs)
    ys = np.linspace(0.0, 1.0, nys)
    Xg, Yg = np.meshgrid(xs, ys)
    pts = np.column_stack([Xg.ravel(), Yg.ravel()])

    # Through a piecewise-linear field, because viscosity and strain rate all but
    # jump where yielding begins, and a quadratic overshoots at a jump: it would
    # return negative viscosities from an expression that is positive everywhere.
    P1 = FunctionSpace(m["mesh"], "CG", 1)
    ev = PointEvaluator(m["mesh"], pts, tolerance=1e-8)   # `Function.at` is deprecated

    def grid(expr, positive=False, raw=False, log=False):
        f = expr if raw else at_corners(expr, P1, log)
        g = np.asarray(ev.evaluate(f)).reshape(nys, nxs)[::-1]
        return np.maximum(g, 0.0) if positive else g

    def velocity():
        uu = np.asarray(ev.evaluate(m["u"])).reshape(nys, nxs, 2)[::-1]
        return uu[..., 0], -uu[..., 1]

    return xs * H / 1e3, (1.0 - ys[::-1]) * H / 1e3, grid, velocity


def sample(m, nx, ny, extra=None):
    """The fields of a model on a regular grid, as a dict of arrays.

    Four sample points per cell in each direction, depth increasing downwards.
    ``upper_km`` and ``moho_km`` are the depths of the base of the upper crust
    and of the crust, along the box. ``extra`` maps further names to expressions
    to be sampled the same way.
    """
    x_km, depth_km, grid, velocity = sampler(m, nx, ny)

    out = dict(
        x_km=x_km,
        depth_km=depth_km,
        strain=grid(m["strain"], positive=True),
        viscosity=grid(m["mu"], log=True) * MU0,
        strain_rate=grid(m["epsii"], log=True) * SR,
        density=grid(m.get("rho_buoyant", m["rho"]), positive=True),
        weakening=grid(m["w"], positive=True),
        temperature=grid(m["Tfield"]),
        total_pressure=grid(m["total_pressure"]),
    )
    if m.get("melt_fraction") is not None:
        out["melt"] = grid(m["melt_fraction"], positive=True)
    # The seed too, so that a reader of the file can tell the strain a run added
    # from the strain it was given.
    out["strain_initial"] = grid(m["strain_initial"])

    # A level set is 1 above its interface and 0 below, so its integral over depth
    # is the depth of the interface.
    for name, psi in (("moho", m["ls"][0]), ("upper", m["ls"][1])):
        out[f"psi_{name}"] = grid(psi)
        out[f"{name}_km"] = np.trapezoid(out[f"psi_{name}"], depth_km, axis=0)

    for name, expr in (extra or {}).items():
        out[name] = grid(expr)

    out["vx"], out["vz"] = velocity()

    if m["free_surface"]:
        # eta is the surface displacement, carried as a third component of the
        # mixed space. It is defined over the whole domain but pinned to zero in
        # the interior, so only its trace on the top boundary means anything.
        # Non-dimensionalised by H, so multiply by H for metres.
        eta = grid(m["z"].subfunctions[2], raw=True)
        out["topography_km"] = eta[0] * H / 1e3       # top row, +ve = uplift
        out["eta_field"] = eta
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nx", type=int, default=96, help="cells across the box")
    ap.add_argument("--ny", type=int, default=48, help="cells from top to bottom")
    ap.add_argument("--steps", type=int, default=10, help="number of timesteps")
    ap.add_argument("--out", default="rift.npz",
                    help="where the fields go, sampled on a regular grid")
    ap.add_argument("--mode", choices=["extension", "shortening", "static"],
                    default="extension",
                    help="drive the walls apart (a rift), together (an orogenic "
                         "wedge) or not at all")
    ap.add_argument("--dt-max", type=float, default=2e-3,
                    help="longest timestep, in units of H / U0. The stretching "
                         "a run reaches is steps times timestep, whatever the "
                         "rate of extension; the Courant limit usually allows "
                         "several times the default")
    ap.add_argument("--rate-cm-yr", type=float, default=0.25,
                    help="half-rate on each wall in cm/yr; rescales stress, "
                         "strain rate, time, buoyancy and Peclet together")
    ap.add_argument("--seed-amp", type=float, default=1.0,
                    help="upper bound of the random initial plastic strain. It "
                         "has to exceed the weakening onset of 0.5 for anything "
                         "to localise")
    ap.add_argument("--seed-mode", choices=["centre", "random"], default="centre",
                    help="centre: one weak patch at the axis (T10). random: "
                         "noise through the whole crust, so that nothing decides "
                         "beforehand where deformation gathers (T12)")
    ap.add_argument("--crust-km", type=float, default=40.0,
                    help="total crustal thickness; thin = cold Moho and a "
                         "coupled, strong column, thick = hot Moho and a weak "
                         "lower crust. The surface heat flow follows from this "
                         "and --t-base rather than being set independently")
    ap.add_argument("--t-base", type=float, default=1613.0,
                    help="temperature at the base of the column, K (the mantle "
                         "adiabat). Held fixed across a sweep")
    ap.add_argument("--heatflow", type=float, default=None,
                    help="surface heat flow, W/m2. If given it sets the "
                         "geotherm and --t-base is ignored; 0.055 with the "
                         "default 40 km crust is the same column as the default "
                         "--t-base")
    ap.add_argument("--seed-km", type=float, default=25.0,
                    help="seed half-width in km")
    ap.add_argument("--seed-scale-km", type=float, default=5.0,
                    help="distance over which the random seed varies, km. The same "
                         "seed is laid on every mesh; it needs cells smaller than "
                         "this to be seen")
    ap.add_argument("--rng", type=int, default=0,
                    help="which random seed: another number, another realisation")
    ap.add_argument("--weakest", type=float, default=0.25,
                    help="fraction of friction and cohesion left after a "
                         "plastic strain of 1.5; 1 switches strain weakening off")
    ap.add_argument("--damper", type=float, default=3e21,
                    help="viscosity of the plastic damper, Pa s. It sets the "
                         "width of shear zones, about 10 km for the default and "
                         "in proportion to it; keep that above two cells")
    ap.add_argument("--pressure-scale-km", type=float, default=3.0,
                    help="length over which the pressure in the friction law is "
                         "averaged, km; 0 takes the pressure of the solve as it is")
    ap.add_argument("--mu-min", type=float, default=1e20,
                    help="lower limit on viscosity, Pa s")
    ap.add_argument("--mu-max", type=float, default=1e26,
                    help="upper limit on viscosity, Pa s")
    ap.add_argument("--thermal", action="store_true",
                    help="solve the energy equation instead of holding the "
                         "geotherm fixed")
    ap.add_argument("--fs-bug", choices=["none", "time-level"],
                    default="none",
                    help="couple the free surface wrongly on purpose (T11)")
    ap.add_argument("--cluster-x", type=float, default=0.0,
                    help="mesh clustering towards the rift axis (0 = uniform, "
                         "1 gives a cell-size ratio of about 2.4)")
    ap.add_argument("--cluster-y", type=float, default=0.0,
                    help="mesh clustering towards the surface (0 = uniform)")
    ap.add_argument("--free-surface", action="store_true",
                    help="let the top boundary deform instead of holding it flat. "
                         "Turns on buoyancy, which the kinematic model does not have")
    ap.add_argument("--base", choices=["rigid", "open"], default="rigid",
                    help="open: the lithosphere floats on what lies below, which "
                         "needs --free-surface. rigid: a floor nothing crosses")
    ap.add_argument("--fs-theta", type=float, default=None,
                    help="implicitness of the free-surface step: 1 is backward "
                         "Euler, 0.5 the time-centred scheme")
    ap.add_argument("--max-iters", type=int, default=40,
                    help="most iterations for the flow in one step; the first "
                         "step, which starts from nothing, gets four times as "
                         "many")
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="the iteration for the flow stops when one more solve "
                         "changes the velocity by less than this fraction, and the "
                         "pressure by less than ten times this fraction")
    ap.add_argument("--memory", type=int, default=2,
                    help="earlier iterates that Anderson acceleration uses; 0 is "
                         "the plain Picard iteration")
    ap.add_argument("--reini-steps", type=int, default=12,
                    help="level-set reinitialisation steps per timestep")
    ap.add_argument("--reini-factor", type=float, default=0.5,
                    help="reinitialisation pseudo-timestep, in units of epsilon")
    ap.add_argument("--ls-tol", type=float, default=0.05,
                    help="how far a level set may stray outside [0, 1] before "
                         "the run is abandoned")
    ap.add_argument("--vol-tol", type=float, default=None,
                    help="abort if a material's volume drifts by more than this. "
                         "Off by default: the domain is open at the sides, so "
                         "volume is not conserved for legitimate reasons")
    ap.add_argument("--no-strict", action="store_true",
                    help="report a level set outside its range but keep going")
    ap.add_argument("--history", default=None,
                    help="write the per-step record to this JSON file")
    ap.add_argument("--keep", type=int, nargs="*", default=[],
                    help="keep the fields after these steps as well; they are "
                         "saved with the last ones, as step12_strain and so on")
    args = ap.parse_args()

    set_rate(args.rate_cm_yr)          # before build(): it reads the scales

    m = build(args.nx, args.ny, damper=args.damper, weakest=args.weakest,
              pressure_scale_km=args.pressure_scale_km,
              seed_halfwidth_km=args.seed_km,
              crust_km=args.crust_km, t_base=args.t_base,
              heat_flow=args.heatflow,
              seed_mode=args.seed_mode, seed_amp=args.seed_amp,
              seed_scale_km=args.seed_scale_km, rng=args.rng,
              dt_max=args.dt_max, mode=args.mode,
              reini_steps=args.reini_steps,
              reini_factor=args.reini_factor,
              free_surface=args.free_surface,
              cluster_x=args.cluster_x, cluster_y=args.cluster_y,
              fs_bug=args.fs_bug, thermal=args.thermal, base=args.base,
              fs_theta=args.fs_theta,
              mu_window=(args.mu_min, args.mu_max))
    m.update(max_iters=args.max_iters, tol=args.tol, memory=args.memory)

    layering = check_layering(m)
    for k, v in layering.items():
        say(f"  {k:20s} expected {v['expected']:.0f}  got {v['got']:7.1f}  "
            f"{'OK' if v['ok'] else 'MISMATCH'}")
    if not all(v["ok"] for v in layering.values()):
        raise SystemExit("the layers are not where they should be: check the "
                         "order of the lists given to material_field")

    # The output is written whether or not the run gets to its end: the state in
    # which a level set left its range is the most informative one there is.
    failure, kept = None, {}

    def keep(n, m, record):
        if n + 1 in args.keep:
            kept.update({f"step{n + 1}_{name}": field for name, field
                         in sample(m, args.nx, args.ny).items()})

    t0 = time.perf_counter()
    try:
        hist, secs = run(m, args.steps, ls_tol=args.ls_tol, each_step=keep,
                         vol_tol=args.vol_tol, strict=not args.no_strict)
    except (AdvectionBroke, MaterialNotConserved, FlowDiverged) as exc:
        failure = f"{type(exc).__name__}: {exc}"
        hist, secs = m.setdefault("_hist", []), time.perf_counter() - t0
        say(f"\nRUN STOPPED: {failure}\nSaving the state it stopped in.")

    ls_range = level_set_range(m)

    out = sample(m, args.nx, args.ny)
    first = m["mesh"].comm.rank == 0            # one process does the writing
    if first:
        np.savez(args.out, **out, **kept)

    excursion = max(max(-lo for lo, _ in ls_range),
                    max(hi - 1.0 for _, hi in ls_range), 0.0)

    if args.history and first:
        with open(args.history, "w", encoding="utf-8") as fh:
            json.dump(hist, fh, indent=1)

    say("RESULT " + json.dumps(dict(
        failure=failure,
        steps_completed=len(hist), steps_requested=args.steps,
        damper=args.damper, weakest=args.weakest, seed_km=args.seed_km,
        crust_km=args.crust_km, t_base=args.t_base,
        seed_mode=args.seed_mode, seed_amp=args.seed_amp,
        seed_scale_km=args.seed_scale_km, rng=args.rng,
        mode=args.mode, rate_cm_yr=RATE_CM_YR, dt_max=args.dt_max,
        time=round(m.get("time", 0.0), 6),
        time_myr=round(m.get("time", 0.0) * T_SCALE / YEAR / 1e6, 4),
        stretching_percent=(0.0 if args.mode == "static" else round(
            200.0 * m.get("time", 0.0) / m["aspect"]
            * (1.0 if args.mode == "extension" else -1.0), 2)),
        surface_heat_flow=round(float(m["heat_flow"]), 5),
        reini_steps=args.reini_steps, reini_factor=args.reini_factor,
        free_surface=args.free_surface, base=args.base,
        cluster_x=args.cluster_x, cluster_y=args.cluster_y,
        fs_bug=args.fs_bug, thermal=args.thermal,
        nx=args.nx, ny=args.ny, seconds=round(secs, 2),
        iterations_per_step=(round(float(np.mean([h["iterations"] for h in hist])), 1)
                             if hist else None),
        steps_not_converged=sum(not h["converged"] for h in hist),
        level_set_range=ls_range,
        level_set_excursion=round(excursion, 5),
        volume_drift=round(volume_drift(m), 6),
        topography_km=(None if not m["free_surface"] else
                       [round(float(out["topography_km"].min()), 4),
                        round(float(out["topography_km"].max()), 4)]),
        half_width_km=hist[-1]["half_width_km"] if hist else None,
        strain_max_first=round(hist[0]["strain_max"], 3) if hist else None,
        strain_max_final=round(hist[-1]["strain_max"], 3) if hist else None,
        output=args.out,
    )))
    if failure:
        raise SystemExit(1)
