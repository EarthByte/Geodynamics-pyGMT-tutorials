"""
Verification tests for the G-ADOPT drivers in ``tools/``.

These need Firedrake and G-ADOPT, so they run in the container and are skipped
everywhere else — including the conda environment the CI workflow uses, which
has neither. With IMAGE the image that `.binder/Dockerfile` builds on:

    docker run --rm -v $PWD:/work -w /work IMAGE python3 -m pytest tests/test_drivers.py -q
"""

import pathlib
import sys

import numpy as np
import pytest

# PETSc reads sys.argv when Firedrake is imported and then complains about
# every pytest flag it does not know. Hide them for the duration of the import.
_argv, sys.argv = sys.argv, sys.argv[:1]
try:
    gadopt = pytest.importorskip("gadopt", reason="needs the container")
    import firedrake as fd
finally:
    sys.argv = _argv

TOOLS = pathlib.Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))


def surface_load_density(model, buoyancy_number):
    """Density (kg/m3) with which one unit of topography loads the flow.

    The free surface enters the momentum equation as a normal stress on the top
    boundary that is linear in the surface height ``eta``. Setting ``eta`` to
    one everywhere and averaging that stress over the boundary therefore gives
    its coefficient, which is ``buoyancy_number`` times the load density.
    """
    mesh = model["mesh"]
    top = gadopt.get_boundary_ids(mesh).top
    solver = model["stokes"]
    model["z"].subfunctions[2].assign(1.0)
    solver.solution_old.subfunctions[2].assign(1.0)
    stress = solver.weak_bcs[top]["normal_stress"]
    length = fd.assemble(fd.Constant(1.0) * fd.ds(top, domain=mesh))
    return fd.assemble(stress * fd.ds(top)) / length / buoyancy_number


@pytest.mark.parametrize("base", ["rigid", "open"])
def test_free_surface_is_loaded_with_the_surface_rock_density(base):
    """Topography must weigh what the rock at the surface weighs.

    G-ADOPT builds the surface load from the reference density contrast plus
    the interior buoyancy at the boundary, so the two have to add up to the
    density of the material that is actually there -- whether buoyancy is
    written against one reference density (the rigid base) or against the
    layered column the model starts from (the open one).
    """
    import gadopt_rift_case as RC

    RC.set_rate(0.25)
    model = RC.build(16, 8, free_surface=True, thermal=False, base=base)
    buoyancy_number = 9.81 * RC.H**2 / (RC.MU0 * RC.U0)
    top = gadopt.get_boundary_ids(model["mesh"]).top
    length = fd.assemble(fd.Constant(1.0) * fd.ds(top, domain=model["mesh"]))
    rock = fd.assemble(model["rho"] * fd.ds(top)) / length

    assert surface_load_density(model, buoyancy_number) == pytest.approx(rock, rel=1e-6)
    assert rock == pytest.approx(2700.0, abs=5.0)       # upper crust at the surface


def test_relaxing_load_decays_at_the_analytic_rate():
    """A cosine load on an isoviscous box, against Kramer et al. (2012).

    The decay time is inversely proportional to the density of the load, so
    this measures the surface load independently of how it was assembled.
    """
    import gadopt_orogen_case as OC

    OC.R.set_rate(0.25)
    result = OC.relaxation(nx=32, ny=16, steps=20)
    assert result["load_density"] == pytest.approx(2700.0, rel=5e-3)


def test_open_base_starts_at_rest():
    """The layered column is its own reference, so nothing should move."""
    import gadopt_rift_case as RC

    RC.set_rate(0.25)
    model = RC.build(16, 8, free_surface=True, thermal=False, base="open",
                     mode="static", seed_mode="random", seed_amp=0.0)
    RC.run(model, 1)
    assert float(abs(model["u"].dat.data_ro).max()) < 1e-6


def test_open_base_refuses_an_unstable_surface_step():
    import gadopt_rift_case as RC

    with pytest.raises(ValueError, match="unstable on an open base"):
        RC.build(16, 8, free_surface=True, thermal=False, base="open",
                 fs_theta=0.5)


def test_slab_on_an_open_base_settles_to_the_airy_fraction():
    """Lay a slab on the column: 1 - rho_c / rho_m of it is left standing."""
    import gadopt_orogen_case as OC

    OC.R.set_rate(0.25)
    result = OC.slab_drop(nx=16, ny=8, steps=8)
    assert result["expected_ratio"] == pytest.approx(1 - 2700.0 / 3300.0, abs=1e-5)
    assert result["measured_ratio"] == pytest.approx(result["expected_ratio"],
                                                     rel=0.03)
    # ... by the damped alternation the time stepping predicts: the first
    # implicit step sinks the whole slab, the second brings back a fraction
    # a = (rho_m - rho_c) / rho_c of it.
    assert result["ratio_by_step"][1] == pytest.approx(0.0, abs=2e-3)
    assert result["ratio_by_step"][2] == pytest.approx(600.0 / 2700.0, rel=0.02)


def test_the_height_at_which_a_column_floats_does_not_depend_on_where_it_is():
    """A kilometre of crust leaves 1 - rho_c / rho_m of it standing, before the column has sunk and after."""
    import gadopt_orogen_case as OC

    z, left = np.linspace(0.0, 100.0, 100001), 1 - 2700.0 / 3300.0
    surface = np.array([0.0, 1.0, left, -1.0])             # as it was, laid on top, settled, dug away
    moho = np.array([35.0, 35.0, 36.0 - left, 35.0])
    crust = lambda depth: np.where(z[:, None] < depth, 2700.0, 3300.0)
    fields = dict(depth_km=z, topography_km=surface, density=crust(moho), rho_ref=crust(np.full(4, 35.0)))
    assert OC.floating_height(fields) == pytest.approx([0.0, left, left, -left], abs=1e-3)


# ---------------------------------------------------------------------------
# Rheology and the solution for the flow
# ---------------------------------------------------------------------------
def test_creep_in_the_driver_is_the_lithosphere_module():
    """The creep viscosity of the driver, cell by cell, against NumPy.

    Same laws, same temperature, same weight of rock, and the strain rate of
    the model itself. Across an interface the driver takes the geometric mean of
    the two layers with the level set as the weight, and the test does too, so
    the two have to agree to rounding everywhere.
    """
    import gadopt_rift_case as RC
    from geodynkit import lithosphere as LI

    RC.set_rate(0.25)
    m = RC.build(8, 20, aspect=0.4, seed_mode="random", seed_amp=0.0)
    m["z"].subfunctions[0].interpolate(
        fd.as_vector([m["X"][0], -m["X"][1]]))            # uniform stretching
    W = fd.FunctionSpace(m["mesh"], "DG", 0)              # one value per cell
    at = lambda expr: fd.Function(W).interpolate(expr).dat.data_ro.copy()
    depth_km = (1.0 - at(m["X"][1])) * RC.H / 1e3
    T, rate = at(m["Tfield"]), at(m["epsii"]) * RC.SR
    P = LI.lithostatic_pressure(depth_km, m["column"])
    upper, lower, mantle = (
        np.log(LI.dislocation_creep_viscosity(layer, T, rate, P))
        for layer in m["column"])
    moho, middle = (at(psi) for psi in m["ls"])           # 1 above each interface
    expected = np.exp(middle * upper + (1.0 - middle)
                      * (moho * lower + (1.0 - moho) * mantle))
    assert np.allclose(at(m["mu_creep"]) * RC.MU0, expected, rtol=1e-8)


@pytest.mark.parametrize("free_surface", [False, True])
def test_acceleration_changes_the_path_and_not_the_flow(free_surface):
    """Plain and accelerated iteration must end at the same velocity field.

    The tolerance limits the last change, and what is left to go is larger than
    that by the number of iterations it would still take, so the two fields are
    compared at a hundred times the tolerance and more.
    """
    import gadopt_rift_case as RC

    RC.set_rate(0.25)
    flow, count = {}, {}
    for memory in (0, 5):
        m = RC.build(24, 12, seed_halfwidth_km=15.0, free_surface=free_surface)
        m.update(memory=memory, tol=1e-7, max_iters=600)
        n, converged, residuals = RC.solve_stokes(m, cold=True)
        assert converged and residuals[-1] < 1e-7
        flow[memory], count[memory] = m["u"].dat.data_ro.copy(), n
    difference = np.linalg.norm(flow[5] - flow[0]) / np.linalg.norm(flow[0])
    assert difference < 5e-5
    assert count[5] < count[0]


def test_every_mesh_starts_from_the_same_seed():
    """The random seed has a length scale of its own and belongs to the box.

    Compared at the nodes a mesh shares with one twice as fine. With a random
    number drawn at every node instead, a finer mesh would start from another
    model, and a resolution test would compare nothing.
    """
    import gadopt_rift_case as RC

    RC.set_rate(0.25)
    seeds = {}
    for nx in (16, 32):
        m = RC.build(nx, nx // 2, crust_km=40.0, seed_mode="random")
        xy = fd.Function(fd.VectorFunctionSpace(m["mesh"], "CG", 2)).interpolate(
            m["X"]).dat.data_ro.round(6)
        seeds[nx] = {tuple(p): s for p, s in zip(xy, m["strain"].dat.data_ro)}
    shared = seeds[16].keys() & seeds[32].keys()
    assert len(shared) == len(seeds[16])
    coarse, fine = (np.array([seeds[n][p] for p in sorted(shared)]) for n in (16, 32))
    assert np.allclose(coarse, fine, atol=1e-12)
    assert coarse.max() > 0.9 and np.unique(coarse).size > 100


def test_a_flow_that_has_not_converged_says_so():
    import gadopt_rift_case as RC

    RC.set_rate(0.25)
    m = RC.build(16, 8, seed_halfwidth_km=15.0)
    m["tol"] = 1e-9
    n, converged, residuals = RC.solve_stokes(m, max_iters=3, cold=True)
    assert (n, converged, len(residuals)) == (3, False, 3)


def test_the_pressure_average_keeps_what_is_linear_and_flattens_ripples():
    """Friction takes an average of the pressure; it must not shift it anywhere.

    A pressure that grows linearly with depth, as that of a plate that breaks does,
    comes out unchanged up to the surface. A ripple from one node to the next all but
    disappears inside the box and is nowhere made larger, and one much longer than the
    averaging length stays.
    """
    import gadopt_rift_case as RC
    mesh = fd.RectangleMesh(32, 32, 1.0, 1.0, quadrilateral=True)
    W = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    height = fd.Function(W).interpolate(y).dat.data_ro.copy()
    inside = (height > 0.1) & (height < 0.9)
    p, mean = fd.Function(W), fd.Function(W)
    average = RC.averaging(p, 1.0 / 32, mean, (3, 4))

    def averaged(expression):
        p.interpolate(expression)
        average.solve()
        return p.dat.data_ro.copy(), mean.dat.data_ro.copy()

    before, after = averaged(3.0 - 2.0 * y)
    assert abs(after - before).max() < 1e-9
    for ripple in (fd.cos(32 * fd.pi * x), fd.cos(32 * fd.pi * y),
                   fd.cos(32 * fd.pi * x) * fd.cos(32 * fd.pi * y)):
        before, after = averaged(ripple)
        assert abs(before).max() > 0.99 and abs(after).max() < 1.01
        assert abs(after[inside]).max() < 0.15
    before, after = averaged(fd.cos(fd.pi * x) * fd.cos(fd.pi * y))
    assert abs(after - before).max() < 0.03


def test_the_flow_of_a_cold_plate_settles():
    """Pushed at a Moho of 450 degC, with the average and without.

    Without it the iteration stalls: ripples of the pressure and of the viscosity
    feed each other. The stall is part of the test, because the day it goes away
    the average is no longer needed.
    """
    import gadopt_rift_case as RC
    RC.set_rate(0.25)
    set_up = dict(mode="shortening", moho_c=450.0, crust_km=35.0, free_surface=True,
                  base="open", seed_halfwidth_km=10.0, dt_max=5e-3)
    settled = {}
    for scale in (3.0, 0.0):
        model = RC.build(64, 32, pressure_scale_km=scale, **set_up)
        settled[scale] = RC.solve_stokes(model, max_iters=160, cold=True)
    assert settled[3.0][1]
    assert not settled[0.0][1]


@pytest.mark.parametrize("base", ["rigid", "open"])
def test_total_pressure_at_rest_is_the_weight_of_the_rock_above(base):
    """What the yield stress is given, in a column that carries nothing else.

    With the walls still and nothing out of balance the pressure can only be
    lithostatic. The model puts it together from a reference state and what the
    Stokes solve returns, and which reference state depends on the base, so this
    is the check that the two belong together.
    """
    import gadopt_rift_case as RC
    from geodynkit import lithosphere as LI

    RC.set_rate(0.25)
    m = RC.build(8, 20, aspect=0.4, free_surface=True, base=base, mode="static",
                 seed_mode="random", seed_amp=0.0)
    m["dt"].assign(1e-6)                                  # no time to subside
    RC.solve_stokes(m, cold=True)
    P1 = fd.FunctionSpace(m["mesh"], "CG", 1)
    at = lambda expr: fd.Function(P1).interpolate(expr).dat.data_ro.copy()
    depth_km = (1.0 - at(m["X"][1])) * RC.H / 1e3
    weight = LI.lithostatic_pressure(depth_km, m["column"])
    deep = depth_km > 10.0
    assert np.allclose(at(m["total_pressure"])[deep], weight[deep], rtol=0.01)


# ---------------------------------------------------------------------------
# Melt
# ---------------------------------------------------------------------------
def hot_column():
    """Depth (km) and temperature (K) of a lithosphere hot enough to melt its crust."""
    z = np.linspace(0.0, 100.0, 201)
    return z, 273.0 + np.minimum(1340.0, 28.0 * z)


@pytest.mark.parametrize("rule", ["ramp", "log-ramp"])
def test_melt_in_the_driver_is_the_melting_module(rule):
    """Melt fraction and its viscosity factor, node by node, against NumPy.

    The driver writes `geodynkit.melting.MeltModel` out again in UFL. Away from
    the Moho the two must agree to rounding; across it the driver blends, and
    the blend is checked too: melt fraction times the crust fraction, and the
    viscosity factor to the power of it.
    """
    import gadopt_rift_case as RC
    from geodynkit import lithosphere as LI, melting as ME

    RC.set_rate(0.25)
    m = RC.build(8, 16, aspect=0.5, free_surface=True, thermal=True,
                 crust_km=35.0, mode="static", base="open", seed_mode="random",
                 seed_amp=0.0, geotherm=hot_column(), melt=rule,
                 mu_window=(1e19, 1e26))
    Q, X = m["Q"], m["X"]
    at = lambda expr: fd.Function(Q).interpolate(expr).dat.data_ro.copy()
    depth_km = (1.0 - at(X[1])) * RC.H / 1e3
    T = m["Tfield"].dat.data_ro
    crust = np.clip(at(m["ls"][0]), 0.0, 1.0)
    M = ME.CRUST.fraction(T, LI.lithostatic_pressure(depth_km, m["column"]))

    assert M.max() > 0.29 and (M == 0.0).any()         # the test spans the law
    assert np.abs(at(m["melt_fraction"]) - crust * M).max() < 1e-9
    factor = ME.CRUST.viscosity_factor(M, form=rule) ** crust
    assert np.abs(at(m["melt_factor"]) / factor - 1.0).max() < 1e-9
    assert factor.min() < 1e-2                         # and reaches the weak end


def test_run_stops_at_the_time_asked_for():
    import gadopt_rift_case as RC

    RC.set_rate(0.25)
    m = RC.build(8, 8, aspect=1.0, free_surface=True, thermal=False,
                 crust_km=35.0, mode="static", base="open", seed_mode="random",
                 seed_amp=0.0, dt_max=4e-3)
    hist, _ = RC.run(m, 20, until=0.01)
    assert len(hist) == 3                              # 0.004 + 0.004 + 0.002
    assert abs(m["time"] - 0.01) < 1e-12
    assert abs(hist[-1]["time"] - 0.01) < 1e-9


@pytest.mark.parametrize("speed", [0.2, 1.0, 30.0])
def test_upwinding_adds_what_the_flow_needs(speed):
    """The diffusivity added along a uniform flow, against the optimum of Donea & Huerta (2003)."""
    import gadopt_rift_case as RC

    mesh = fd.UnitSquareMesh(8, 8, quadrilateral=True)
    mesh.cartesian = True
    u = fd.Function(fd.VectorFunctionSpace(mesh, "CG", 2)).interpolate(fd.as_vector((speed, 0.0)))
    kappa, h = 0.05, 1 / 8
    for heat in (1.0, 2.5):                      # solid rock, and rock that melts as it warms
        energy = RC.Energy(fd.Function(fd.FunctionSpace(mesh, "CG", 2)), u,
                           RC.MeltingEnergy(0, kappa=kappa, heat_capacity_ratio=fd.Constant(heat)),
                           fd.Constant(0.1), gadopt.ImplicitMidpoint, su_advection=True)
        Pe = heat * speed * h / (2 * kappa)
        best = heat * speed * h / 2 * (1 / np.tanh(Pe) - 1 / Pe)
        assert fd.assemble(energy.eq_attrs["su_nubar"] * fd.dx(mesh)) == pytest.approx(best, rel=1e-3)


def test_still_column_heats_as_the_column_solver_says():
    """Conduction, heat production and latent heat in the driver, against 1-D.

    Nothing moves, so the flow model reduces to its energy equation, and the
    column solver -- which closes its enthalpy budget to 1e-5 and is tested
    against a similarity solution -- can be laid beside it. Run with latent
    heat and without: the two must each match, and must differ from each other,
    or the test would pass with the latent heat missing.
    """
    import gadopt_orogen_case as OC
    from geodynkit import column as CO, lithosphere as LI, melting as ME

    OC.R.set_rate(0.25)
    z0, T0 = hot_column()
    T0 = 273.0 + np.minimum(1340.0, 13.5 * z0)         # 945 C at a 70 km Moho
    column = LI.scaled_column(70.0)
    time_myr, held = 4.0, {}
    for latent in (True, False):
        r = OC.still_column((z0, T0), crust_km=70.0, heat_production=(2e-6, 0.75e-6),
                            time_myr=time_myr, ny=40, latent=latent)
        assert r["u_max"] < 1e-6 and abs(r["time_myr"] - time_myr) < 1e-6
        th = r["thermal"]
        z = CO.cell_centres(100.0, 400)
        zk = z / 1e3
        A = np.select([zk < 35.0, zk < 70.0], th["heat_production"][:2],
                      th["heat_production"][2])
        h = CO.evolve_column(
            np.interp(zk, r["depth_km"], r["start_temperature"]), z,
            time_myr * CO.SECONDS_PER_MYR / 200, 200,
            conductivity=th["conductivity"], heat_production=A,
            density=th["density"], cp=th["heat_capacity"], T_top=th["T_top"],
            T_bottom=th["T_bottom"], melt=ME.CRUST if latent else None,
            pressure=LI.lithostatic_pressure(zk, column), melt_mask=zk < 70.0,
            save_every=200)
        expected = np.interp(r["depth_km"], zk, h.T[-1])
        inside = (r["depth_km"] > 2.0) & (r["depth_km"] < 98.0)   # away from both ends
        assert np.abs(r["temperature"] - expected)[inside].max() < 1.0, latent
        held[latent] = r["temperature"]
    assert (held[False] - held[True]).max() > 2.5      # latent heat did something


def test_plateau_starts_afloat_and_at_rest():
    """A thick block beside a thin one, set floating, should stay where it is put.

    With melt allowed to change density and nothing else, the block is as
    strong as cold rock and has nowhere to go: after two steps the surface must
    still be where the starting balance put it, and the block's height must be
    the Airy height of its extra crust and its melt.
    """
    import gadopt_orogen_case as OC
    from geodynkit import lithosphere as LI

    OC.R.set_rate(0.25)
    nx, ny = 32, 8
    m = OC.R.build(nx, ny, aspect=4.0, free_surface=True, thermal=True,
                   crust_km=35.0, mode="static", base="open", seed_mode="random",
                   seed_amp=0.0, dt_max=1e-3, melt="ramp",
                   melt_feedbacks=("density",), mu_window=(1e19, 1e26))
    z0 = np.linspace(0.0, 110.0, 221)
    x_km, floating = OC.plateau(m, nx, ny, 150.0, 60.0, 2.0,
                                (z0, 273.0 + np.minimum(1340.0, 13.5 * z0)))
    upper, lower, mantle = LI.scaled_column(35.0)
    airy = 35.0 * ((mantle.density - upper.density) / mantle.density
                   + (mantle.density - lower.density) / mantle.density) / 2.0
    assert floating[-1] == pytest.approx(0.0, abs=0.02)        # the foreland
    assert 0.97 * airy < floating[0] < 1.4 * airy              # block, plus its melt
    before = OC.topography_km(m).copy()
    OC.R.run(m, 2, each_step=OC.record_topography)
    after = OC.topography_km(m)
    assert np.abs(after - before).max() < 0.02 * before.max()


def stretched(OC, **changes):
    """A small plate that is being pulled, on a fixed timestep."""
    OC.R.set_rate(0.25)
    m = OC.R.build(24, 12, **{**dict(aspect=2.0, free_surface=True, thermal=True, crust_km=35.0,
                                     mode="extension", base="open", dt_max=3e-3), **changes})
    m.update(tol=1e-6, max_iters=300)
    return m


def test_a_model_goes_on_from_where_another_one_stopped(tmp_path):
    """Four steps in one go, or two and two with everything in between on disk."""
    import gadopt_orogen_case as OC

    whole, first, second = (stretched(OC) for _ in range(3))
    OC.R.run(whole, 4)
    OC.R.run(first, 2)
    OC.save_state(first, tmp_path / "state.npz")
    OC.take_over(second, tmp_path / "state.npz")
    for name, f in OC.unknowns(second).items():
        assert np.array_equal(f.dat.data_ro, OC.unknowns(first)[name].dat.data_ro), name
    OC.R.run(second, 2)
    start = stretched(OC)
    for name, f in OC.unknowns(whole).items():
        here, there = f.dat.data_ro, OC.unknowns(second)[name].dat.data_ro
        moved = np.abs(here - OC.unknowns(start)[name].dat.data_ro).max()
        assert np.abs(here - there).max() < 2e-3 * moved, name

    with pytest.raises(SystemExit, match="another mesh"):
        OC.take_over(OC.R.build(16, 8, free_surface=True, base="open", fs_theta=1.0), tmp_path / "state.npz")


def test_a_plate_at_rest_cools_like_a_column():
    """Nothing moves and only heat does, so each column of the box is a column of T16."""
    import gadopt_orogen_case as OC
    from geodynkit import column as CO

    m = stretched(OC, mode="static", seed_mode="random", seed_amp=0.0)
    x_km, depth_km, grid, _ = OC.R.sampler(m, 24, 12)
    T = m["Tfield"]
    depth = 1.0 - m["X"][1]
    T.interpolate(T + 300.0 * fd.sin(fd.pi * depth) * depth)            # hot from below, as under a rift
    start = grid(T)
    before = {name: f.dat.data_ro.copy() for name, f in OC.unknowns(m).items()}
    OC.rest(m, 20.0)

    z = CO.cell_centres(100.0, 400)
    column = m["column"]
    h = CO.evolve_column(np.interp(z / 1e3, depth_km, start[:, 5]), z, 0.05 * CO.SECONDS_PER_MYR, 400,
                         conductivity=2.5, heat_production=CO.layer_values(z, column, "heat_production"),
                         density=OC.LI_MANTLE_DENSITY, T_top=m["T_surface"], T_bottom=m["T_base"], save_every=400)
    after = grid(T)
    assert np.abs(start - after).max() > 60.0                           # it has cooled
    assert np.abs(after[:, 5] - np.interp(depth_km, z / 1e3, h.T[-1])).max() < 4.0
    for name, f in OC.unknowns(m).items():
        assert name == "temperature" or np.array_equal(f.dat.data_ro, before[name]), name


def test_sediment_fills_what_lies_below_the_level():
    import gadopt_orogen_case as OC

    m = stretched(OC)
    OC.set_topography(m, -3.0 * fd.exp(-((m["X"][0] - 1.0) / 0.2) ** 2))
    area = OC.deposit(m, -1.0)
    height = OC.topography_km(m)
    assert height.min() == pytest.approx(-1.0) and height.max() > -1e-3
    x = np.linspace(0.0, 2.0, 25)                                       # the nodes of the surface
    valley = np.interp(np.linspace(0, 2, 2001), x, np.minimum(-3.0 * np.exp(-((x - 1.0) / 0.2) ** 2) + 1.0, 0.0))
    filled = np.interp(np.linspace(0, 2, 2001), x, np.maximum(-3.0 * np.exp(-((x - 1.0) / 0.2) ** 2), -1.0)
                       + 3.0 * np.exp(-((x - 1.0) / 0.2) ** 2))
    assert valley.min() < 0.0 and area == pytest.approx(200.0 * filled.mean(), rel=1e-2)
    assert OC.deposit(m, -1.0) == pytest.approx(0.0, abs=1e-9)          # it is full now


def annulus(*options):
    """The annulus model and its options, as the command line would build them."""
    import gadopt_annulus_case as AC

    argv, sys.argv = sys.argv, ["gadopt_annulus_case.py", *map(str, options)]
    try:
        a = AC.parse()
    finally:
        sys.argv = argv
    return AC, a, AC.build(a)


def test_the_annulus_conducts_as_a_logarithm():
    """From the temperature of a flat layer, without buoyancy, to that of an annulus."""
    from geodynkit import annulus as AN

    AC, a, m = annulus("--ncells", 32, "--nlayers", 8, "--ra", 0, "--start", "flat", "--amplitude", 0,
                       "--tol", 1e-6, "--dt-first", 1e-3, "--dt-max", 0.05, "--ntheta", 13, "--nr", 21)
    rows, steady, _ = AC.run(m, a, {})
    r = np.linspace(AN.RMIN, AN.RMAX, a.nr)
    assert steady
    assert np.abs(AC.sample(m, a)["temperature"] - AN.conduction(r)[:, None]).max() < 1e-4
    assert rows[-1]["heat_base"] == pytest.approx(AN.conductive_flow(AN.RMIN), rel=1e-4)
    assert rows[-1]["heat_top"] == pytest.approx(AN.conductive_flow(AN.RMAX), rel=1e-4)


def test_the_annulus_flows_as_the_stream_function_says():
    """Also that the solver leaves the spin out, which nothing in the equations fixes."""
    from geodynkit import annulus as AN

    AC, a, m = annulus("--ncells", 48, "--nlayers", 12, "--forcing", 4)
    m["stokes"].solve()
    f = AC.sample(m, a)
    R, TH = np.meshgrid(np.linspace(AN.RMIN, AN.RMAX, a.nr), np.radians(np.linspace(0, 360, a.ntheta)), indexing="ij")
    u_r, u_theta = AN.driven_flow(4, a.ra)(R, TH)
    fastest = np.hypot(u_r, u_theta).max()
    assert np.abs(f["u_r"] - u_r).max() < 5e-3 * fastest
    assert np.abs(f["u_theta"] - u_theta).max() < 5e-3 * fastest
    assert abs(f["u_theta"][:, :-1].mean()) < 1e-6 * fastest


def test_plates_move_the_surface_and_change_with_time(tmp_path):
    """Between two times the surface moves as the file says, and it carries no rock through."""
    angle = np.arange(0.0, 360.0, 5.0)
    pattern = 1000.0 * np.sin(2 * np.radians(angle))
    np.savez(tmp_path / "plates.npz", theta_deg=angle, time=np.array([0.0, 1.0]),
             velocity=np.array([pattern, -pattern]))
    AC, a, m = annulus("--ncells", 64, "--nlayers", 8, "--ra", 0, "--plates", tmp_path / "plates.npz")
    for t, share in ((0.0, 1.0), (0.25, 0.5), (2.0, -1.0)):
        m["plates"].move_to(t)
        m["stokes"].solve()
        f = AC.sample(m, a)
        th = np.linspace(0.0, 360.0, a.ntheta)
        assert np.allclose(f["u_theta"][-1], share * np.interp(th, angle, pattern, period=360.0), atol=5.0)
        assert np.abs(f["u_r"][[0, -1]]).max() < 5.0


@pytest.mark.parametrize("su", [False, True])
def test_the_heat_flow_from_the_equation_closes_the_budget(su, tmp_path):
    """What comes in at the base less what leaves at the surface is what the mantle gains."""
    from geodynkit import annulus as AN

    angle = np.arange(0.0, 360.0, 5.0)
    np.savez(tmp_path / "plates.npz", theta_deg=angle, time=0.0, velocity=1000.0 * np.sin(2 * np.radians(angle)))
    AC, a, m = annulus("--ncells", 64, "--nlayers", 16, "--refine", 3, "--ra", 1e5, "--start", "mixed",
                       "--plates", tmp_path / "plates.npz", "--time", 4e-4, *(["--su"] if su else []))
    volume = np.pi * (AN.RMAX**2 - AN.RMIN**2)
    before = m["gd"].T_avg() * volume
    rows, _, _ = AC.run(m, a, {})
    gained = rows[-1]["T_mean"] * volume - before
    flow = sum(r["dt"] * 2 * np.pi * (AN.RMIN * r["heat_base"] - AN.RMAX * r["heat_top"]) for r in rows)
    passed = sum(r["dt"] * 2 * np.pi * AN.RMAX * r["heat_top"] for r in rows)
    assert flow == pytest.approx(gained, abs=0.01 * passed)


def test_a_section_through_the_reconstruction_agrees_with_pygplates():
    """Along and across the slice together give the speed that pyGPlates has for a point."""
    import os

    import pygplates

    from geodynkit import plates as PL

    folder = os.environ.get("GEODYN_PLATE_DIR", "/opt/plate-model")
    model = PL.load(folder)
    cut = PL.section(model, [100.0], np.arange(0.0, 360.0, 30.0), pole=(30.0, 300.0))
    assert (cut.plate > 0).all()
    for j in range(0, 12, 3):
        turn = model.rotations.get_rotation(100.0, int(cut.plate[0, j]), 101.0)
        v = pygplates.calculate_velocities([pygplates.PointOnSphere(cut.lat[j], cut.lon[j])], turn, 1.0,
                                           pygplates.VelocityUnits.cms_per_yr)[0]
        assert np.hypot(cut.along[0, j], cut.across[0, j]) == pytest.approx(v.get_magnitude(), rel=1e-6)


@pytest.mark.parametrize("dim, nx", [(2, 12), (3, 4)])
def test_three_ways_of_solving_give_the_same_flow(dim, nx):
    """T08 compares their speed, which means something only if they solve the same problem."""
    import gadopt_scaling_case as SC

    flows = {}
    for way in SC.WAYS:
        m = SC.build(nx, way, 1e4, dim)
        for _ in range(2):                      # the second solve of "once" uses the old factors
            m["stokes"].solve()
        flows[way] = m["stokes"].solution.subfunctions[0].dat.data_ro.copy()
    size = np.abs(flows["direct"]).max()
    assert size > 1.0
    for way in ("iterative", "once"):
        assert np.abs(flows[way] - flows["direct"]).max() < 1e-3 * size


def test_a_value_at_a_corner_is_the_mean_of_its_cells():
    """Whatever the numbering of the cells, a jump is met half way."""
    import gadopt_rift_case as RC

    mesh = fd.UnitSquareMesh(4, 2, quadrilateral=True)
    x = fd.SpatialCoordinate(mesh)[0]
    P1 = fd.FunctionSpace(mesh, "CG", 1)
    at = fd.Function(P1).interpolate(x).dat.data_ro
    jump = fd.Function(fd.FunctionSpace(mesh, "DG", 0)).interpolate(fd.conditional(x < 0.5, 1e4, 1.0))
    left, on = at < 0.4, np.abs(at - 0.5) < 1e-9
    for log, middle in ((False, 0.5 * (1e4 + 1.0)), (True, 1e2)):
        f = RC.at_corners(jump, P1, log=log).dat.data_ro
        assert f[left] == pytest.approx(1e4) and f[on] == pytest.approx(middle)
        assert f[~left & ~on] == pytest.approx(1.0)


@pytest.mark.parametrize("script, options", [
    ("gadopt_rift_case.py", ["--nx", 32, "--ny", 16, "--thermal"]),
    ("gadopt_orogen_case.py", ["--nx", 32, "--ny", 16, "--melt", "ramp"]),
])
def test_two_processes_give_the_same_model_as_one(script, options, tmp_path):
    """Dividing a model changes who computes what, and nothing in what comes out."""
    import json
    import os
    import subprocess

    # This process has joined MPI, on its own, and says so in its environment. A new
    # mpiexec that finds those entries takes itself for a part of that and gives up.
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PMI_", "PRTE_"))}
    runs = []
    for launcher in ([], ["mpiexec", "-n", "2"]):
        out, record = (tmp_path / f"{len(launcher)}{ext}" for ext in (".npz", ".json"))
        done = subprocess.run([*launcher, sys.executable, TOOLS / script, *map(str, options), "--steps", "3",
                               "--dt-max", "4e-3", "--out", out, "--history", record],
                              capture_output=True, text=True, env=clean)
        assert done.stdout.count("RESULT ") == 1, done.stderr[-2000:]
        steps = json.loads(record.read_text(encoding="utf-8"))
        runs.append((np.load(out), steps if isinstance(steps, list) else steps["steps"]))
    (one, record), (two, other) = runs
    assert len(record) == len(other) == 3
    assert sorted(one.files) == sorted(two.files)
    for name in one.files:
        room = 1e-5 * np.abs(one[name]).max() + 1e-12
        assert np.abs(one[name] - two[name]).max() <= room, name
