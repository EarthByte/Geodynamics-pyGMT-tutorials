"""
Verification tests for geodynkit.

These are not smoke tests. Each one checks the solver against something
external — an analytic solution, a published benchmark, or an invariant that
must hold exactly — because a geodynamic code that runs without crashing and
produces a plausible-looking picture is the single most common way to be wrong.
"""

import numpy as np
import pytest

from geodynkit.advection import advect_1d, courant_dt
from geodynkit.convection import (
    BLANKENBACH_1A,
    ConvectionModel,
    heat_fluxes,
    nusselt_number,
)
from geodynkit.diffusion import (
    diffusion_stability_dt,
    gaussian_analytic_1d,
    solve_1d_explicit,
    solve_1d_implicit,
    solve_2d_explicit,
    solve_2d_implicit,
)
from geodynkit.markers import MarkerSet, markers_to_grid
from geodynkit.stokes import (
    StokesGrid,
    centre_to_corner,
    manufactured_solution,
    solve_stokes,
    velocity_to_centres,
)


# ---------------------------------------------------------------- diffusion
def test_diffusion_matches_analytic_gaussian():
    """A diffusing Gaussian must follow sqrt(w^2 + 4 kappa t)."""
    nx, L, kappa = 401, 20.0, 0.5
    x = np.linspace(-L / 2, L / 2, nx)
    dx = x[1] - x[0]
    T0 = gaussian_analytic_1d(x, 0.0, kappa, width=1.0)

    dt = 0.4 * dx**2 / (2 * kappa)
    nsteps = 400
    hist = solve_1d_explicit(T0, kappa, dx, dt, nsteps, bc=("neumann", "neumann"))
    expected = gaussian_analytic_1d(x, nsteps * dt, kappa, width=1.0)

    assert np.max(np.abs(hist[-1] - expected)) < 2e-3


def test_explicit_scheme_refuses_unstable_timestep():
    x = np.linspace(0, 1, 51)
    dx = x[1] - x[0]
    with pytest.raises(ValueError, match="stability limit"):
        solve_1d_explicit(np.sin(np.pi * x), 1.0, dx, dt=dx**2, nsteps=1)


def test_implicit_is_stable_at_large_timestep():
    """Backward Euler must stay bounded where the explicit scheme would blow up."""
    x = np.linspace(0, 1, 51)
    dx = x[1] - x[0]
    T0 = np.sin(np.pi * x)
    hist = solve_1d_implicit(T0, 1.0, dx, dt=50 * dx**2, nsteps=50)
    assert np.all(np.isfinite(hist))
    assert hist[-1].max() <= T0.max() + 1e-12       # no spurious growth
    assert hist[-1].max() < 0.5 * T0.max()          # it did actually diffuse


def _hot_block(nz=41, nx=61):
    T = np.zeros((nz, nx))
    T[15:25, 20:40] = 100.0
    return T


def test_implicit_2d_conserves_heat_between_insulating_walls():
    """With no fixed side nothing can leave: the heat content, counted with half
    weight on the walls and a quarter at the corners, must not change. A wall
    that leaks shows here at once, however plausible the field looks."""
    T0 = _hot_block()
    weight = np.ones_like(T0)
    weight[[0, -1], :] *= 0.5
    weight[:, [0, -1]] *= 0.5
    T = solve_2d_implicit(T0, 1.0, 1.0, 1.0, dt=200.0, nsteps=50, fixed=())
    assert (weight * T).sum() == pytest.approx((weight * T0).sum(), rel=1e-12)
    # ... and given long enough it ends uniform, at the mean it started with
    assert T == pytest.approx((weight * T0).sum() / weight.sum(), abs=1e-6)


def test_implicit_2d_leaves_a_steady_state_alone():
    """A linear profile between two fixed sides is steady; insulating walls
    beside it must not disturb it, at any timestep."""
    z = np.linspace(0.0, 1.0, 31)
    T0 = np.repeat((273.0 + 1300.0 * z)[:, None], 41, axis=1)
    T = solve_2d_implicit(T0, 1.0, 1.0 / 30, 1.0 / 30, dt=10.0, nsteps=3,
                          fixed=("top", "bottom"))
    assert np.abs(T - T0).max() < 1e-6


def test_implicit_2d_agrees_with_explicit_at_a_small_timestep():
    T0 = _hot_block()
    dt = 0.4 * diffusion_stability_dt(1.0, 1.0, 1.0, safety=1.0)
    explicit = solve_2d_explicit(T0, 1.0, 1.0, 1.0, dt, 200, fixed=("top", "bottom"))
    implicit = solve_2d_implicit(T0, 1.0, 1.0, 1.0, dt, 200, fixed=("top", "bottom"))
    assert np.abs(implicit - explicit).max() < 0.01 * T0.max()


# ---------------------------------------------------------------- advection
def _square_wave(nx=200):
    dx = 1.0 / nx
    return dx, np.where(np.abs(np.arange(nx) * dx - 0.3) < 0.1, 1.0, 0.0)


def test_ftcs_is_unstable_even_below_the_courant_limit():
    """Accuracy and stability are different properties — the lesson of rung 03.

    FTCS is second-order accurate in space and unconditionally unstable for
    pure advection. At Courant 0.5 it grows by eight orders of magnitude in
    200 steps.
    """
    dx, C0 = _square_wave()
    dt = courant_dt(1.0, dx, cfl=0.5)
    ftcs = advect_1d(C0, 1.0, dx, dt, 200, scheme="ftcs")[-1]
    assert ftcs.max() > 1e3 * C0.max()


def test_upwind_is_monotone_but_lax_wendroff_overshoots():
    """First order buys monotonicity; second order buys ripples."""
    dx, C0 = _square_wave()
    dt = courant_dt(1.0, dx, cfl=0.5)
    up = advect_1d(C0, 1.0, dx, dt, 200, scheme="upwind")[-1]
    lw = advect_1d(C0, 1.0, dx, dt, 200, scheme="lax_wendroff")[-1]

    assert up.min() >= -1e-12 and up.max() <= 1.0 + 1e-12   # no new extrema
    assert lw.min() < -0.05                                  # undershoot
    assert lw.max() > 1.05                                   # overshoot


def test_upwind_is_diffusive():
    """A Gaussian loses ~18% of its peak in 400 upwind steps, purely numerically."""
    nx = 200
    dx = 1.0 / nx
    x = np.arange(nx) * dx
    C0 = np.exp(-((x - 0.3) ** 2) / 0.01)
    dt = courant_dt(1.0, dx, cfl=0.5)
    up = advect_1d(C0, 1.0, dx, dt, 400, scheme="upwind")[-1]
    assert 0.7 < up.max() < 0.9 * C0.max()


def test_semi_lagrangian_equals_upwind_below_courant_one():
    """Not a bug — a fact worth teaching.

    Semi-Lagrangian advection with linear interpolation and Courant <= 1 traces
    the departure point less than one cell back, so the interpolation weights
    are exactly the upwind coefficients. The two schemes are identical to
    machine precision. Their behaviour only diverges above Courant 1.
    """
    dx, C0 = _square_wave()
    dt = courant_dt(1.0, dx, cfl=0.5)
    up = advect_1d(C0, 1.0, dx, dt, 100, scheme="upwind")[-1]
    sl = advect_1d(C0, 1.0, dx, dt, 100, scheme="semi_lagrangian")[-1]
    assert np.allclose(up, sl, rtol=1e-12, atol=1e-14)


def test_semi_lagrangian_survives_above_courant_one():
    """This is why real geodynamic codes use it: no Courant restriction."""
    dx, C0 = _square_wave()
    dt = courant_dt(1.0, dx, cfl=3.0)
    sl = advect_1d(C0, 1.0, dx, dt, 200, scheme="semi_lagrangian")[-1]
    up = advect_1d(C0, 1.0, dx, dt, 200, scheme="upwind")[-1]

    assert sl.min() >= -1e-12 and sl.max() <= 1.0 + 1e-12    # still bounded
    assert up.max() > 1e6                                     # upwind has died


# ------------------------------------------------------------------- Stokes
def _manufactured_errors(n, box, contrasts, corners):
    """RMS errors in velocity and pressure of one manufactured-solution solve."""
    grid = StokesGrid(n, n, *box)
    exact = manufactured_solution(grid, contrast_x=contrasts[0], contrast_z=contrasts[1])
    vx, vz, p = solve_stokes(
        grid, exact["eta_c"], np.zeros((n, n)), gz=0.0,
        fx_c=exact["fx"], fz_c=exact["fz"], bc="free-slip",
        eta_n=exact["eta_n"] if corners == "exact" else None,
    )
    ev = np.sqrt(np.mean((vx - exact["vx"]) ** 2) + np.mean((vz - exact["vz"]) ** 2))
    ep = np.sqrt(np.mean(((p - p.mean()) - (exact["p"] - exact["p"].mean())) ** 2))
    return ev, ep


@pytest.mark.parametrize("box, contrasts, corners", [
    ((1.0, 1.0), (1.0, 1.0), "exact"),        # constant viscosity, square cells
    ((2.0, 1.0), (1e3, 1e3), "exact"),        # viscosity gradients, shear, dx != dz
    ((2.0, 1.0), (1e3, 1e3), "averaged"),     # ... with corner viscosity from the centres
])
def test_stokes_converges_at_second_order(box, contrasts, corners):
    """Manufactured solution: doubling resolution must cut both errors ~4x.

    In a square box the manufactured flow has no shear strain rate, and at
    constant viscosity no term with a viscosity gradient is exercised. The
    wide box with a viscosity rising a thousandfold each way covers both.
    """
    coarse, fine = (_manufactured_errors(n, box, contrasts, corners) for n in (16, 32))
    for name, c, f in zip(("velocity", "pressure"), coarse, fine):
        rate = np.log2(c / f)
        assert rate > 1.9, f"{name} converges at order {rate:.2f}, expected 2"


def test_manufactured_body_force_matches_a_symbolic_derivation():
    """The body force is derived by hand in the library; redo it with a CAS."""
    sympy = pytest.importorskip("sympy")
    x, z = sympy.symbols("x z")
    lx, lz, eta0, cx, cz = 2.0, 1.0, 3.0, 50.0, 400.0
    kx, kz = sympy.pi / lx, sympy.pi / lz
    psi = sympy.sin(kx * x) * sympy.sin(kz * z)
    vx, vz = sympy.diff(psi, z), -sympy.diff(psi, x)
    eta = eta0 * sympy.exp(sympy.log(cx) * x / lx + sympy.log(cz) * z / lz)
    pressure = eta * sympy.cos(kx * x) * sympy.cos(kz * z)
    sxx, szz = 2 * eta * sympy.diff(vx, x), 2 * eta * sympy.diff(vz, z)
    sxz = eta * (sympy.diff(vx, z) + sympy.diff(vz, x))
    fx = sympy.diff(pressure, x) - sympy.diff(sxx, x) - sympy.diff(sxz, z)
    fz = sympy.diff(pressure, z) - sympy.diff(sxz, x) - sympy.diff(szz, z)

    grid = StokesGrid(12, 7, lx, lz)
    made = manufactured_solution(grid, eta=eta0, contrast_x=cx, contrast_z=cz)
    points = {"fx": np.meshgrid(grid.xn, grid.zc), "fz": np.meshgrid(grid.xc, grid.zn),
              "p": np.meshgrid(grid.xc, grid.zc), "eta_n": np.meshgrid(grid.xn, grid.zn)}
    for name, expr in (("fx", fx), ("fz", fz), ("p", pressure), ("eta_n", eta)):
        ref = sympy.lambdify((x, z), expr, "numpy")(*points[name])
        assert np.abs(made[name] - ref).max() < 1e-12 * np.abs(ref).max(), name


def _flow_at_rest(scaling, n=48):
    """Largest velocity, cm/yr, in a 500 km box of uniform rock under gravity."""
    grid = StokesGrid(n, n, 500e3, 500e3)
    vx, vz, _ = solve_stokes(grid, np.full((n, n), 1e21), np.full((n, n), 3300.0),
                             gz=9.81, scaling=scaling)
    return max(np.abs(vx).max(), np.abs(vz).max()) * 365.25 * 24 * 3600 * 100


def test_hydrostatic_case_produces_no_flow():
    """Uniform density and viscosity: the exact answer is v = 0 everywhere.

    The pressure gradient has to cancel gravity, and what survives the
    cancellation is spurious flow. With every row of the matrix divided by its
    largest entry that is round-off.
    """
    assert _flow_at_rest("rows") < 1e-10


def test_an_unbalanced_matrix_moves_a_box_at_rest():
    """The two scalings T04 warns against, on the problem whose answer is zero.

    One divisor per type of equation leaves the pinned rows far out of scale
    and returns a flow of geological size; the coefficients as assembled
    return an absurd one. Neither raises. Bounds are loose: the numbers are
    round-off amplified, and differ between machines.
    """
    assert _flow_at_rest("type") > 1e-4
    assert _flow_at_rest("none") > 1.0
    with pytest.raises(ValueError, match="scaling"):
        _flow_at_rest("columns")


def test_incompressibility_is_satisfied():
    n = 32
    grid = StokesGrid(n, n, 500e3, 500e3)
    rng = np.random.default_rng(0)
    eta = 10.0 ** rng.uniform(20, 23, (n, n))
    rho = rng.uniform(3200, 3400, (n, n))
    vx, vz, _ = solve_stokes(grid, eta, rho, gz=9.81)
    div = (vx[:, 1:] - vx[:, :-1]) / grid.dx + (vz[1:, :] - vz[:-1, :]) / grid.dz
    scale = max(np.abs(vx).max(), np.abs(vz).max()) / grid.dx
    assert np.abs(div).max() / scale < 1e-10


def test_stiff_block_behaves_rigidly():
    """A block 10^6 times stiffer than its surroundings must sink as one piece."""
    n, L = 40, 500e3
    grid = StokesGrid(n, n, L, L)
    X, Z = np.meshgrid(grid.xc, grid.zc)
    inside = (np.abs(X - L / 2) < L / 8) & (np.abs(Z - L / 4) < L / 8)

    eta = np.where(inside, 1e27, 1e21)
    rho = np.where(inside, 3300.0, 3200.0)
    vx, vz, _ = solve_stokes(grid, eta, rho, gz=9.81)
    vxc, vzc = velocity_to_centres(grid, vx, vz)

    inner = vzc[inside]
    assert inner.mean() > 0                                   # sinks (z is depth)
    assert inner.std() / abs(inner.mean()) < 0.1              # moves as one piece


# ---------------------------------------------------------------- markers
def test_averaging_schemes_agree_at_unit_contrast():
    """With one material, arithmetic/geometric/harmonic must be identical."""
    n, L = 20, 1.0
    grid = StokesGrid(n, n, L, L)
    swarm = MarkerSet.regular(L, L, n, n, per_cell=3, seed=0)
    values = np.full(len(swarm), 1e21)
    out = [
        markers_to_grid(swarm.x, swarm.z, values, grid.xc, grid.zc, average=a)
        for a in ("arithmetic", "geometric", "harmonic")
    ]
    assert np.allclose(out[0], out[1], rtol=1e-12)
    assert np.allclose(out[0], out[2], rtol=1e-12)


def test_harmonic_average_is_bounded_by_arithmetic():
    n, L = 20, 1.0
    grid = StokesGrid(n, n, L, L)
    swarm = MarkerSet.regular(L, L, n, n, per_cell=3, seed=0)
    swarm.set_phase_where(swarm.x > L / 2, 1)
    values = swarm.property_map([1e21, 1e27])
    ari, geo, har = (markers_to_grid(swarm.x, swarm.z, values, grid.xc, grid.zc, average=a)
                     for a in ("arithmetic", "geometric", "harmonic"))
    assert np.all(har <= geo * (1 + 1e-9)) and np.all(geo <= ari * (1 + 1e-9))


def test_corner_viscosity_takes_the_three_means():
    """Corners from centres: equal for a uniform field, ordered across a jump."""
    assert np.allclose(centre_to_corner(np.full((4, 5), 3e21), "harmonic"), 3e21, rtol=1e-12)
    jump = np.where(np.arange(6)[None, :] < 3, 1e21, 1e27) * np.ones((4, 1))
    ari, geo, har = (centre_to_corner(jump, a) for a in ("arithmetic", "geometric", "harmonic"))
    assert ari.shape == (5, 7)
    assert np.all(har <= geo * (1 + 1e-12)) and np.all(geo <= ari * (1 + 1e-12))
    on_the_jump = (slice(None), 3)                      # corners between the two materials
    assert np.allclose(ari[on_the_jump], 0.5 * (1e21 + 1e27))
    assert np.allclose(geo[on_the_jump], 1e24)
    assert np.allclose(har[on_the_jump], 2.0 / (1e-21 + 1e-27))
    with pytest.raises(KeyError):
        centre_to_corner(jump, "median")


def test_block_sinks_fastest_with_the_harmonic_mean():
    """The ordering every marker code reports, and T05 measures: the weaker the
    mean, the smaller the stiff body and the faster it sinks."""
    n, L = 32, 500e3
    grid = StokesGrid(n, n, L, L)
    swarm = MarkerSet.regular(L, L, n, n, per_cell=3, seed=0)
    swarm.set_phase_where((np.abs(swarm.x - L / 2) < L / 8) & (np.abs(swarm.z - L / 4) < L / 8), 1)
    rho = markers_to_grid(swarm.x, swarm.z, swarm.property_map([3200.0, 3300.0]),
                          grid.xc, grid.zc)
    X, Z = np.meshgrid(grid.xc, grid.zc)
    block = (np.abs(X - L / 2) < L / 8) & (np.abs(Z - L / 4) < L / 8)
    speed = []
    for average in ("arithmetic", "geometric", "harmonic"):
        eta = markers_to_grid(swarm.x, swarm.z, swarm.property_map([1e21, 1e27]),
                              grid.xc, grid.zc, average=average)
        _, vz, _ = solve_stokes(grid, eta, rho, gz=9.81)
        speed.append(velocity_to_centres(grid, np.zeros((n, n + 1)), vz)[1][block].mean())
    assert 0 < speed[0] < speed[1] < speed[2] < 3 * speed[0]


# ------------------------------------------------------------- convection
def test_heat_budget_closes_for_any_field():
    """What a step adds to the box is what crossed its top and bottom.

    The fluxes are differences between neighbours, so this holds for any
    temperature and any velocity, balanced or not, to round-off.
    """
    rng = np.random.default_rng(3)
    model = ConvectionModel(nx=20, nz=12, Ra=3e4, aspect=1.5)
    model.T = rng.uniform(0.0, 1.0, model.T.shape)
    model.solve_flow()
    dx, dz = model.grid.dx, model.grid.dz
    start = model.T.copy()
    qx, qz = heat_fluxes(start, model.vx, model.vz, dx, dz)
    dt = model.timestep()
    gained = (model.T.sum() - start.sum()) * dx * dz
    through_walls = dt * (qz[0].sum() - qz[-1].sum()) * dx
    assert abs(gained - through_walls) < 1e-12 * abs(through_walls)
    assert np.abs(qx[:, [0, -1]]).max() < 1e-12
    # the wall fluxes are the Nusselt numbers the model reports (q is positive downwards)
    assert np.isclose(-qz[0].mean(), nusselt_number(start, dz))
    assert np.isclose(-qz[-1].mean(), nusselt_number(start, dz, where="bottom"))


def test_convection_steady_state_does_not_depend_on_the_timestep():
    """Advection and conduction are applied in one step from one field, so a
    field that has stopped changing solves the discrete steady equations."""
    steady = []
    for safety in (0.8, 0.4):
        model = ConvectionModel(nx=12, nz=12, Ra=BLANKENBACH_1A["Ra"])
        while model.rate > 1e-9 and model.step < 50000:
            model.timestep(safety=safety)
        assert model.rate <= 1e-9
        steady.append((model.nusselt(), model.nusselt("bottom"), model.v_rms()))
    assert np.allclose(steady[0], steady[1], rtol=1e-8)
    assert np.isclose(steady[0][0], steady[0][1], rtol=1e-8)     # heat in equals heat out


def test_blankenbach_richardson_extrapolation():
    """Two grids and the scheme's order must land on the published benchmark.

    Neither grid alone is within a tenth of a percent, and extrapolated at
    second order they are within a twentieth of that: the lesson of T06.
    """
    results = {}
    for n in (16, 32):
        model = ConvectionModel(nx=n, nz=n, Ra=BLANKENBACH_1A["Ra"])
        model.run(tol=1e-4)
        assert model.rate < 1e-4
        results[n] = np.array([model.nusselt(), model.v_rms()])
    published = np.array([BLANKENBACH_1A["Nu"], BLANKENBACH_1A["v_rms"]])
    alone = np.abs(results[32] / published - 1)
    extrapolated = np.abs((4 * results[32] - results[16]) / 3 / published - 1)
    assert np.all(alone > 1e-3) and np.all(alone < 1e-2)
    assert np.all(extrapolated < 2e-4), extrapolated


@pytest.mark.slow
def test_convection_converges_at_second_order():
    """Three grids, each twice as fine: the differences fall by four."""
    values = []
    for n in (16, 32, 64):
        model = ConvectionModel(nx=n, nz=n, Ra=BLANKENBACH_1A["Ra"])
        model.run(tol=1e-4)
        values.append((model.nusselt(), model.v_rms()))
    values = np.array(values)
    order = np.log2((values[1] - values[0]) / (values[2] - values[1]))
    assert np.all(order > 1.9) and np.all(order < 2.1), order


# ------------------------------------------------------- lithosphere setup
def test_geotherm_reaches_the_prescribed_basal_temperature():
    """Independent check on the Naliboff & Buiter (2015) thermal parameters.

    The surface heat flow, layer conductivities and radiogenic heat production
    are specified separately from the basal temperature boundary condition. If
    they are mutually consistent, integrating the conductive geotherm from the
    surface must land on that basal value. It does: 1613 K at 100 km.
    """
    from geodynkit.lithosphere import geotherm
    assert abs(float(np.atleast_1d(geotherm(100.0))[0]) - 1613.0) < 1.0


def test_columns_in_a_row_share_one_push():
    """One column after another: the same push on all, and rates that add up."""
    from dataclasses import replace

    from geodynkit import lithosphere as LI

    column = LI.scaled_column(35.0)
    z, x = np.linspace(0.0, 100.0, 1001), np.linspace(0.0, 200.0, 41)
    T = np.broadcast_to(LI.geotherm(z, column, surface_heat_flow=LI.heat_flow_for_base_temperature(1613.0, column))[:, None],
                        (z.size, x.size))
    speed, damper = 0.5e-2 / (365.25 * 86400), 3e21
    rate = speed / 200e3

    # A plate that is the same everywhere is as strong as its envelope and shortens evenly.
    env = LI.strength_envelope(z, strain_rate=rate, column=column, temperature=T[:, 0], mode="shortening", damper=damper)
    whole = np.trapezoid(env["strength_MPa"] * 1e6, z * 1e3)
    push, rates = LI.columns_in_a_row(x, z, T, 17.5, 35.0, speed, column, damper=damper)
    assert push == pytest.approx(whole, rel=2e-3)
    assert np.allclose(rates, rate, rtol=1e-3)

    # Break the rock in a quarter of it: that quarter gives way, for less than the whole
    # plate would ask, and each column is as strong as its envelope says at its own rate.
    broken = np.abs(x - 100.0) <= 25.0
    push, rates = LI.columns_in_a_row(x, z, T, 17.5, 35.0, speed, column, plastic_strain=2.0 * broken, damper=damper)
    assert push < 0.75 * whole
    assert np.trapezoid(rates, x * 1e3) == pytest.approx(speed, rel=1e-6)
    assert rates[broken].min() > 5.0 * rates[~broken].max()
    for k in (2, 20):
        env = LI.strength_envelope(z, strain_rate=rates[k], column=column, temperature=T[:, k], mode="shortening",
                                   damper=damper, plastic_strain=2.0 * broken[k])
        assert np.trapezoid(env["strength_MPa"] * 1e6, z * 1e3) == pytest.approx(push, rel=1e-2)

    # A slab of rock two kilometres thick on some columns. They have to be pushed against
    # its potential energy as well, and what is left of the push is their strength: that of
    # a column with two more kilometres of upper crust, below the slab.
    upper, *below = column
    push, rates = LI.columns_in_a_row(x, z, T, 17.5, 35.0, speed, column, height_km=2.0 * broken, damper=damper)
    assert rates[broken].max() < rates[~broken].min()
    potential = 2700.0 * 9.81 * (2e3 * 100e3 + 0.5 * 2e3**2)
    env = LI.strength_envelope(z + 2.0, strain_rate=rates[20], mode="shortening", damper=damper, temperature=T[:, 20],
                               column=(replace(upper, thickness_km=19.5), *below))
    assert push - potential == pytest.approx(np.trapezoid(env["strength_MPa"] * 1e6, z * 1e3), rel=0.03)


def test_strength_envelope_has_three_layer_structure():
    """A continental strength envelope must show brittle tops and ductile bases.

    Getting this wrong is the classic way to build a lithosphere model that
    runs happily and deforms nothing like real rock.
    """
    from geodynkit.lithosphere import strength_envelope
    e = strength_envelope(strain_rate=1e-15)
    d, brittle_governs = e["depth_km"], e["brittle_MPa"] < e["ductile_MPa"]

    assert brittle_governs[d < 5].all()            # near-surface is brittle
    transitions = np.where(np.diff(brittle_governs.astype(int)) != 0)[0]
    assert len(transitions) >= 3, "expected crustal and mantle BDTs"
    assert 5 < d[transitions[0]] < 20              # upper-crustal BDT
    assert e["strength_MPa"].max() > 100           # a real strength peak


def test_flow_laws_are_the_published_ones():
    """The layers' prefactors, against two set-ups that use the same laws.

    ASPECT's continental-extension cookbook lists the three prefactors, in the
    same form as here; Beaumont et al. (2004, their Table 1) write wet
    quartzite as eta = B e^((1-n)/n) exp(Q/nRT) with B = 2.92e6 Pa s^(1/4). A slip
    in the units or in the change from a laboratory cylinder to invariants
    shows up here and nowhere else: a model with the wrong constant runs just
    as happily.
    """
    from geodynkit.lithosphere import LOWER_CRUST, MANTLE_LITHOSPHERE, UPPER_CRUST
    for layer, published in ((UPPER_CRUST, 8.57e-28), (LOWER_CRUST, 7.13e-18),
                             (MANTLE_LITHOSPHERE, 6.51e-16)):
        assert layer.prefactor == pytest.approx(published, rel=2e-3)
    B = 0.5 * UPPER_CRUST.prefactor ** (-1.0 / UPPER_CRUST.stress_exponent)
    assert B == pytest.approx(2.92e6, rel=2e-3)


def test_laboratory_prefactor_reproduces_the_experiment():
    """Squeeze a cylinder: the invariant law must return its axial strain rate."""
    from geodynkit.lithosphere import laboratory_prefactor
    A, n, stress = 1.1e-4, 4.0, 80.0                    # MPa^-n/s, -, MPa
    axial = A * stress**n
    e = np.diag([axial, -axial / 2.0, -axial / 2.0])     # incompressible cylinder
    s = np.diag([2.0, -1.0, -1.0]) / 3.0 * stress * 1e6  # its deviatoric stress, Pa
    second = lambda t: np.sqrt(0.5 * (t * t).sum())
    assert laboratory_prefactor(A, n) * second(s)**n == pytest.approx(second(e))


@pytest.mark.parametrize("mode, sign", [("extension", -1.0), ("shortening", 1.0)])
def test_strength_envelope_is_what_the_models_support(mode, sign):
    """The envelope and the viscosity the models use must be the same rock.

    In plane strain the differential stress is 4 eta e. With eta the weaker of
    creep and yielding, as the solver takes it, that has to be the envelope at
    every depth where the viscosity is inside its limits. The pressure that goes
    into the friction is the one the solver would find: the vertical stress is
    the weight of the rock above, whichever way the lithosphere is loaded.
    """
    from geodynkit import lithosphere as LI
    rate = 1e-15
    e = LI.strength_envelope(strain_rate=rate, mode=mode)
    vertical = e["pressure"] - 0.5 * sign * e["strength_MPa"] * 1e6
    assert np.allclose(vertical, e["weight"])
    bounds = np.cumsum([l.thickness_km for l in LI.DEFAULT_COLUMN])
    layer = np.minimum(np.searchsorted(bounds, e["depth_km"], side="right"), 2)
    eta = np.array([LI.effective_viscosity(LI.DEFAULT_COLUMN[k], T, rate, P, weight=W)
                    for k, T, P, W in zip(layer, e["temperature"], e["pressure"], e["weight"])])
    inside = (eta > 1.001e18) & (eta < 0.999e26)
    assert inside.mean() > 0.9
    # Where rock creeps the friction it would have at this pressure is out of
    # reach, and the other way round, so the minimum picks the right one.
    assert np.allclose((4.0 * eta * rate / 1e6)[inside], e["strength_MPa"][inside])


def test_rock_is_three_times_as_strong_pushed_as_pulled():
    """With 30 degrees of friction the ratio is (1 + sin phi) / (1 - sin phi) = 3."""
    from geodynkit import lithosphere as LI
    pulled, pushed = (LI.strength_envelope(mode=m) for m in ("extension", "shortening"))
    assert np.allclose(pushed["brittle_MPa"] / pulled["brittle_MPa"], 3.0)
    assert np.allclose(pushed["ductile_MPa"], pulled["ductile_MPa"])
    with pytest.raises(ValueError):
        LI.strength_envelope(mode="static")


def test_half_width_of_known_profiles():
    """Even stretching, one shear zone, two of them, and shortening."""
    from geodynkit.lithosphere import half_width
    x = np.linspace(0.0, 200.0, 401)
    even = np.interp(x, [0, 200], [-1, 1])
    assert half_width(x, even) == pytest.approx(100.0)
    zone = lambda at, width: np.interp(x, [at - width / 2, at + width / 2], [0, 1])
    assert half_width(x, zone(120.0, 20.0)) == pytest.approx(10.0)
    assert half_width(x, zone(50.0, 10.0) + zone(150.0, 10.0)) == pytest.approx(10.0)
    assert half_width(x, -zone(120.0, 20.0)) == pytest.approx(10.0)    # shortening
    # a block that moves back against the trend does not count as deforming
    backwards = zone(60.0, 20.0) - 0.3 * zone(100.0, 10.0) + 0.3 * zone(140.0, 60.0)
    assert half_width(x, backwards) < 15.0


def test_dislocation_creep_is_non_newtonian():
    """n ~ 4 means an order of magnitude in strain rate is ~3/4 in viscosity."""
    from geodynkit.lithosphere import UPPER_CRUST, dislocation_creep_viscosity
    e1 = dislocation_creep_viscosity(UPPER_CRUST, 700.0, 1e-15)
    e2 = dislocation_creep_viscosity(UPPER_CRUST, 700.0, 1e-14)
    assert e2 < e1
    n = UPPER_CRUST.stress_exponent
    assert np.isclose(e1 / e2, 10.0 ** ((n - 1) / n), rtol=1e-6)


def test_strain_weakening_is_bounded_and_monotone():
    from geodynkit.lithosphere import strain_weakening_factor as w
    assert w(0.0) == 1.0 and w(0.4) == 1.0          # below the onset
    assert np.isclose(w(2.0), 0.25)                 # fully weakened
    assert w(0.5) > w(1.0) > w(1.5) - 1e-12         # monotone through it
