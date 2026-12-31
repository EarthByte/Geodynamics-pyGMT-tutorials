"""
Verification tests for the melting model and the 1-D thermal column.

As in ``test_solvers.py``, each test checks against something external: an
identity that must hold exactly, an analytical solution, or an energy budget.
"""

import numpy as np
import pytest

from geodynkit import column as CO
from geodynkit import lithosphere as LI
from geodynkit import melting as ME

MYR = CO.SECONDS_PER_MYR


# ------------------------------------------------------------- melt fraction
def test_cubic_melt_function_is_mckenzie_and_bickle():
    """The two published spellings of the cubic are the same polynomial."""
    theta = np.linspace(0.0, 1.0, 101)
    expanded = 2.0684 * theta - 4.0564 * theta**2 + 2.988 * theta**3
    assert np.max(np.abs(ME.CRUST._f(theta) - expanded)) < 1e-12
    assert ME.CRUST._f(np.array(0.0)) == pytest.approx(0.0, abs=1e-12)
    assert ME.CRUST._f(np.array(1.0)) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(ME.CRUST._f(theta)) > 0)          # monotonic


def test_crustal_melt_fraction_reference_values():
    """Onset near 700 degC, a tenth at 750 degC, capped at 0.3 (1 GPa)."""
    P = 1.0e9
    celsius = lambda c: c + 273.15                           # noqa: E731
    assert ME.CRUST.T_solidus(P) - 273.15 == pytest.approx(720.0, abs=0.5)
    assert ME.CRUST.T_liquidus(P) - 273.15 == pytest.approx(1260.0, abs=0.5)
    assert ME.CRUST.fraction(celsius(700), P) == 0.0
    assert ME.CRUST.fraction(celsius(750), P) == pytest.approx(0.103, abs=2e-3)
    assert ME.CRUST.fraction(celsius(800), P) == pytest.approx(0.227, abs=2e-3)
    assert ME.CRUST.fraction(celsius(900), P) == pytest.approx(0.3)   # the cap


def test_melt_derivatives_match_finite_differences():
    P = 0.8e9
    T = np.linspace(900.0, 1500.0, 61)
    h = 1e-3
    fd_T = (ME.CRUST.fraction(T + h, P) - ME.CRUST.fraction(T - h, P)) / (2 * h)
    # Skip the two kinks (solidus, cap), where a centred difference straddles
    # a jump in slope and neither one-sided value is "the" derivative.
    Ts = ME.CRUST.T_solidus(P)
    T_cap = T[np.argmax(ME.CRUST.fraction(T, P) >= ME.CRUST.cap)]
    smooth = (np.abs(T - Ts) > 1.0) & (np.abs(T - T_cap) > 15.0)
    assert np.max(np.abs(fd_T - ME.CRUST.dfraction_dT(T, P))[smooth]) < 1e-9

    hp = 1e3
    fd_P = (ME.CRUST.fraction(T, P + hp) - ME.CRUST.fraction(T, P - hp)) / (2 * hp)
    assert np.max(np.abs(fd_P - ME.CRUST.dfraction_dP(T, P))[smooth]) < 1e-16


def test_feedback_factors():
    M = np.array([0.0, 0.15, 0.25, 0.30, 0.5])
    f = ME.CRUST.viscosity_factor(M)
    assert f[0] == 1.0 and f[1] == 1.0
    assert f[2] == pytest.approx(0.334, abs=1e-3)   # linear in viscosity: a cliff
    assert f[3] == pytest.approx(1e-3) and f[4] == pytest.approx(1e-3)
    g = ME.CRUST.viscosity_factor(M, form="log-ramp")
    assert g[2] == pytest.approx(10 ** (-2.0), rel=1e-9)
    assert ME.CRUST.density_factor(0.3) == pytest.approx(1.0 - 0.039)
    # Beaumont et al. (2004): creep value at 700 degC, 1e19 Pa s from 750 degC.
    eta = ME.temperature_window_viscosity(1e21, np.array([950.0, 998.15, 1100.0]))
    assert eta[0] == 1e21 and eta[2] == 1e19
    assert eta[1] == pytest.approx(0.5 * (1e21 + 1e19))


def test_no_melt_model_never_melts():
    T = np.linspace(273.0, 2000.0, 50)
    assert np.all(ME.NO_MELT.fraction(T, 1e9) == 0.0)
    assert np.all(ME.NO_MELT.effective_heat_capacity(T, 1e9) == 1000.0)


# ----------------------------------------------------------------- latent heat
def test_heating_clock_with_and_without_latent_heat():
    """700 -> 800 degC at 1 GPa under 2 microW/m3: 4.3 Myr dry, 7.2 Myr melting."""
    args = (973.15, 1073.15, 1.0e9, 2e-6)
    assert ME.heating_time(*args, model=ME.NO_MELT) / MYR == pytest.approx(4.28, abs=0.02)
    assert ME.heating_time(*args) / MYR == pytest.approx(7.20, abs=0.03)


def test_column_with_no_gradient_follows_the_heating_clock():
    """An insulated, uniform column is the zero-dimensional clock."""
    n, P = 20, np.full(20, 1.0e9)
    z = CO.cell_centres(10.0, n)
    t_melt = ME.heating_time(973.15, 1073.15, 1.0e9, 2e-6)
    nt = 400
    h = CO.evolve_column(np.full(n, 973.15), z, t_melt / nt, nt,
                         conductivity=1e-12, heat_production=2e-6, density=2700.0,
                         T_top=973.15, q_bottom=0.0, melt=ME.CRUST, pressure=P)
    assert h.T[-1].mean() == pytest.approx(1073.15, abs=0.05)
    # The secant iteration stops after four passes, so the books balance to the
    # accuracy of that iteration (measured: 1.6e-5), not to rounding error.
    assert abs(h.budget_error[-1]) < 1e-4


def test_mushy_zone_similarity_constant():
    """Reference case of the two-zone solution."""
    lam, ratio = ME.mushy_zone_lambda(873.15, 1173.15, 973.15, 1473.15, 3e5)
    assert ratio == pytest.approx(0.625)
    assert lam == pytest.approx(0.79838, abs=1e-5)
    assert [ME.stefan_lambda(s) for s in (1.0, 2.0)] == pytest.approx(
        [0.620, 0.801], abs=1e-3)


@pytest.mark.parametrize("scheme, front_tol, budget_tol",
                         [("lagged", 2e-3, 2e-2), ("secant", 2e-3, 1e-4)])
def test_melting_front_matches_similarity_solution(scheme, front_tol, budget_tol):
    """The solidus isotherm must advance as 2 lambda sqrt(kappa_m t).

    The similarity solution is exact for an effective heat capacity with a
    linear melt law, so this tests the latent-heat implementation itself. Both
    schemes find the front; only the secant form also balances the books.
    """
    law = ME.MeltModel(name="test", solidus=(973.15, 0.0, 0.0),
                       liquidus=(1473.15, 0.0, 0.0), law="linear", cap=1.0)
    rho, cp, k, n, nt = 2700.0, 1000.0, 2.5, 240, 200
    z = CO.cell_centres(60.0, n)
    h = CO.evolve_column(np.full(n, 873.15), z, MYR / nt, nt, conductivity=k,
                         heat_production=0.0, density=rho, cp=cp, T_top=1173.15,
                         T_bottom=873.15, melt=law, pressure=np.zeros(n),
                         scheme=scheme, save_every=nt)
    T_exact, X = ME.mushy_zone_temperature(z, MYR, k / (rho * cp), 873.15,
                                           1173.15, 973.15, 1473.15, 3e5)
    i = np.argmax(h.T[-1] < 973.15)
    X_num = np.interp(973.15, h.T[-1][i - 1:i + 1][::-1], z[i - 1:i + 1][::-1])
    assert X == pytest.approx(6.824e3, rel=1e-3)             # 1 Myr reference
    assert abs(X_num - X) / X < front_tol
    assert np.max(np.abs(h.T[-1] - T_exact)) < 0.5           # kelvin
    assert abs(h.budget_error[-1]) < budget_tol


def test_melt_mask_confines_melting_to_the_crust():
    """A crustal solidus must not melt the mantle, however hot the mantle is."""
    n = 40
    z = CO.cell_centres(40.0, n)
    crust = z < 20e3
    P = 2800.0 * 9.81 * z
    h = CO.evolve_column(np.full(n, 1100.0), z, 0.05 * MYR, 40, conductivity=2.5,
                         heat_production=2e-6, density=2800.0, T_top=1100.0,
                         T_bottom=1300.0, melt=ME.CRUST, pressure=P,
                         melt_mask=crust)
    assert h.melt[-1][crust].max() > 0.1          # the crust does melt
    assert np.all(h.melt[:, ~crust] == 0.0)       # the mantle never does
    assert h.T[-1][~crust].min() > ME.CRUST.T_solidus(P[~crust]).max()
    assert abs(h.budget_error[-1]) < 1e-4         # and the books still balance


# ------------------------------------------------------------------- the column
def test_column_relaxes_to_the_analytic_layered_geotherm():
    """Steady state must be ``lithosphere.geotherm`` — an independent solution."""
    col = LI.DEFAULT_COLUMN
    z = CO.cell_centres(100.0, 200)
    h = CO.evolve_column(np.full(z.size, 800.0), z, 50 * MYR, 200,
                         conductivity=CO.layer_values(z, col, "conductivity"),
                         heat_production=CO.layer_values(z, col, "heat_production"),
                         T_bottom=1613.0, save_every=200)
    assert np.max(np.abs(h.T[-1] - CO.steady_geotherm(z, col))) < 0.05
    assert abs(h.budget_error[-1]) < 1e-9     # no melting: conserves exactly


def test_thickening_doubles_the_heat_producing_crust():
    thick = CO.thicken(LI.DEFAULT_COLUMN, 2.0)
    assert [lay.thickness_km for lay in thick] == [40.0, 40.0, 120.0]
    z = CO.cell_centres(200.0, 400)
    production = CO.layer_values(z, thick, "heat_production").sum() * (z[1] - z[0])
    reference = sum(lay.heat_production * lay.thickness_km * 1e3
                    for lay in LI.DEFAULT_COLUMN)
    assert production == pytest.approx(2.0 * reference)


# ------------------------------------------------------- thicken and incubate
def test_unthickened_column_stays_in_steady_state():
    """Factor 1 is no experiment at all: the geotherm must not move."""
    h, layers = CO.incubate(LI.DEFAULT_COLUMN, 1.0, 40.0, n=200, dt_myr=1.0)
    assert [lay.thickness_km for lay in layers] == [20.0, 20.0, 60.0]
    assert np.max(np.abs(h.T[-1] - h.T[0])) < 0.05


def test_thickened_crust_is_colder_first_and_hotter_later():
    """England & Thompson's result: cold on thickening, then self-heating."""
    ref = LI.DEFAULT_COLUMN
    h, layers = CO.incubate(ref, 2.0, 80.0, n=400, dt_myr=0.5)
    before = CO.steady_geotherm(h.z[h.z < 100e3], ref)
    after = h.T[0][h.z < 100e3]
    assert np.all(after < before - 1.0)               # colder at every depth
    moho = np.argmin(np.abs(h.z - 80e3))              # the Moho is now at 80 km
    assert h.T[-1][moho] > h.T[0][moho] + 50.0        # and it warms from within


def test_a_stretched_column_is_hot_first_and_cold_later():
    """Stretching by two brings every rock up to half its depth with the heat it had."""
    ref, beta = LI.scaled_column(35.0), 2.0
    h, layers = CO.incubate(ref, 1.0 / beta, 400.0, mantle="no root", n=400, dt_myr=1.0)
    z = h.z
    assert [lay.thickness_km for lay in layers] == [8.75, 8.75, 82.5]
    geotherm = CO.steady_geotherm(np.minimum(z * beta, 100e3), ref)
    assert np.allclose(h.T[0], np.minimum(geotherm, 1613.0), atol=1e-6)
    assert np.all(h.T[0][z > 50e3] == 1613.0)
    # In the end it is a plate with half the crust and half of its heat production, so
    # it is colder than the one it was made of, and never colder than its own balance.
    assert np.allclose(h.T[-1], CO.steady_geotherm(z, layers), atol=2.0)
    moho = np.array([np.interp(17.5e3, z, T) for T in h.T])
    assert np.all(np.diff(moho) < 0.0)
    assert np.all(h.T[-1][z < 90e3] < CO.steady_geotherm(z, ref)[z < 90e3])


def test_losing_the_root_heats_the_crust_faster():
    ref = LI.DEFAULT_COLUMN
    kept, _ = CO.incubate(ref, 1.5, 40.0, mantle="root", n=300, dt_myr=0.5)
    gone, layers = CO.incubate(ref, 1.5, 40.0, mantle="no root", n=300, dt_myr=0.5)
    assert sum(lay.thickness_km for lay in layers) == pytest.approx(100.0)
    moho_kept = np.argmin(np.abs(kept.z - 60e3))
    moho_gone = np.argmin(np.abs(gone.z - 60e3))
    assert gone.T[-1][moho_gone] > kept.T[-1][moho_kept] + 50.0
    with pytest.raises(ValueError, match="no room"):
        CO.incubate(ref, 2.5, 1.0, mantle="no root")


def test_only_the_fertile_layer_melts():
    from dataclasses import replace
    hot = (replace(LI.UPPER_CRUST, heat_production=3e-6),
           replace(LI.LOWER_CRUST, heat_production=1e-6), LI.MANTLE_LITHOSPHERE)
    h, layers = CO.incubate(hot, 2.0, 60.0, mantle=0.03, melt=ME.CRUST,
                            fertile=("upper crust",), n=200, dt_myr=0.5)
    assert [lay.name for lay in layers] == ["upper crust", "lower crust"]
    upper = h.z < 40e3
    assert h.melt[-1][upper].max() > 0.05
    assert np.all(h.melt[:, ~upper] == 0.0)
    assert abs(h.budget_error[-1]) < 1e-4
    with pytest.raises(ValueError, match="no layer called"):
        CO.incubate(hot, 2.0, 1.0, melt=ME.CRUST, fertile=("middle crust",))


# ------------------------------------------------ a plate defined by its Moho
def test_plate_geotherm_hits_the_moho_temperature_and_the_adiabat():
    col = LI.scaled_column(35.0)
    z = np.linspace(0.0, 200.0, 2001)
    for T_moho_c, lab_expected in ((450.0, 126.0), (550.0, 97.0), (700.0, 73.0), (900.0, 54.0)):
        T, info = LI.plate_geotherm(z, T_moho_c + 273.15, col)
        assert np.interp(35.0, z, T) == pytest.approx(T_moho_c + 273.15, abs=0.5)
        assert T.max() == pytest.approx(1613.0)                 # capped at the adiabat
        assert np.all(np.diff(T) >= 0.0)
        assert info["lithosphere_km"] == pytest.approx(lab_expected, abs=1.5)
        # below the lithosphere the mantle is the same in every case
        assert T[z > info["lithosphere_km"] + 1.0].min() == pytest.approx(1613.0)


def test_plate_geotherm_matches_the_pinned_base_when_the_plate_fills_the_column():
    """A plate exactly as thick as the column is the old parameterisation."""
    col = LI.scaled_column(35.0)
    q0 = LI.heat_flow_for_base_temperature(1613.0, col)
    T_moho = float(LI.geotherm(35.0, col, surface_heat_flow=q0))
    z = np.linspace(0.0, 100.0, 201)
    T, info = LI.plate_geotherm(z, T_moho, col)
    assert info["lithosphere_km"] == pytest.approx(100.0, abs=1e-6)
    assert info["surface_heat_flow"] == pytest.approx(q0, rel=1e-12)
    assert np.max(np.abs(T - LI.geotherm(z, col, surface_heat_flow=q0))) < 1e-9


def test_plate_geotherm_refuses_an_impossibly_cold_moho():
    with pytest.raises(ValueError, match="negative"):
        LI.plate_geotherm(50.0, 350.0, LI.scaled_column(35.0))


def test_a_channel_lets_through_what_poiseuille_says():
    """h^3 / 12 eta for one viscosity, whatever strong rock surrounds the channel; and with
    two viscosities, the flow of the velocity profile integrated by hand."""
    z = CO.cell_centres(70.0, 1400)
    inside = (z > 40e3) & (z < 55e3)
    eta = np.where(inside, 1e19, 1e35)
    assert CO.channel(z, eta) == pytest.approx(15e3**3 / (12.0 * 1e19), rel=1e-4)
    # eta u' = p' (z - z0), u = 0 at both walls: integrate u over the layer
    eta = np.where(z < 48e3, 3e19, 1e19)[inside]
    zi, dz = z[inside], z[1] - z[0]
    z0 = np.sum(zi / eta) / np.sum(1.0 / eta)
    u = np.cumsum((zi - z0) / eta) * dz
    assert abs(u[-1]) < 1e-9 * abs(u).max()
    assert -np.sum(u) * dz == pytest.approx(CO.channel(zi, eta), rel=2e-3)
