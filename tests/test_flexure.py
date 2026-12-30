"""The bending plate, against solutions known in closed form."""

import numpy as np
import pytest

from geodynkit import flexure as FL

RHO_G = 3300.0 * FL.G


def test_line_load_on_an_unbroken_plate():
    """w0 exp(-x/a) (cos x/a + sin x/a), with a = (4 D / rho g)^(1/4), w0 = V a^3 / 8 D."""
    D, V = FL.rigidity(20.0), 5e12
    x = np.linspace(0.0, 2000.0, 4001)
    load = np.zeros_like(x)
    load[2000] = V / ((x[1] - x[0]) * 1e3)
    a = (4.0 * D / RHO_G) ** 0.25 / 1e3                     # km
    r = np.abs(x - 1000.0) / a
    exact = V * (a * 1e3) ** 3 / (8.0 * D) * np.exp(-r) * (np.cos(r) + np.sin(r)) / 1e3
    w = FL.deflection(x, load, D)
    assert np.abs(w - exact).max() < 0.005 * exact.max()
    # the plate rises pi a away from the load, by e^-pi of what it sinks under it
    away = x > 1000.0 + a
    assert x[away][np.argmin(w[away])] == pytest.approx(1000.0 + np.pi * a, abs=2.0)
    assert -w.min() / w.max() == pytest.approx(np.exp(-np.pi), rel=0.02)


def test_the_displaced_mantle_carries_the_whole_load():
    x = np.linspace(0.0, 400.0, 513)
    load = 1e8 * np.exp(-(((x - 150.0) / 20.0) ** 2))
    for push in (-3e13, 0.0, 3e13):
        w = FL.deflection(x, load, FL.rigidity(20.0), push)
        assert np.trapezoid(w, x) * 1e3 * RHO_G == pytest.approx(np.trapezoid(load, x))


def test_a_push_amplifies_and_at_its_limit_folds():
    """The wave that folds first has k^2 = N / 2D; its deflection grows as N nears 2 sqrt(D rho g)."""
    D = FL.rigidity(20.0)
    limit = FL.critical_push(D)
    k = np.sqrt(limit / (2.0 * D))
    x = np.linspace(0.0, 4 * np.pi / k, 1025) / 1e3
    wave = 1e7 * np.cos(k * x * 1e3)
    still = FL.deflection(x, wave, D).max()
    for part in (0.5, 0.9):
        assert FL.deflection(x, wave, D, part * limit).max() / still == pytest.approx(
            2.0 / (2.0 - 2.0 * part), rel=1e-6)
    assert FL.deflection(x, wave, D, -limit).max() < still          # a pull flattens
    with pytest.raises(ValueError, match="folds"):
        FL.deflection(x, wave, D, 1.01 * limit)


def test_a_soft_plate_floats_and_a_stiff_one_does_not_bend():
    x = np.linspace(0.0, 400.0, 401)
    bump = np.exp(-(((x - 200.0) / 30.0) ** 2))
    layers = [(6.0 * bump, 2700.0), (4.0 * bump, 2900.0)]
    floats = 6.0 * bump * (1 - 2700 / 3300) + 4.0 * bump * (1 - 2900 / 3300)
    assert np.allclose(FL.surface_of(x, layers, 1.0, 0.4), floats, atol=1e-6)
    stiff = FL.surface_of(x, layers, 1e35, 0.4)
    mean = np.trapezoid(floats, x) / 400.0                  # it can still sink as a whole
    assert np.allclose(stiff - stiff.mean(), 4.0 * bump - (4.0 * bump).mean(), atol=1e-3)
    assert np.trapezoid(stiff, x) / 400.0 == pytest.approx(mean)


@pytest.mark.parametrize("push", [-2e13, 0.0, 5e13])
def test_fit_finds_the_plate_it_was_given(push):
    x = np.linspace(0.0, 400.0, 513)
    layers = [(8.0 * np.exp(-(((x - 200.0) / 25.0) ** 2)), 2700.0),
              (5.0 * np.exp(-(((x - 190.0) / 35.0) ** 2)), 2900.0)]
    surface = FL.surface_of(x, layers, FL.rigidity(18.0), 0.55, push)
    plate = FL.fit_plate(x, surface, layers, push)
    assert plate.elastic_km == pytest.approx(18.0, rel=1e-3)
    assert plate.share == pytest.approx(0.55, abs=1e-3)
    assert plate.explained > 0.9999


def test_elastic_thickness_undoes_rigidity():
    assert FL.elastic_thickness(FL.rigidity(25.0)) == pytest.approx(25.0)
    assert FL.rigidity(20.0) == pytest.approx(4.98e22, rel=0.01)


def test_the_stack_of_a_strength_envelope():
    """One sheet is as stiff as itself, n equal ones n^(1/3) times as thick; and the sheets
    of a column add up to the depths at which it breaks."""
    from geodynkit import lithosphere as LI
    assert FL.stack([20.0]) == pytest.approx(20.0)
    assert FL.stack([10.0] * 8) == pytest.approx(20.0)
    assert FL.rigidity(FL.stack([12.0, 7.0])) == pytest.approx(
        FL.rigidity(12.0) + FL.rigidity(7.0))
    column = LI.scaled_column(35.0)
    env = LI.strength_envelope(np.linspace(0.0, 100.0, 2001), strain_rate=1e-15,
                               column=column, mode="shortening")
    sheets = LI.breaking_layers(env, column)
    assert sheets.size == 3 and (sheets > 1.0).all()
    assert all(h < layer.thickness_km for h, layer in zip(sheets, column))
    breaks = env["brittle_MPa"] < env["ductile_MPa"]
    assert sheets.sum() == pytest.approx(0.05 * breaks.sum())


def test_what_a_model_has_added_to_its_layers():
    from geodynkit import lithosphere as LI
    column = LI.scaled_column(35.0)
    x = np.linspace(0.0, 1.0, 5)
    fields = dict(topography_km=2.0 * x, upper_km=17.5 + x, moho_km=35.0 + 4.0 * x)
    (upper, light), (lower, heavy) = FL.thickening(fields, column)
    assert np.allclose(upper, 3.0 * x) and np.allclose(lower, 3.0 * x)
    assert (light, heavy) == (column[0].density, column[1].density)
