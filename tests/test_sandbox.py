"""The sandbox of T20: Dahlen's critical wedge, and the solver that builds one."""

import numpy as np
import pytest
from scipy.optimize import brentq

from geodynkit.sandbox import Sandbox, critical_slope, experiment, rides, triangle


# ---------------------------------------------------------------- theory
@pytest.mark.parametrize("friction,base,dip", [(30, 10, 0), (30, 25, 0), (40, 12, 5), (20, 15, 3), (35, 5, 2)])
def test_a_critical_wedge_fails_everywhere_and_slides_on_its_base(friction, base, dip):
    """Built up from the stress in the sand, without the formula that ``critical_slope`` solves."""
    sine, slope = np.sin(np.radians(friction)), critical_slope(friction, base, dip)

    def shear_over_normal(angle):
        """On a plane at this angle to the largest stress, in sand that fails: the Mohr circle."""
        return sine * np.sin(2 * angle) / (1 - sine * np.cos(2 * angle))

    # Planes along the surface carry the weight above them: their shear stress is tan(slope) times
    # the normal stress. That gives the direction of the largest stress, and the base has the rest.
    steepest = 0.5 * np.arccos(sine)                     # where the ratio is largest
    if slope >= 0:
        to_surface = brentq(lambda a: shear_over_normal(a) - np.tan(np.radians(slope)), 0, steepest)
    else:
        to_surface = -brentq(lambda a: shear_over_normal(a) - np.tan(np.radians(-slope)), 0, steepest)
    assert shear_over_normal(to_surface + np.radians(slope + dip)) == pytest.approx(np.tan(np.radians(base)), rel=1e-9)


def test_the_slope_that_a_comparison_of_codes_was_held_against():
    assert critical_slope(31, 14) == pytest.approx(4.8, abs=0.06)              # Buiter et al. (2016), fig. 12


def test_a_base_must_be_weaker_than_the_sand():
    with pytest.raises(ValueError):
        critical_slope(20, 25)


def test_a_triangle_stands_for_itself():
    x = np.linspace(0, 20, 4001)
    slope, length = triangle(x, np.maximum(1.5 - 0.1 * x, 0))
    assert slope == pytest.approx(np.degrees(np.arctan(0.1)), rel=1e-5) and length == pytest.approx(15, rel=1e-5)


# ---------------------------------------------------------------- the solver
def test_an_even_strain_is_found_on_crooked_cells():
    """The patch test: velocities that are linear in space, prescribed all around, come out linear inside."""
    x = np.linspace(0, 3, 7)
    box = Sandbox(3, (6, 4), cohesion=1e9, stiff=1.0, damper=0.0, surface=1 + 0.3 * np.sin(2.5 * x) + 0.1 * x)
    exact = box.xy @ np.array([[0.3, -0.7], [0.4, -0.3]])           # u = 0.3 x + 0.4 y, v = -0.7 x - 0.3 y
    node = np.arange(len(exact)).reshape(box.columns, box.rows)
    around = np.zeros_like(exact, dtype=bool)
    around[np.concatenate([node[0], node[-1], node[:, 0], node[:, -1]])] = True
    box.hold(around, exact)
    box.settle(30, tol=0)
    assert np.abs(box.v - exact).max() < 1e-9


@pytest.mark.parametrize("friction", [15, 30, 45])
def test_evenly_squeezed_sand_pushes_back_with_rankines_force(friction):
    box = Sandbox(4, (12, 6), friction=friction, base=0, damper=0).settle(80, tol=0)
    sine = np.sin(np.radians(friction))
    assert 2 * box.push == pytest.approx((1 + sine) / (1 - sine), rel=1e-6)
    assert box.on_base.sum() == pytest.approx(box.area.sum(), rel=1e-9)


def test_a_wedge_that_slides_is_pushed_with_the_friction_on_its_base():
    slope = np.tan(np.radians(12))
    x = np.linspace(0, 5, 41)
    box = Sandbox(5, (40, 6), base=10, wall=0, surface=np.maximum(1 - slope * x, 0.02)).settle(200)
    assert box.push == pytest.approx(box.mu_base * box.area.sum(), rel=0.01)
    inside = ~box.fixed.any(axis=1)
    assert np.abs(box.force[inside]).max() < 2e-3 * box.push, "nothing pushes on the sand from inside"


@pytest.mark.parametrize("base", [10, 20])
def test_a_flat_wedge_breaks_and_a_steep_one_rides_along(base):
    critical = critical_slope(30, base)
    assert rides(0.93 * critical, base=base, cells=(80, 6)) < 0.1
    assert rides(1.07 * critical, base=base, cells=(80, 6)) > 0.9


@pytest.mark.parametrize("base,dip", [(15, 0), (20, 4)])
def test_a_wedge_finds_the_critical_slope_by_itself(base, dip):
    run = experiment(10, stages=(4, 10), base=base, dip=dip, length=22, cells=(66, 6))
    slope = run.slope[run.time > 5].mean()                          # measured from the sheet
    assert slope == pytest.approx(critical_slope(30, base, dip) + dip, rel=0.15)
    assert [stage.time for stage in run.stages] == pytest.approx([4, 10])
    for stage in run.stages:
        assert np.trapezoid(stage.height - 1, stage.x) == pytest.approx(stage.time, rel=1e-9)
        assert np.abs(np.diff(stage.height) / np.diff(stage.x)).max() < 1.01 * np.tan(np.radians(30))


def test_the_rain_takes_what_the_budget_says():
    k, until = 0.3, 12
    run = experiment(until, stages=(until,), base=20, rain=k, length=18, cells=(54, 6))
    relief = np.trapezoid(run.stages[0].height - 1, run.stages[0].x)
    assert relief + run.eroded == pytest.approx(until, rel=1e-9)
    assert relief == pytest.approx((1 - np.exp(-k * until)) / k, rel=0.03)


def test_the_grains_keep_to_the_sand_and_show_its_layers():
    box = Sandbox(18, (54, 6), base=20)
    stage, = box.run(6, stages=(6,))
    surface = np.interp(box.grain_x, box.x, box.height)
    assert (box.grain_y >= 0).all() and (box.grain_y <= surface).all()
    assert len(box.grain_x) * box.spacing**2 == pytest.approx(box.area.sum(), rel=0.02)
    x, y = np.linspace(16, 17.5, 30), np.linspace(0.02, 0.98, 25)
    assert np.abs(stage.layers(x, y) - y[:, None]).max() < 0.05     # flat in front of the wedge
    assert np.isnan(stage.layers(x, [1.2])).all() and np.isnan(stage.strain_rate(x, [1.2])).all()
    assert stage.strain_rate(x, y).max() < 0.05 < np.nanmax(stage.strain_rate(np.linspace(0, 6, 60), y))


def test_a_box_that_is_too_short_says_so():
    with pytest.raises(RuntimeError, match="too short"):
        Sandbox(6, (18, 4), base=10).run(10)
