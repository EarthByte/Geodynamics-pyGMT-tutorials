"""Tests of the exact answers for an annulus and of the sections through plates that need no plates."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from geodynkit import annulus as AN  # noqa: E402
from geodynkit import plates as PL  # noqa: E402


def test_conduction_passes_the_same_heat_through_every_circle():
    r = np.linspace(AN.RMIN, AN.RMAX, 2001)
    T = AN.conduction(r)
    assert T[0] == 1.0 and T[-1] == 0.0
    slope = -np.gradient(T, r)
    assert np.allclose((r * slope)[1:-1], (r * AN.conductive_flow(r))[1:-1], rtol=1e-6)
    assert np.ptp(r * AN.conductive_flow(r)) < 1e-12


@pytest.mark.parametrize("n", [3, 4, 7])
def test_driven_flow_solves_the_stokes_equations(n):
    """Mass, the vorticity equation and the conditions at the circles, by differences."""
    ra, h = 1e4, 1e-3
    u = AN.driven_flow(n, ra)
    r, th = np.meshgrid(np.linspace(1.35, 2.1, 7), np.linspace(0.05, 0.8, 5))

    def d(f, along):
        """Derivative of f(r, theta) along r (0) or theta (1)."""
        step = (h, 0.0) if along == 0 else (0.0, h)
        return lambda r, th: (f(r + step[0], th + step[1]) - f(r - step[0], th - step[1])) / (2 * h)

    def out(r, th):
        return u(r, th)[0]

    def around(r, th):
        return u(r, th)[1]

    size = np.abs(u(r, th)).max()
    mass = d(lambda r, th: r * out(r, th), 0)(r, th) / r + d(around, 1)(r, th) / r
    assert np.abs(mass).max() < 1e-4 * n * size

    def vorticity(r, th):
        return d(lambda r, th: r * around(r, th), 0)(r, th) / r - d(out, 1)(r, th) / r

    # Laplacian(vorticity) = ra / r dT/dtheta, with T = cos(n theta) / r
    lap = (d(lambda r, th: r * d(vorticity, 0)(r, th), 0)(r, th) / r
           + d(d(vorticity, 1), 1)(r, th) / r**2)
    assert np.allclose(lap, -ra * n * np.sin(n * th) / r**2, atol=2e-2 * ra * n)

    for edge in (AN.RMIN, AN.RMAX):
        angle = np.linspace(0.0, 1.0, 9)
        assert np.abs(out(edge, angle)).max() < 1e-9 * size
        shear = edge * d(lambda r, th: around(r, th) / r, 0)(np.full(9, edge), angle)
        assert np.abs(shear).max() < 1e-3 * size


def test_driven_flow_refuses_the_two_waves_it_has_no_powers_for():
    with pytest.raises(ValueError, match="3 or more"):
        AN.driven_flow(2, 1.0)


def test_units_go_into_the_model_and_the_rayleigh_number_is_that_of_the_mantle():
    """A plate at 5 cm/yr for 100 Myr moves 5000 km, in either set of units."""
    moved = PL.model_velocity(5.0) * PL.model_time(100.0)
    assert moved == pytest.approx(5000.0 / 2890.0, rel=1e-9)
    assert PL.rayleigh(1e22) == pytest.approx(5.3e6, rel=0.01)
    assert PL.rayleigh(1e21) == pytest.approx(10 * PL.rayleigh(1e22))


@pytest.mark.parametrize("pole", [(90.0, 0.0), (30.0, 300.0), (0.0, 0.0), (-45.0, 100.0)])
def test_a_great_circle_keeps_its_distance_from_its_pole(pole):
    theta = np.arange(0.0, 360.0, 10.0)
    points, along, up = PL.great_circle(theta, pole)
    assert np.allclose(points @ up, 0.0, atol=1e-12)
    assert np.allclose(np.linalg.norm(points, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(along, axis=1), 1.0)
    assert np.allclose(np.sum(points * along, axis=1), 0.0, atol=1e-12)
    # Along the circle, seen from the pole, is anticlockwise.
    assert np.allclose(np.cross(points, along), up)


def test_the_equator_starts_at_greenwich_and_goes_east():
    points, along, _ = PL.great_circle([0.0, 90.0])
    assert np.allclose(points, [[1, 0, 0], [0, 1, 0]], atol=1e-12)
    assert np.allclose(along[0], [0, 1, 0], atol=1e-12)


def test_boundaries_tell_a_ridge_from_a_trench():
    """Three plates: the middle one moves away from the first and into the third."""
    theta = np.arange(0.0, 360.0, 1.0)
    plate = np.where(theta < 100, 1, np.where(theta < 200, 2, 3))
    along = np.where(theta < 100, 0.0, np.where(theta < 200, 4.0, 0.5))
    cut = SimpleNamespace(age=np.array([10.0]), theta_deg=theta, plate=plate[None], along=along[None])
    b = PL.boundaries(cut, least=1.0)
    assert list(b.theta_deg) == [99.5, 199.5]          # the third to the first moves by 0.5: too slow to count
    assert list(b.rate) == [4.0, -3.5]
    assert list(PL.boundaries(cut, least=0.4).theta_deg) == [99.5, 199.5, 359.5]
