"""The three-dimensional convection model of T22, against everything that can be known about it."""

import numpy as np
import pytest

from geodynkit.convection3d import (BUSSE_1A, ConvectionModel3D, LayeredStokes, spectrum_by_depth,
                                    wall_refined_faces)
from geodynkit.stokes import StokesGrid, StokesOperator


def layers(z):
    """A viscosity with a jump and a slope."""
    return np.where(np.asarray(z) > 0.4, 30.0, 1.0) * np.exp(np.asarray(z))


@pytest.mark.parametrize("viscosity", [None, layers])
@pytest.mark.parametrize("turned", [False, True])
def test_a_field_without_a_third_dimension_gives_the_flow_of_the_2d_solver(viscosity, turned):
    nx, nz, length = 24, 16, 1.7
    faces = wall_refined_faces(nz)
    centres = 0.5 * (faces[1:] + faces[:-1])
    T = np.random.default_rng(1).random((nz, nx))
    of = (lambda z: np.ones_like(z)) if viscosity is None else viscosity
    flat = StokesOperator(StokesGrid(nx, nz, length, 1.0), np.repeat(of(centres)[:, None], nx, 1),
                          eta_n=np.repeat(of(faces)[:, None], nx + 1, 1))
    vx, vz, _ = flat.solve(-1e4 * T, gz=1.0)
    if turned:                                       # the same field, varying along y instead
        u, v, w = LayeredStokes(5, nx, faces, 0.9, length, viscosity).solve(1e4 * np.repeat(T[:, :, None], 5, 2))
        along, across, down = v[:, :, 0], u, w[:, :, 0]
    else:
        u, v, w = LayeredStokes(nx, 5, faces, length, 0.9, viscosity).solve(1e4 * np.repeat(T[:, None, :], 5, 1))
        along, across, down = u[:, 0], v, w[:, 0]
    size = np.abs(vx).max()
    assert np.abs(along - vx).max() < 1e-11 * size
    assert np.abs(down - vz).max() < 1e-11 * size
    assert np.abs(across).max() < 1e-11 * size


def test_one_wave_against_its_exact_solution():
    """cos(kx x) cos(ky y) sin(pi z) drives vz = -Ra k2 / (k2 + pi^2)^2 times itself, between free-slip walls."""
    length, width, error = 1.3, 0.8, []
    kx, ky = np.pi / length, 2 * np.pi / width
    k2 = kx**2 + ky**2
    for n in (12, 24):
        s = LayeredStokes(n, n, wall_refined_faces(n), length, width)
        x, y = (np.arange(n) + 0.5) * s.dx, (np.arange(n) + 0.5) * s.dy
        wave = np.cos(kx * x)[None, None] * np.cos(ky * y)[None, :, None]
        _, _, vz = s.solve(1e3 * wave * np.sin(np.pi * s.zc)[:, None, None])
        exact = -1e3 * k2 / (k2 + np.pi**2) ** 2 * wave * np.sin(np.pi * s.zf)[:, None, None]
        error.append(np.abs(vz - exact).max() / np.abs(exact).max())
    assert error[1] < 0.02
    assert np.log2(error[0] / error[1]) == pytest.approx(2.0, abs=0.15)


@pytest.mark.parametrize("bc", ["free-slip", "no-slip"])
def test_what_flows_into_a_cell_flows_out(bc):
    faces = wall_refined_faces(20, 4.0)
    s = LayeredStokes(12, 9, faces, 1.3, 0.8, layers, bc)
    vx, vy, vz = s.solve(1e5 * np.random.default_rng(2).random((20, 9, 12)))
    net = np.diff(vx, axis=2) / s.dx + np.diff(vy, axis=1) / s.dy + np.diff(vz, axis=0) / s.dz[:, None, None]
    assert np.abs(net).max() < 1e-11 * np.abs(vx).max() / s.dx
    for wall in (vx[:, :, [0, -1]], vy[:, [0, -1]], vz[[0, -1]]):
        assert not wall.any()


def test_a_rigid_wall_drags_and_a_free_one_does_not():
    faces, T = wall_refined_faces(24), np.random.default_rng(3).random((24, 8, 8))
    fast = [np.sqrt(np.mean(LayeredStokes(8, 8, faces, bc=bc).solve(1e4 * T)[0][0] ** 2))
            for bc in ("free-slip", "no-slip")]
    assert fast[1] < 0.5 * fast[0]


@pytest.mark.parametrize("bc, critical, k", [("free-slip", 657.511, np.pi / np.sqrt(2)), ("no-slip", 1707.762, 3.117)])
def test_convection_sets_in_at_the_right_rayleigh_number(bc, critical, k):
    """Below it a small disturbance dies, above it the disturbance grows. Values: Chandrasekhar (1961)."""
    growth = []
    for factor in (0.98, 1.02):
        m = ConvectionModel3D(16, 4, 32, critical * factor, length=np.pi / k, width=0.4, bc=bc)
        wave = 1e-6 * np.cos(k * m.x)[None, None] * np.sin(np.pi * m.z)[:, None, None]
        m.restart(m.z[:, None, None] + np.repeat(wave, 4, axis=1))
        m.run(until=0.05)                            # long enough to take on the shape that grows
        before = m.v_rms(), m.time
        m.run(until=0.10)
        growth.append(np.log(m.v_rms() / before[0]) / (m.time - before[1]))
    assert growth[0] < 0.0 < growth[1]


def test_no_heat_is_lost_or_made_on_the_way():
    m = ConvectionModel3D(10, 8, 12, 1e5, 1.4, 1.1, layers, heating=7.0, refine=3.0, seed=4)
    m.restart(np.random.default_rng(5).random(m.T.shape))
    volume = m.flow.dz[:, None, None] / (m.nx * m.ny)
    assert (m.trend() * volume).sum() == pytest.approx(7.0 - m.nusselt() + m.nusselt("bottom"), rel=1e-10)


def test_a_layer_heated_from_within_gives_off_what_it_makes():
    m = ConvectionModel3D(8, 8, 16, 100.0, heating=5.0, heat_from_below=False)      # too small to convect
    m.run(until=3.0)
    assert m.nusselt() == pytest.approx(5.0, rel=1e-3)
    exact = 5.0 * (m.z - 0.5 * m.z**2)                                              # conduction
    assert m.T.mean(axis=(1, 2)) == pytest.approx(exact, abs=0.01)


def test_the_benchmark_of_busse_et_al():
    """Two coarse grids and one extrapolation, as T06 does in two dimensions."""
    found = {}
    for n in (16, 24):
        m = ConvectionModel3D(n, round(0.625 * n), n, BUSSE_1A["Ra"], BUSSE_1A["length"], BUSSE_1A["width"],
                              bc="no-slip")
        roll = 0.2 * np.cos(np.pi * m.x / m.length)[None, :] + 0.05 * np.cos(np.pi * m.y / m.width)[:, None]
        m.restart(m.z[:, None, None] + np.sin(np.pi * m.z)[:, None, None] * roll)
        m.run(tol=1e-2)
        assert m.nusselt("bottom") == pytest.approx(m.nusselt(), rel=1e-4)
        found[n] = np.array([m.nusselt(), m.v_rms()])
    better = found[24] + (found[24] - found[16]) / (1.5**2 - 1.0)
    assert better == pytest.approx([BUSSE_1A["Nu"], BUSSE_1A["v_rms"]], rel=2e-3)


def test_refined_faces_run_from_wall_to_wall():
    even, fine = wall_refined_faces(20), wall_refined_faces(200, 4.0)
    assert np.diff(even) == pytest.approx(np.full(20, 0.05))
    assert fine[0] == 0.0 and fine[-1] == pytest.approx(1.0)
    size = np.diff(fine)
    assert size[100] / size[0] == pytest.approx(4.0, rel=0.05)
    assert size == pytest.approx(size[::-1])
    with pytest.raises(ValueError):
        wall_refined_faces(10, 0.5)


def test_a_spectrum_keeps_the_variance_and_finds_the_wavelength():
    x, y = (np.arange(64) + 0.5) / 16, (np.arange(48) + 0.5) / 16
    T = np.random.default_rng(6).random((3, 48, 64))
    wavelength, amplitude = spectrum_by_depth(T, 4.0, 3.0)
    assert (amplitude**2).sum(axis=1) == pytest.approx(T.var(axis=(1, 2)), rel=1e-9)
    wave = np.cos(np.pi * x)[None, :] * np.ones((48, 1))                             # wavelength 2
    _, amplitude = spectrum_by_depth(wave[None], 4.0, 3.0)
    peak = wavelength[amplitude[0].argmax()]
    assert 2.0 / 1.2 < peak < 2.0 * 1.2


def test_planes_and_slices_are_cut_where_they_say():
    m = ConvectionModel3D(12, 10, 16, length=1.5, width=1.2, refine=3.0)
    m.restart(m.z[:, None, None] + 0.1 * m.x[None, None, :] + 0.01 * m.y[None, :, None])     # linear: exact
    assert m.plane("T", 0.4) == pytest.approx(0.4 + 0.1 * m.x[None, :] + 0.01 * m.y[:, None])
    depths = np.linspace(0.1, 0.9, 5)
    assert m.slice(0.5, depths) == pytest.approx(depths[:, None] + 0.1 * m.x[None, :] + 0.005)
    assert m.slice(0.5, depths, x=np.array([0.7])) == pytest.approx(depths[:, None] + 0.075)
    ends = m.slice(0.5, np.array([0.0, 1.0]))
    assert ends[0] == pytest.approx(0.0) and ends[1] == pytest.approx(1.0)
    assert np.abs(m.plane("vz", 0.0)).max() == 0.0 and np.abs(m.plane("vz", 0.5)).max() > 0.0
