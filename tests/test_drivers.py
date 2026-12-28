"""
Verification tests for the G-ADOPT drivers in ``tools/``.

These need Firedrake and G-ADOPT, so they run in the container and are skipped
everywhere else — including the conda environment the CI workflow uses, which
has neither.

    docker run --rm -v $PWD:/work -w /work ghcr.io/earthbyte/geodyn-pygmt:0.1.2 \
        python3 -m pytest tests/test_drivers.py -q
"""

import pathlib
import sys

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


def test_rift_free_surface_is_loaded_with_the_surface_rock_density():
    """Topography must weigh what the rock at the surface weighs.

    G-ADOPT builds the surface load from the reference density contrast plus
    the interior buoyancy at the boundary, so the two have to add up to the
    density of the material that is actually there.
    """
    import gadopt_rift_case as RC

    RC.set_rate(0.25)
    model = RC.build(16, 8, free_surface=True, thermal=False)
    buoyancy_number = 9.81 * RC.H**2 / (RC.MU0 * RC.U0)
    top = gadopt.get_boundary_ids(model["mesh"]).top
    length = fd.assemble(fd.Constant(1.0) * fd.ds(top, domain=model["mesh"]))
    rock = fd.assemble(model["rho"] * fd.ds(top)) / length

    assert surface_load_density(model, buoyancy_number) == pytest.approx(rock, rel=1e-6)
    assert rock == pytest.approx(2700.0, abs=5.0)       # upper crust at the surface
