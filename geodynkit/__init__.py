"""
geodynkit — a small, readable library of geodynamic solvers and pyGMT plotting
helpers for the Geodynamics-pyGMT teaching notebook suite.

Design rules, in priority order:

1. **Readable beats fast.** Every solver should be followable line by line
   against the governing equation. Where a vectorised form obscures the
   physics, the loop stays.
2. **NumPy and SciPy only.** No compiled extensions and no MPI. What needs
   more, pyGMT for the figures and pyGPlates for the plates, is imported by the
   functions that use it, so the solvers work without either.
3. **Plain arrays out.** Every solver returns numpy arrays on a regular grid,
   because that is exactly what pyGMT wants.

What is in it:

    diffusion, advection   one process at a time, in one and two dimensions
    stokes, markers        slow viscous flow, and particles that it carries
    convection             flow and heat together
    convection3d           the same in three dimensions, wave by wave
    lithosphere            the strength of rock: friction, creep, geotherms
    column, melting        heat, melt and channel flow in one column of rock
    flexure                an elastic plate that bends under a load
    sandbox                wedges of sand: the theory, and a solver that builds them
    annulus, plates        exact answers for an annulus; plates along a slice
    plotting               the figures, in pyGMT and matplotlib
    explore                figures with sliders, for a lecture or for play
    launch                 running the models of ``tools/`` side by side
    checks                 what a notebook does when one of its checks fails

Conventions used throughout:
    * fields are shaped ``(nz, nx)``, in three dimensions ``(nz, ny, nx)``
    * ``x`` is horizontal, increasing right
    * ``z`` is DEPTH, positive DOWNWARDS, ``z = 0`` at the surface
    * velocities ``(vx, vz)`` share that frame, so ``vz > 0`` is downwards
"""

__version__ = "0.1.0.dev0"

from . import checks  # noqa: F401
from . import plotting  # noqa: F401
from . import diffusion  # noqa: F401
from . import advection  # noqa: F401
from . import stokes  # noqa: F401
from . import markers  # noqa: F401
from . import convection  # noqa: F401
from . import convection3d  # noqa: F401
from . import lithosphere  # noqa: F401
from . import melting  # noqa: F401
from . import column  # noqa: F401
from . import flexure  # noqa: F401
from . import sandbox  # noqa: F401
from . import annulus  # noqa: F401
from . import plates  # noqa: F401
from . import launch  # noqa: F401
from . import explore  # noqa: F401

checks.watch()              # in a notebook; does nothing in a script

__all__ = [
    "checks",
    "plotting",
    "diffusion",
    "advection",
    "stokes",
    "markers",
    "convection",
    "convection3d",
    "lithosphere",
    "melting",
    "column",
    "flexure",
    "sandbox",
    "annulus",
    "plates",
    "launch",
    "explore",
]
