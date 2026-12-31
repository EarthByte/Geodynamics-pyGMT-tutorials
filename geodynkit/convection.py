"""
Thermal convection: Stokes coupled to the energy equation.

Non-dimensionalised in the standard way for the infinite-Prandtl Boussinesq
problem, so the whole system is governed by one number:

    Ra = rho g alpha Delta_T d^3 / (eta kappa)

In these units the box has unit depth, viscosity and thermal diffusivity are
1, temperature runs 0 (top) to 1 (bottom), and buoyancy enters as ``Ra * T``.
That makes the Blankenbach benchmark directly comparable, which is the point:
this module exists so students can reproduce a published number.

Temperature lives at cell centres, where the staggered Stokes grid holds
density. The energy equation is solved in finite-volume form: every cell gains
what flows in through its four faces and loses what flows out, by advection
with the face velocities the Stokes solve returns and by conduction. Heat
leaves one cell only by entering its neighbour, so none is created or lost
inside the box.
"""

import numpy as np

from .stokes import StokesGrid, StokesOperator, solve_stokes, velocity_to_centres

__all__ = ["ConvectionModel", "heat_fluxes", "nusselt_number", "rms_velocity",
           "BLANKENBACH_1A", "BLANKENBACH_1B"]

#: Published steady-state values for Blankenbach et al. (1989) case 1a —
#: isoviscous, base-heated, Ra = 1e4, unit aspect ratio. The verification
#: target for the convection notebook.
BLANKENBACH_1A = {"Ra": 1e4, "Nu": 4.884409, "v_rms": 42.864947}

#: The same for case 1b, Ra = 1e5.
BLANKENBACH_1B = {"Ra": 1e5, "Nu": 10.534095, "v_rms": 193.21454}


def heat_fluxes(T, vx, vz, dx, dz, top=0.0, bottom=1.0):
    """Heat flux through every cell face: advection plus conduction.

    ``T`` is at cell centres, ``(nz, nx)``. ``vx`` and ``vz`` are the staggered
    velocities, ``(nz, nx+1)`` and ``(nz+1, nx)``, normal to the faces they sit
    on. Returns ``(qx, qz)`` with the shapes of ``vx`` and ``vz``, positive in
    the directions of increasing x and z (z is depth).

    The temperature carried through a face is the mean of the two cells either
    side of it; the conductive flux is minus their difference over the spacing.
    Top and bottom are held at ``top`` and ``bottom`` through a ghost cell that
    mirrors the first cell about the wall value, so the wall, half a cell from
    the first centre, is at exactly that temperature. The sides are insulating:
    the ghost cell copies its neighbour, and no heat is conducted through.
    """
    Tg = np.pad(np.asarray(T, dtype=float), 1, mode="edge")
    Tg[0, 1:-1] = 2.0 * top - Tg[1, 1:-1]
    Tg[-1, 1:-1] = 2.0 * bottom - Tg[-2, 1:-1]
    left, right = Tg[1:-1, :-1], Tg[1:-1, 1:]
    above, below = Tg[:-1, 1:-1], Tg[1:, 1:-1]
    qx = vx * 0.5 * (left + right) - (right - left) / dx
    qz = vz * 0.5 * (above + below) - (below - above) / dz
    return qx, qz


class ConvectionModel:
    """Non-dimensional 2-D thermal convection in a box of unit depth.

    Isoviscous by default; pass a callable ``viscosity(T)`` for a
    temperature-dependent rheology (Frank-Kamenetskii is one line). The
    Rayleigh number is then the one at the surface, where ``T = 0``.

    Boundary conditions follow the Blankenbach convention: isothermal top and
    bottom, insulating sides, free slip everywhere.

    Parameters
    ----------
    nx, nz : int
        Cells across and down.
    Ra : float
    viscosity : callable, optional
        ``viscosity(T)`` returning the viscosity at cell centres.
    bc : {"free-slip", "no-slip"}
    aspect : float
        Width of the box; its depth is 1.
    seed : int, optional
        If given, the starting perturbation is random noise from this seed
        instead of a single cell, so that the flow chooses its own planform.
    """

    def __init__(self, nx=48, nz=48, Ra=1e4, viscosity=None, bc="free-slip",
                 aspect=1.0, seed=None):
        self.grid = StokesGrid(nx, nz, float(aspect), 1.0)
        self.Ra = float(Ra)
        self.viscosity = viscosity
        self.bc = bc
        self.nx, self.nz = nx, nz

        self.x = self.grid.xc
        self.z = self.grid.zc
        self.time = 0.0
        self.step = 0
        self.rate = np.inf         # largest |dT/dt| of the last step
        self.history = []          # (time, Nu, v_rms)

        self.T = self.initial_temperature(seed=seed)
        # With one viscosity for the whole run the Stokes matrix never changes:
        # assemble and factorise it once.
        self._operator = (StokesOperator(self.grid, np.ones((nz, nx)), bc=bc)
                          if viscosity is None else None)
        self.solve_flow()

    def initial_temperature(self, amplitude=0.05, seed=None):
        """Conductive profile plus a perturbation.

        A clean sinusoidal perturbation makes the run reproducible and leads to
        the single cell the benchmark assumes. With a ``seed`` the perturbation
        is noise of the same amplitude.
        """
        X, Z = np.meshgrid(self.x, self.z)     # z is depth: 0 at top, 1 at bottom
        if seed is None:
            shape = np.cos(np.pi * X / self.grid.lx)
        else:
            shape = np.random.default_rng(seed).uniform(-1.0, 1.0, X.shape)
        return Z + amplitude * shape * np.sin(np.pi * Z)

    # ------------------------------------------------------------------
    def solve_flow(self):
        """One Stokes solve for the current temperature field.

        In non-dimensional form the buoyancy term is ``-Ra * T`` acting
        upwards; with z positive downwards we pass ``rho = -Ra * T`` and
        ``gz = 1``.
        """
        rho = -self.Ra * self.T
        if self._operator is not None:
            vx, vz, p = self._operator.solve(rho, gz=1.0)
        else:
            eta = np.asarray(self.viscosity(self.T), dtype=float)
            vx, vz, p = solve_stokes(self.grid, eta, rho, gz=1.0, bc=self.bc)
        self.vx, self.vz, self.p = vx, vz, p
        self.vxc, self.vzc = velocity_to_centres(self.grid, vx, vz)
        return self.vxc, self.vzc

    def stable_timestep(self):
        """Largest stable explicit step for the current flow.

        Two limits, for a scheme that takes advection and conduction in one
        forward step with centred differences (Hindmarsh et al., 1984):
        conduction alone allows ``1 / (2 (1/dx^2 + 1/dz^2))``, the limit of
        T02, and the centred advective flux is stable only while conduction
        outruns it, which needs ``dt < 2 / v^2``.
        """
        dx, dz = self.grid.dx, self.grid.dz
        v2 = float((self.vxc**2 + self.vzc**2).max())
        return min(0.5 / (1.0 / dx**2 + 1.0 / dz**2), 2.0 / max(v2, 1e-30))

    def timestep(self, safety=0.8):
        """Advance one step: move heat through every face with the current flow.

        The flow is the one implied by the temperature at the start of the
        step. Advection and conduction are evaluated from that same field and
        applied together, so once the field stops changing it satisfies the
        discrete steady equations exactly, whatever the timestep was.
        """
        dx, dz = self.grid.dx, self.grid.dz
        dt = safety * self.stable_timestep()
        qx, qz = heat_fluxes(self.T, self.vx, self.vz, dx, dz)
        dTdt = -(qx[:, 1:] - qx[:, :-1]) / dx - (qz[1:] - qz[:-1]) / dz

        self.T = self.T + dt * dTdt
        self.rate = float(np.abs(dTdt).max())
        self.time += dt
        self.step += 1
        self.solve_flow()
        self.history.append((self.time, self.nusselt(), self.v_rms()))
        return dt

    def run(self, max_steps=20000, tol=1e-4, report_every=None):
        """Integrate until steady state or ``max_steps``.

        Steady state is declared when the largest rate of change of
        temperature anywhere in the box falls below ``tol``. Returns the
        number of steps taken so far.
        """
        for _ in range(max_steps):
            self.timestep()
            if report_every and self.step % report_every == 0:
                print(f"step {self.step:5d}  t={self.time:.5f}  "
                      f"Nu={self.nusselt():.4f}  v_rms={self.v_rms():.3f}  "
                      f"dT/dt={self.rate:.3e}")
            if self.rate < tol:
                break
        return self.step

    # ------------------------------------------------------------------
    def nusselt(self, where="top"):
        """Mean heat flux through the top (or ``"bottom"``) boundary."""
        return nusselt_number(self.T, self.grid.dz, where=where)

    def v_rms(self):
        """Root-mean-square velocity over the box."""
        return rms_velocity(self.vx, self.vz)


def nusselt_number(T, dz, where="top", top=0.0, bottom=1.0):
    """Nusselt number: the mean conductive heat flux through a boundary.

    In these units pure conduction carries a flux of 1, so this is the flux
    itself. It is taken as the scheme takes it, from the wall temperature and
    the first cell centre half a cell away, which is the flux that actually
    enters or leaves the box in :func:`heat_fluxes`.
    """
    if where == "top":
        return float(np.mean(T[0] - top) / (0.5 * dz))
    if where == "bottom":
        return float(np.mean(bottom - T[-1]) / (0.5 * dz))
    raise ValueError("where must be 'top' or 'bottom'")


def rms_velocity(vx, vz):
    """Root-mean-square velocity over the box, from the staggered velocities.

    Each component is squared where the grid holds it. Summing over all the
    faces and dividing by the number of cells is the trapezoidal rule: the
    wall faces would count half, and the velocity through them is zero.
    """
    nz = vx.shape[0]
    nx = vz.shape[1]
    return float(np.sqrt((np.sum(vx**2) + np.sum(vz**2)) / (nz * nx)))
