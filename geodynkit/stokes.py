"""
2-D incompressible Stokes flow with variable viscosity, on a staggered grid.

This is the heart of the library. Everything above it (falling block,
Rayleigh-Taylor, thermal convection) is this solver plus a transport equation.

Governing equations, in the infinite-Prandtl limit that applies to the mantle:

    d/dx_j ( 2 eta eps_ij ) - dP/dx_i + rho g_i = 0        (momentum)
    dv_i/dx_i = 0                                          (continuity)

Staggered ("MAC") layout for a domain of ``nx`` by ``nz`` cells. Staggering is
not decoration: colocating all unknowns at the same points admits a
checkerboard pressure mode, and this arrangement is the standard cure.

      vz(i,j)          vz at horizontal faces, shape (nz+1, nx)
    +----|----+
    |         |
 -- vx   P    vx --    vx at vertical faces, shape (nz, nx+1)
    |         |        P  at cell centres,    shape (nz, nx)
    +----|----+

Viscosity lives in two places, because the two terms of the deviatoric stress
tensor are evaluated at different points:

    eta_c : (nz, nx)     normal viscosity, at cell centres
    eta_n : (nz+1, nx+1) shear viscosity, at cell corners

Coordinate convention, as everywhere in geodynkit: ``z`` is depth, positive
downwards, so gravity is ``+g`` in z.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = [
    "StokesGrid",
    "StokesOperator",
    "solve_stokes",
    "centre_to_corner",
    "velocity_to_centres",
    "strain_rate_second_invariant",
    "manufactured_solution",
]


class StokesGrid:
    """Geometry and index bookkeeping for the staggered grid.

    Keeping every index calculation in one place is the difference between a
    solver a student can read and one they cannot.
    """

    def __init__(self, nx, nz, lx, lz):
        self.nx, self.nz = int(nx), int(nz)
        self.lx, self.lz = float(lx), float(lz)
        self.dx = self.lx / self.nx
        self.dz = self.lz / self.nz

        self.n_vx = self.nz * (self.nx + 1)
        self.n_vz = (self.nz + 1) * self.nx
        self.n_p = self.nz * self.nx
        self.ndof = self.n_vx + self.n_vz + self.n_p

        # Cell-centre coordinates (where P, eta_c, rho and T live).
        self.xc = (np.arange(self.nx) + 0.5) * self.dx
        self.zc = (np.arange(self.nz) + 0.5) * self.dz
        # Corner / basic-node coordinates (where eta_n lives).
        self.xn = np.arange(self.nx + 1) * self.dx
        self.zn = np.arange(self.nz + 1) * self.dz

    # -- global degree-of-freedom indices --------------------------------
    def ivx(self, i, j):
        """Index of vx at row i (0..nz-1), face j (0..nx)."""
        return i * (self.nx + 1) + j

    def ivz(self, i, j):
        """Index of vz at face i (0..nz), column j (0..nx-1)."""
        return self.n_vx + i * self.nx + j

    def ip(self, i, j):
        """Index of P at cell (i, j)."""
        return self.n_vx + self.n_vz + i * self.nx + j

    def unpack(self, sol):
        """Split a solution vector into (vx, vz, P) arrays."""
        vx = sol[: self.n_vx].reshape(self.nz, self.nx + 1)
        vz = sol[self.n_vx : self.n_vx + self.n_vz].reshape(self.nz + 1, self.nx)
        p = sol[self.n_vx + self.n_vz :].reshape(self.nz, self.nx)
        return vx, vz, p

    def __repr__(self):
        return (f"StokesGrid(nx={self.nx}, nz={self.nz}, lx={self.lx:g}, "
                f"lz={self.lz:g}, ndof={self.ndof})")


def centre_to_corner(field_c, average="arithmetic"):
    """Average a cell-centred field (nz, nx) onto corners (nz+1, nx+1).

    Used to get the shear viscosity from the normal viscosity: each corner
    takes the mean of the four cells around it, the edge cells being repeated
    outwards. ``average`` is ``"arithmetic"``, ``"geometric"`` or
    ``"harmonic"``. For a smooth viscosity the arithmetic mean keeps the solver
    second order (T04). Where the viscosity jumps by orders of magnitude the
    three give different flows, and T05 measures by how much.
    """
    to, back = {
        "arithmetic": (lambda v: v, lambda v: v),
        "geometric": (np.log, np.exp),
        "harmonic": (np.reciprocal, np.reciprocal),
    }[average]
    nz, nx = field_c.shape
    padded = np.pad(to(np.asarray(field_c, dtype=float)), 1, mode="edge")
    return back(0.25 * (
        padded[:-1, :-1] + padded[:-1, 1:] + padded[1:, :-1] + padded[1:, 1:]
    ))[: nz + 1, : nx + 1]


class StokesOperator:
    """The Stokes matrix for one viscosity field, assembled and factorised once.

    ``solve_stokes`` builds one of these and solves a single right-hand side.
    Where the viscosity is the same from one solve to the next, as in the
    isoviscous convection of T06, the matrix is too: keep the operator, and
    each further solve costs two triangular substitutions.

    Parameters
    ----------
    grid : StokesGrid
    eta_c : (nz, nx) array
        Viscosity at cell centres.
    bc : {"free-slip", "no-slip"}
        Applied on all four walls. Walls are impermeable in both cases.
    eta_n : (nz+1, nx+1) array, optional
        Shear viscosity at corners. Defaults to ``centre_to_corner(eta_c)``.
    scaling : {"rows", "type", "none"}
        How the matrix is balanced before it is factorised. ``"rows"``, the
        default and the one to use, divides every row by its largest entry.
        The other two are there for T04 to show what an unbalanced system
        returns: ``"type"`` divides every momentum row by one number and every
        continuity row by another, the pinned rows among them, and ``"none"``
        factorises the coefficients as assembled.

    Notes
    -----
    Only the wall-*normal* velocities sit on the boundary in this layout, so
    only those are pinned. The tangential components live half a cell inside
    the domain and are handled with ghost-node relations folded into the
    interior stencil. Pinning whole boundary rows instead — a tempting
    shortcut — decouples the corner pressures and makes the matrix singular.
    """

    def __init__(self, grid, eta_c, bc="free-slip", eta_n=None, scaling="rows"):
        self.grid = grid
        self._assemble(grid, eta_c, bc, eta_n, scaling)

    def _assemble(self, grid, eta_c, bc, eta_n, scaling):
        nx, nz, dx, dz = grid.nx, grid.nz, grid.dx, grid.dz
        eta_c = np.asarray(eta_c, dtype=float)
        if eta_n is None:
            eta_n = centre_to_corner(eta_c)
        if bc not in ("free-slip", "no-slip"):
            raise ValueError("bc must be 'free-slip' or 'no-slip'")
        if scaling not in ("rows", "type", "none"):
            raise ValueError("scaling must be 'rows', 'type' or 'none'")
        noslip = bc == "no-slip"

        # ------------------------------------------------------------------
        # Scaling. In SI units a lithospheric problem has viscous coefficients of
        # order eta/h^2 ~ 1e13 in the same matrix as pressure-gradient and
        # continuity coefficients of order 1/h ~ 1e-4 and pinned rows holding a 1.
        # Factorised as it stands, that matrix returns velocities of 1e16 cm/yr
        # for a box of uniform rock, and no error. Two scalings are applied.
        #
        # Columns: the pressure unknown is P' = P / pscale, so that all unknowns
        # have coefficients of similar size. A direct solve with row pivoting
        # gives the same answer with or without it; it is here so that the matrix
        # can be read, and handed to an iterative solver.
        #
        # Rows: after assembly, each row is divided by its own largest entry. This
        # is the scaling the answer depends on.
        #
        # The geometric mean is the right reference viscosity here — with contrasts
        # of many decades the arithmetic mean is dominated by the stiffest phase.
        # ------------------------------------------------------------------
        h = min(dx, dz)
        eta_ref = float(np.exp(np.mean(np.log(np.clip(eta_c, 1e-300, None)))))
        pscale = 1.0 if scaling == "none" else eta_ref / h    # P = pscale * P'

        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(r)
            cols.append(c)
            vals.append(v)

        # ------------------------------------------------------------------
        # x-momentum, at vx points.
        # vx sits ON the left/right walls (j = 0, nx) -> pinned (impermeable).
        # vx rows i = 0 and nz-1 are half a cell inside the top/bottom walls.
        # ------------------------------------------------------------------
        for i in range(nz):
            for j in range(nx + 1):
                k = grid.ivx(i, j)

                if j == 0 or j == nx:                    # impermeable side walls
                    add(k, k, 1.0)
                    continue

                # d/dx( 2 eta_c dvx/dx )
                eL, eR = eta_c[i, j - 1], eta_c[i, j]
                add(k, grid.ivx(i, j - 1), 2.0 * eL / dx**2)
                add(k, grid.ivx(i, j + 1), 2.0 * eR / dx**2)
                add(k, k, -2.0 * (eL + eR) / dx**2)

                # d/dz( eta_n (dvx/dz + dvz/dx) ), assembled as (sigma_b - sigma_t)/dz
                eT, eB = eta_n[i, j], eta_n[i + 1, j]

                if i == 0:
                    # Top wall. vz == 0 all along it, so dvz/dx vanishes there.
                    if noslip:
                        # vx = 0 at the wall, dz/2 away: sigma_t = eT * 2 vx / dz
                        add(k, k, -2.0 * eT / dz**2)
                    # free slip: sigma_t = 0, nothing to add
                else:
                    # sigma_t = eT * ( (vx[i,j]-vx[i-1,j])/dz + (vz[i,j]-vz[i,j-1])/dx )
                    # and it enters as -sigma_t/dz
                    add(k, grid.ivx(i - 1, j), eT / dz**2)
                    add(k, k, -eT / dz**2)
                    add(k, grid.ivz(i, j), -eT / (dx * dz))
                    add(k, grid.ivz(i, j - 1), eT / (dx * dz))

                if i == nz - 1:
                    if noslip:
                        add(k, k, -2.0 * eB / dz**2)
                else:
                    # sigma_b enters as +sigma_b/dz
                    add(k, grid.ivx(i + 1, j), eB / dz**2)
                    add(k, k, -eB / dz**2)
                    add(k, grid.ivz(i + 1, j), eB / (dx * dz))
                    add(k, grid.ivz(i + 1, j - 1), -eB / (dx * dz))

                # -dP/dx  (column scaled: the unknown is P' = P / pscale)
                add(k, grid.ip(i, j - 1), pscale / dx)
                add(k, grid.ip(i, j), -pscale / dx)

        # ------------------------------------------------------------------
        # z-momentum, at vz points.
        # vz sits ON the top/bottom walls (i = 0, nz) -> pinned (impermeable).
        # ------------------------------------------------------------------
        for i in range(nz + 1):
            for j in range(nx):
                k = grid.ivz(i, j)

                if i == 0 or i == nz:                    # impermeable top/bottom
                    add(k, k, 1.0)
                    continue

                # d/dz( 2 eta_c dvz/dz )
                eT, eB = eta_c[i - 1, j], eta_c[i, j]
                add(k, grid.ivz(i - 1, j), 2.0 * eT / dz**2)
                add(k, grid.ivz(i + 1, j), 2.0 * eB / dz**2)
                add(k, k, -2.0 * (eT + eB) / dz**2)

                # d/dx( eta_n (dvz/dx + dvx/dz) ), as (sigma_r - sigma_l)/dx
                eL, eR = eta_n[i, j], eta_n[i, j + 1]

                if j == 0:
                    # Left wall. vx == 0 all along it, so dvx/dz vanishes there.
                    if noslip:
                        add(k, k, -2.0 * eL / dx**2)
                else:
                    # sigma_l = eL * ( (vz[i,j]-vz[i,j-1])/dx + (vx[i,j]-vx[i-1,j])/dz )
                    # and it enters as -sigma_l/dx
                    add(k, grid.ivz(i, j - 1), eL / dx**2)
                    add(k, k, -eL / dx**2)
                    add(k, grid.ivx(i, j), -eL / (dx * dz))
                    add(k, grid.ivx(i - 1, j), eL / (dx * dz))

                if j == nx - 1:
                    if noslip:
                        add(k, k, -2.0 * eR / dx**2)
                else:
                    # sigma_r enters as +sigma_r/dx
                    add(k, grid.ivz(i, j + 1), eR / dx**2)
                    add(k, k, -eR / dx**2)
                    add(k, grid.ivx(i, j + 1), eR / (dx * dz))
                    add(k, grid.ivx(i - 1, j + 1), -eR / (dx * dz))

                # -dP/dz  (column scaled)
                add(k, grid.ip(i - 1, j), pscale / dz)
                add(k, grid.ip(i, j), -pscale / dz)

        # ------------------------------------------------------------------
        # continuity, at cell centres
        # ------------------------------------------------------------------
        for i in range(nz):
            for j in range(nx):
                k = grid.ip(i, j)
                if i == 0 and j == 0:
                    # Pressure is defined only up to a constant with impermeable
                    # walls, so pin one cell to make the system non-singular.
                    add(k, k, 1.0)
                    continue
                add(k, grid.ivx(i, j + 1), 1.0 / dx)
                add(k, grid.ivx(i, j), -1.0 / dx)
                add(k, grid.ivz(i + 1, j), 1.0 / dz)
                add(k, grid.ivz(i, j), -1.0 / dz)

        A = sp.coo_matrix((vals, (rows, cols)), shape=(grid.ndof, grid.ndof)).tocsr()

        # Row equilibration: divide every row by its largest entry. One divisor
        # for each *type* of equation (eta/h^2 for momentum, 1/h for continuity)
        # looks equivalent and is not: the rows that pin a wall velocity or the
        # reference pressure hold a 1, so they come out at 1e-13 and 1e4 among
        # rows of order one, and the factorisation then returns centimetres per
        # year of flow in a box of uniform rock. T04 shows all three.
        if scaling == "rows":
            row_scale = np.maximum(np.abs(A).max(axis=1).toarray().ravel(), 1e-300)
        elif scaling == "type":
            row_scale = np.concatenate([np.full(grid.n_vx + grid.n_vz, eta_ref / h**2),
                                        np.full(grid.n_p, 1.0 / h)])
        else:
            row_scale = np.ones(grid.ndof)
        self._matrix = (sp.diags(1.0 / row_scale) @ A).tocsr()
        self._row_scale = row_scale
        self._pscale = pscale
        self._lu = spla.splu(self._matrix.tocsc())

    def solve(self, rho_c, gz=9.81, fx_c=None, fz_c=None):
        """Velocity and pressure for one density field.

        Parameters
        ----------
        rho_c : (nz, nx) array
            Density at cell centres. Buoyancy enters the z-momentum equation
            as ``rho * gz``, with z positive downwards.
        gz : float
            Gravitational acceleration, positive downwards.
        fx_c, fz_c : arrays, optional
            Extra body-force components, sampled at vx and vz points
            respectively. Used by the manufactured-solution verification, and
            by T06 to put the thermal buoyancy exactly where vz lives.

        Returns
        -------
        vx : (nz, nx+1)
        vz : (nz+1, nx)
        p  : (nz, nx)
        """
        grid = self.grid
        rho_c = np.asarray(rho_c, dtype=float)

        # Right-hand side. Pinned rows and continuity rows are zero; the
        # momentum rows carry minus the body force at their own points.
        bx = np.zeros((grid.nz, grid.nx + 1))
        bz = np.zeros((grid.nz + 1, grid.nx))
        # buoyancy: z is depth-positive, so gravity acts in +z
        bz[1:-1] = -0.5 * (rho_c[:-1] + rho_c[1:]) * gz
        if fx_c is not None:
            bx[:, 1:-1] = -np.asarray(fx_c, dtype=float)[:, 1:-1]
        if fz_c is not None:
            bz[1:-1] -= np.asarray(fz_c, dtype=float)[1:-1]
        rhs = np.concatenate([bx.ravel(), bz.ravel(), np.zeros(grid.n_p)])
        rhs /= self._row_scale

        sol = self._lu.solve(rhs)

        # One step of iterative refinement, which reuses the factorisation. In
        # a hydrostatic column the pressure gradient has to cancel gravity, and
        # what survives the cancellation is spurious flow: 3e-12 cm/yr in a
        # 500 km box of uniform rock without this step, 2e-14 with it.
        sol -= self._lu.solve(self._matrix @ sol - rhs)

        if not np.all(np.isfinite(sol)):
            raise RuntimeError(
                "Stokes solve produced non-finite values. This usually means the "
                "viscosity field contains zeros or NaNs, or an extreme contrast."
            )
        vx, vz, p = grid.unpack(sol)
        return vx, vz, p * self._pscale     # undo the pressure column scaling


def solve_stokes(grid, eta_c, rho_c, gz=9.81, bc="free-slip",
                 eta_n=None, fx_c=None, fz_c=None, scaling="rows"):
    """Assemble and solve the variable-viscosity Stokes system once.

    The arguments are those of :class:`StokesOperator` and of its ``solve``;
    this is the two in one call, for when the viscosity changes every time.
    Returns ``(vx, vz, p)``.
    """
    operator = StokesOperator(grid, eta_c, bc=bc, eta_n=eta_n, scaling=scaling)
    return operator.solve(rho_c, gz=gz, fx_c=fx_c, fz_c=fz_c)


def velocity_to_centres(grid, vx, vz):
    """Interpolate staggered velocities onto cell centres, for plotting.

    pyGMT wants both components on the same regular grid, so this is the last
    step before any quiver plot.
    """
    vxc = 0.5 * (vx[:, :-1] + vx[:, 1:])
    vzc = 0.5 * (vz[:-1, :] + vz[1:, :])
    return vxc, vzc


def strain_rate_second_invariant(grid, vx, vz):
    """Second invariant of the strain-rate tensor at cell centres.

    ``eps_II = sqrt(eps_xx^2 + eps_xz^2)`` for the incompressible 2-D case,
    where ``eps_zz = -eps_xx``. This is the field to plot when you want to see
    where deformation is localising — shear bands, necking, plate boundaries.
    """
    dx, dz = grid.dx, grid.dz
    exx = (vx[:, 1:] - vx[:, :-1]) / dx                       # (nz, nx)

    vx_pad = np.pad(vx, ((1, 1), (0, 0)), mode="edge")
    vz_pad = np.pad(vz, ((0, 0), (1, 1)), mode="edge")
    dvxdz = (vx_pad[2:, :] - vx_pad[:-2, :]) / (2.0 * dz)     # (nz, nx+1)
    dvzdx = (vz_pad[:, 2:] - vz_pad[:, :-2]) / (2.0 * dx)     # (nz+1, nx)

    exz = 0.5 * (
        0.5 * (dvxdz[:, :-1] + dvxdz[:, 1:])
        + 0.5 * (dvzdx[:-1, :] + dvzdx[1:, :])
    )
    return np.sqrt(exx**2 + exz**2)


# --------------------------------------------------------------------------
# Verification: a manufactured solution
# --------------------------------------------------------------------------
def manufactured_solution(grid, eta=1.0, contrast_x=1.0, contrast_z=1.0):
    """Analytic Stokes solution and the body force that produces it.

    Built from the stream function ``psi = sin(kx x) sin(kz z)`` with
    ``kx = pi / lx`` and ``kz = pi / lz``, so the velocity field is
    divergence-free by construction:

        vx =  d(psi)/dz,    vz = -d(psi)/dx

    The viscosity rises smoothly by ``contrast_x`` across the box and by
    ``contrast_z`` from top to bottom,

        eta(x, z) = eta * contrast_x**(x / lx) * contrast_z**(z / lz)

    and the pressure is ``P = eta(x, z) cos(kx x) cos(kz z)``, of the size of
    the viscous stresses. The body force that makes this the solution is what
    the momentum equation leaves over,

        f_i = dP/dx_i - d/dx_j ( 2 eta eps_ij )

    worked out by hand below. With both contrasts at one it is
    ``dP/dx_i + eta (kx^2 + kz^2) v_i``.

    The velocity satisfies **free-slip and impermeable conditions on all four
    walls** whatever the viscosity: ``vx = 0`` on the sides, ``vz = 0`` on top
    and bottom, and the shear strain rate ``(kx^2 - kz^2) sin(kx x) sin(kz z)``
    is zero on all four. So the solver is verified with its ordinary boundary
    conditions. In a square box the shear strain rate is zero everywhere, so
    a test that is to exercise the shear terms needs ``lx != lz``.

    Feed ``fx`` and ``fz`` back into ``solve_stokes`` with ``gz=0``,
    ``eta_c`` and (optionally) ``eta_n``, and the computed field converges to
    ``vx``, ``vz`` and ``p`` at second order. Compare pressure only after
    removing the mean from both fields, since the solver pins one cell.

    Returns a dict with keys ``vx``, ``vz``, ``p``, ``fx``, ``fz``, ``eta_c``
    and ``eta_n``, each sampled where the staggered grid holds it.
    """
    lx, lz = grid.lx, grid.lz
    kx, kz = np.pi / lx, np.pi / lz
    a, b = np.log(contrast_x) / lx, np.log(contrast_z) / lz   # d(ln eta)/dx, /dz

    def viscosity(X, Z):
        return eta * np.exp(a * X + b * Z)

    def force(X, Z, component):
        sx, cx = np.sin(kx * X), np.cos(kx * X)
        sz, cz = np.sin(kz * Z), np.cos(kz * Z)
        e = viscosity(X, Z)
        shear = (kx**2 - kz**2) * sx * sz                     # dvx/dz + dvz/dx
        if component == "x":
            dp = e * (a * cx * cz - kx * sx * cz)
            viscous = e * (-(kx**2 + kz**2) * kz * sx * cz
                           + 2.0 * a * kx * kz * cx * cz + b * shear)
        else:
            dp = e * (b * cx * cz - kz * cx * sz)
            viscous = e * ((kx**2 + kz**2) * kx * cx * sz
                           - 2.0 * b * kx * kz * cx * cz + a * shear)
        return dp - viscous

    Xvx, Zvx = np.meshgrid(grid.xn, grid.zc)     # vx: x on faces, z at centres
    Xvz, Zvz = np.meshgrid(grid.xc, grid.zn)     # vz: x at centres, z on faces
    Xp, Zp = np.meshgrid(grid.xc, grid.zc)       # P and eta_c: cell centres
    Xn, Zn = np.meshgrid(grid.xn, grid.zn)       # eta_n: corners

    return {
        "vx": kz * np.sin(kx * Xvx) * np.cos(kz * Zvx),
        "vz": -kx * np.cos(kx * Xvz) * np.sin(kz * Zvz),
        "p": viscosity(Xp, Zp) * np.cos(kx * Xp) * np.cos(kz * Zp),
        "fx": force(Xvx, Zvx, "x"),
        "fz": force(Xvz, Zvz, "z"),
        "eta_c": viscosity(Xp, Zp),
        "eta_n": viscosity(Xn, Zn),
    }
