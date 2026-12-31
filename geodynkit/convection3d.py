"""
Thermal convection in three dimensions.

The equations, the units and the staggered finite volumes are those of
:mod:`geodynkit.convection`, with a second horizontal direction. What makes the
third dimension cheap is a restriction on the viscosity: it may change with
depth, and not sideways.

Buoyancy that varies like a cosine along x and y then drives a flow that varies
like the same cosine, and no other. A cosine transform splits the temperature
of a whole box into such waves, the flow that belongs to each is found by
itself, and the inverse transform adds them up. For one wave the unknown is the
vertical velocity at every depth, a column of numbers tied together by a matrix
with five diagonals. That matrix is the same at every timestep, so it is
factorised once, for all waves together; after that, a box of a quarter of a
million cells is solved in a few hundredths of a second.

The side walls are mirrors: nothing flows or conducts through them and they do
not drag. That is what a cosine series does by itself.

Fields are ``(nz, ny, nx)``; ``z`` is depth, positive downwards; ``vz > 0`` is
downwards.
"""

import numpy as np
from scipy.fft import dctn, idctn

__all__ = ["LayeredStokes", "ConvectionModel3D", "wall_refined_faces",
           "spectrum_by_depth", "BUSSE_1A"]

#: Case 1a of Busse et al. (1994): steady convection at Ra = 3e4 between rigid
#: plates, in a box 1.0079 long, 0.6283 wide and 1 high. A roll along the short
#: side, crossed by a weaker one. The vertical velocity ``w`` is upwards, and
#: ``w`` and ``T`` are given at mid-height at the corner where the flow rises
#: fastest, x = y = 0, and at the one next to it, x = 0 and y = width.
BUSSE_1A = {
    "Ra": 3e4, "length": 1.0079, "width": 0.6283,
    "Nu": 3.5374, "v_rms": 40.999,
    "w_00": 116.625, "w_0b": 40.500, "T_00": 0.80130, "T_0b": 0.61876,
}


def wall_refined_faces(nz, refine=1.0):
    """Depths of the ``nz + 1`` cell faces, from 0 to 1.

    ``refine`` is about how many times thinner the cells at the walls are than
    those at mid-depth. Convection keeps its steepest temperature gradients at
    the top and the bottom, and that is where the cells are needed.
    """
    s = np.linspace(-1.0, 1.0, nz + 1)
    if refine < 1.0:
        raise ValueError("refine must be at least 1")
    if refine == 1.0:
        return 0.5 * (s + 1.0)
    # tanh(a s) is steepest in the middle: its slope there is cosh(a)^2 times
    # the slope at the ends.
    a = np.arccosh(np.sqrt(refine))
    return 0.5 * (np.tanh(a * s) / np.tanh(a) + 1.0)


class LayeredStokes:
    """Stokes flow in a box whose viscosity depends on depth alone.

    Such a flow has no eddies about a vertical axis, so its horizontal velocity
    is the gradient of a potential, ``(vx, vy) = grad(phi)``. For a wave with
    ``k2 = kx**2 + ky**2``, and a prime for d/dz,

        continuity                 phi = vz' / k2
        horizontal force balance   p = -2 eta vz' + (eta s)'
        vertical force balance     4 (eta vz')' - (eta s)'' - k2 eta s = Ra T

    with ``s = phi' + vz``. The product ``eta s`` is the shear stress on a
    horizontal plane (up to the factor that turns the wave into its slope), and
    it vanishes at a free-slip wall. With one viscosity the last line is
    ``(d2/dz2 - k2)**2 vz = -k2 Ra T``.

    The derivatives are differences on the staggered grid, sideways as well:
    ``k2`` is what the second difference returns for a cosine sampled on the
    grid. The velocities therefore satisfy the finite-volume continuity
    equation to rounding, cell by cell.

    Parameters
    ----------
    nx, ny : int
        Cells along x and y.
    faces : (nz + 1,) array
        Depths of the cell faces, from 0 to 1.
    length, width : float
        Size of the box along x and y.
    viscosity : callable, optional
        ``viscosity(z)``. One everywhere if not given.
    bc : {"free-slip", "no-slip"}
        At the top and the bottom.
    workers : int, optional
        Threads for the cosine transforms.
    """

    def __init__(self, nx, ny, faces, length=1.0, width=1.0, viscosity=None,
                 bc="free-slip", workers=None):
        if bc not in ("free-slip", "no-slip"):
            raise ValueError("bc must be 'free-slip' or 'no-slip'")
        self.nx, self.ny = nx, ny
        self.dx, self.dy = length / nx, width / ny
        self.zf = np.asarray(faces, dtype=float)
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        self.dz = np.diff(self.zf)             # height of each cell
        self.gap = np.diff(self.zc)            # between neighbouring centres
        self.nz = self.dz.size
        self.workers = workers

        ones = np.ones_like
        self.eta_c = ones(self.zc) if viscosity is None else np.asarray(viscosity(self.zc), float)
        self.eta_f = ones(self.zf) if viscosity is None else np.asarray(viscosity(self.zf), float)

        kx2 = (2.0 - 2.0 * np.cos(np.pi * np.arange(nx) / nx)) / self.dx**2
        ky2 = (2.0 - 2.0 * np.cos(np.pi * np.arange(ny) / ny)) / self.dy**2
        self.k2 = ky2[:, None] + kx2[None, :]
        self.k2[0, 0] = 1.0                    # the mean drives no flow; see solve()
        self._factorise(*self._matrices(bc == "no-slip"))

    def _matrices(self, noslip):
        """The matrix of one wave, ``A + B / k2 + C k2``, as its three parts.

        It acts on ``vz`` at the ``nz - 1`` faces inside the box. ``vz`` is zero
        at the top and the bottom.
        """
        nz = self.nz
        # d/dz from all faces to centres, and from centres to the inner faces.
        to_centres = (np.eye(nz, nz + 1, 1) - np.eye(nz, nz + 1)) / self.dz[:, None]
        to_faces = (np.eye(nz - 1, nz, 1) - np.eye(nz - 1, nz)) / self.gap[:, None]
        inner = np.eye(nz + 1)[:, 1:-1]        # puts vz among all faces, walls zero

        # d(phi)/dz on all faces. At a rigid wall phi is zero, half a cell away
        # from the first centre; at a free-slip wall the stress is, and with it s.
        slope = np.zeros((nz + 1, nz))
        slope[1:-1] = to_faces
        if noslip:
            slope[0, 0] = 2.0 / self.dz[0]
            slope[-1, -1] = -2.0 / self.dz[-1]

        divergence = to_centres @ inner        # vz' at the centres
        # s = inner @ vz + slope @ divergence @ vz / k2
        curvature = to_faces @ to_centres @ np.diag(self.eta_f)
        eta_inner = np.diag(self.eta_f)[1:-1]
        A = (4.0 * to_faces @ np.diag(self.eta_c) @ divergence
             - curvature @ inner - eta_inner @ slope @ divergence)
        B = -curvature @ slope @ divergence
        C = -eta_inner @ inner
        return A, B, C

    def _factorise(self, A, B, C):
        """LU decomposition of the five diagonals, for every wave at once."""
        n, k2 = A.shape[0], self.k2

        def diagonal(offset):
            band = np.zeros((n,) + k2.shape)
            for i in range(max(0, -offset), min(n, n - offset)):
                j = i + offset
                band[i] = A[i, j] + B[i, j] / k2 + C[i, j] * k2
            return band

        low2, low1, main = diagonal(-2), diagonal(-1), diagonal(0)
        up1, up2 = diagonal(1), diagonal(2)
        for i in range(n):
            if i >= 2:
                low2[i] /= main[i - 2]
                low1[i] -= low2[i] * up1[i - 2]
                main[i] -= low2[i] * up2[i - 2]
            if i >= 1:
                low1[i] /= main[i - 1]
                main[i] -= low1[i] * up1[i - 1]
                up1[i] -= low1[i] * up2[i - 1]
        self._bands = low2, low1, main, up1, up2

    def _substitute(self, b):
        """Solve for every wave: down the column, and back up."""
        low2, low1, main, up1, up2 = self._bands
        n = b.shape[0]
        for i in range(n):
            if i >= 1:
                b[i] -= low1[i] * b[i - 1]
            if i >= 2:
                b[i] -= low2[i] * b[i - 2]
        for i in reversed(range(n)):
            if i + 1 < n:
                b[i] -= up1[i] * b[i + 1]
            if i + 2 < n:
                b[i] -= up2[i] * b[i + 2]
            b[i] /= main[i]
        return b

    def solve(self, buoyancy):
        """Velocity for a buoyancy ``Ra * T`` given at the cell centres.

        Returns ``(vx, vy, vz)`` on the faces they are normal to, shaped
        ``(nz, ny, nx + 1)``, ``(nz, ny + 1, nx)`` and ``(nz + 1, ny, nx)``.
        """
        nz, ny, nx = self.nz, self.ny, self.nx
        waves = dctn(self.on_faces(buoyancy), axes=(1, 2), workers=self.workers)
        waves = self._substitute(waves)
        waves[:, 0, 0] = 0.0                   # what does not vary sideways stays put

        vz = np.zeros((nz + 1, ny, nx))
        vz[1:-1] = waves
        phi = np.diff(vz, axis=0) / (self.k2 * self.dz[:, None, None])
        vz[1:-1] = idctn(waves, axes=(1, 2), workers=self.workers)
        phi = idctn(phi, axes=(1, 2), workers=self.workers)

        vx = np.zeros((nz, ny, nx + 1))
        vy = np.zeros((nz, ny + 1, nx))
        vx[:, :, 1:-1] = np.diff(phi, axis=2) / self.dx
        vy[:, 1:-1, :] = np.diff(phi, axis=1) / self.dy
        return vx, vy, vz

    def on_faces(self, field):
        """A cell field at the horizontal faces inside the box, by linear interpolation."""
        above = (0.5 * self.dz[1:] / self.gap)[:, None, None]
        return above * field[:-1] + (1.0 - above) * field[1:]


class ConvectionModel3D:
    """Non-dimensional thermal convection in a three-dimensional box of unit depth.

    The top is at temperature 0. The bottom is at 1, or insulated if
    ``heat_from_below`` is False, in which case all the heat has to come from
    ``heating``. The sides are mirrors.

    Parameters
    ----------
    nx, ny, nz : int
        Cells along x, y and depth.
    Ra : float
        Rayleigh number, with the viscosity that ``viscosity(z) == 1`` stands for.
    length, width : float
        Size of the box along x and y; its depth is 1.
    viscosity : callable, optional
        ``viscosity(z)``, a function of depth.
    bc : {"free-slip", "no-slip"}
        At the top and the bottom.
    heating : float
        Heat produced per unit volume. In these units a layer of unit depth
        that produces ``H`` and loses it through the top carries a flux ``H``.
    heat_from_below : bool
    refine : float
        About how many times thinner the cells at the top and bottom are than
        those at mid-depth.
    seed : int
        Of the noise that starts the flow.
    """

    def __init__(self, nx=32, ny=32, nz=32, Ra=1e5, length=1.0, width=1.0,
                 viscosity=None, bc="free-slip", heating=0.0,
                 heat_from_below=True, refine=1.0, seed=0, workers=None):
        self.flow = LayeredStokes(nx, ny, wall_refined_faces(nz, refine), length,
                                  width, viscosity, bc, workers)
        self.Ra, self.heating = float(Ra), float(heating)
        self.heat_from_below = heat_from_below
        self.nx, self.ny, self.nz = nx, ny, nz
        self.length, self.width = float(length), float(width)
        self.x = (np.arange(nx) + 0.5) * self.flow.dx
        self.y = (np.arange(ny) + 0.5) * self.flow.dy
        self.z = self.flow.zc

        noise = np.random.default_rng(seed).uniform(-1.0, 1.0, (nz, ny, nx))
        self.restart(self.z[:, None, None] + 0.01 * noise)

    def restart(self, T):
        """Start from the temperature ``T``, shaped ``(nz, ny, nx)``, at time zero."""
        self.T = np.array(T, dtype=float)
        if self.T.shape != (self.nz, self.ny, self.nx):
            raise ValueError(f"T must be shaped {(self.nz, self.ny, self.nx)}")
        self.time, self.step, self.rate = 0.0, 0, np.inf
        self.history = []                      # (time, Nu, v_rms)
        self._last = None                      # the previous trend and timestep
        self.solve_flow()

    def solve_flow(self):
        """The velocity that belongs to the temperature of this moment."""
        self.vx, self.vy, self.vz = self.flow.solve(self.Ra * self.T)
        return self.vx, self.vy, self.vz

    # ------------------------------------------------------------------
    def trend(self):
        """dT/dt of every cell: what flows in through six faces, less what flows out.

        The heat carried through a face is that of the two cells either side of
        it, averaged; the heat conducted is their difference over the spacing.
        """
        T, g = self.T, self.flow
        dz = g.dz[:, None, None]

        qx = np.zeros_like(self.vx)
        qx[:, :, 1:-1] = (self.vx[:, :, 1:-1] * 0.5 * (T[:, :, 1:] + T[:, :, :-1])
                          - (T[:, :, 1:] - T[:, :, :-1]) / g.dx)
        qy = np.zeros_like(self.vy)
        qy[:, 1:-1] = (self.vy[:, 1:-1] * 0.5 * (T[:, 1:] + T[:, :-1])
                       - (T[:, 1:] - T[:, :-1]) / g.dy)
        qz = np.empty_like(self.vz)
        qz[1:-1] = (self.vz[1:-1] * g.on_faces(T)
                    - (T[1:] - T[:-1]) / g.gap[:, None, None])
        qz[0] = -T[0] / (0.5 * g.dz[0])
        qz[-1] = -(1.0 - T[-1]) / (0.5 * g.dz[-1]) if self.heat_from_below else 0.0

        return (self.heating - np.diff(qx, axis=2) / g.dx - np.diff(qy, axis=1) / g.dy
                - np.diff(qz, axis=0) / dz)

    def stable_timestep(self):
        """The largest step for which the scheme of :meth:`timestep` is stable.

        Conduction allows ``1 / (4 (1/dx^2 + 1/dy^2 + 1/dz^2))``, half of what a
        forward step would. Advection must not carry heat through more than
        about a third of a cell, counted over the three directions together.
        """
        g = self.flow
        conduction = 0.25 / (1.0 / g.dx**2 + 1.0 / g.dy**2 + 1.0 / g.dz.min()**2)
        crossing = (np.abs(self.vx).max(axis=(1, 2)) / g.dx
                    + np.abs(self.vy).max(axis=(1, 2)) / g.dy
                    + np.maximum(np.abs(self.vz[1:]), np.abs(self.vz[:-1])).max(axis=(1, 2)) / g.dz)
        return min(conduction, 0.35 / max(crossing.max(), 1e-30))

    def timestep(self, safety=0.9):
        """Advance one step with the second-order Adams-Bashforth rule.

        The trend is extrapolated to the middle of the step from its last two
        values. That costs one flow solution per step, as a forward step does,
        and is stable for centred advection, which a forward step is not.
        """
        dt = safety * self.stable_timestep()
        trend = self.trend()
        if self._last is None:
            ahead = trend
        else:
            before, dt_before = self._last
            ahead = trend + 0.5 * dt / dt_before * (trend - before)
        self.T = self.T + dt * ahead
        self._last = trend, dt
        self.rate = float(np.abs(trend).max())
        self.time += dt
        self.step += 1
        self.solve_flow()
        self.history.append((self.time, self.nusselt(), self.v_rms()))
        return dt

    def run(self, until=np.inf, max_steps=100000, tol=0.0, report_every=None):
        """Step until ``time`` reaches ``until``, or the flow is steady to ``tol``.

        Steady means that no cell warms or cools faster than ``tol``. Returns
        the number of steps taken so far.
        """
        for _ in range(max_steps):
            if self.time >= until or self.rate < tol:
                break
            self.timestep()
            if report_every and self.step % report_every == 0:
                print(f"step {self.step:5d}  t={self.time:.5f}  "
                      f"Nu={self.nusselt():.4f}  v_rms={self.v_rms():.3f}  "
                      f"dT/dt={self.rate:.3e}")
        return self.step

    # ------------------------------------------------------------------
    def nusselt(self, where="top"):
        """Mean heat flux through the top or the ``"bottom"``. Conduction alone gives 1."""
        dz = self.flow.dz
        if where == "top":
            return float(self.T[0].mean() / (0.5 * dz[0]))
        if where == "bottom":
            if not self.heat_from_below:
                return 0.0
            return float((1.0 - self.T[-1].mean()) / (0.5 * dz[-1]))
        raise ValueError("where must be 'top' or 'bottom'")

    def v_rms(self):
        """Root-mean-square velocity, each component squared where the grid holds it."""
        g = self.flow
        height = np.diff(np.concatenate([[0.0], g.zc, [1.0]]))
        cells = self.nx * self.ny
        square = ((self.vx**2).sum(axis=(1, 2)) @ g.dz + (self.vy**2).sum(axis=(1, 2)) @ g.dz
                  + (self.vz**2).sum(axis=(1, 2)) @ height)
        return float(np.sqrt(square / cells))

    def plane(self, field, depth):
        """``"T"`` or ``"vz"`` on the horizontal plane at ``depth``, shaped ``(ny, nx)``."""
        values, levels = {"T": (self.T, self.flow.zc), "vz": (self.vz, self.flow.zf)}[field]
        i = int(np.clip(np.searchsorted(levels, depth) - 1, 0, levels.size - 2))
        t = np.clip((depth - levels[i]) / (levels[i + 1] - levels[i]), 0.0, 1.0)
        return (1.0 - t) * values[i] + t * values[i + 1]

    def slice(self, y, depths, x=None):
        """Temperature on the vertical plane at ``y``, shaped ``(len(depths), len(x))``.

        Linear between cell centres in every direction; without ``x``, at the
        centres themselves. The top and the bottom count too, the bottom with its
        temperature if it has one.
        """
        j = int(np.clip(np.searchsorted(self.y, y) - 1, 0, self.ny - 2))
        t = np.clip((y - self.y[j]) / (self.y[j + 1] - self.y[j]), 0.0, 1.0)
        T = (1.0 - t) * self.T[:, j] + t * self.T[:, j + 1]
        floor = np.ones(self.nx) if self.heat_from_below else T[-1]
        T = np.vstack([np.zeros(self.nx), T, floor])
        z = np.concatenate([[0.0], self.z, [1.0]])
        T = np.array([np.interp(depths, z, column) for column in T.T]).T
        return T if x is None else np.array([np.interp(x, self.x, row) for row in T])


def spectrum_by_depth(T, length, width, bands=24):
    """How strongly the temperature varies at each wavelength, layer by layer.

    Returns ``(wavelength, amplitude)``: the centres of ``bands`` wavelength
    bands that are evenly spaced in the logarithm, from twice the longer side of
    the box down to two cells, and the root-mean-square temperature variation in
    each band, shaped ``(nz, bands)``. The squares of a layer's amplitudes add
    up to its variance.
    """
    nz, ny, nx = T.shape
    waves = dctn(T, axes=(1, 2), norm="ortho") / np.sqrt(nx * ny)
    kx = np.arange(nx) / (2.0 * length)        # waves per unit length
    ky = np.arange(ny) / (2.0 * width)
    k = np.hypot(ky[:, None], kx[None, :])
    longest = 2.0 * max(length, width)
    shortest = 2.0 * min(length / nx, width / ny)
    edges = np.geomspace(1.0 / longest, np.sqrt(2.0) / shortest, bands + 1)
    edges[0] *= 1.0 - 1e-9
    which = np.digitize(k.ravel(), edges) - 1
    keep = (which >= 0) & (which < bands)
    power = np.array([np.bincount(which[keep], layer.ravel()[keep]**2, bands) for layer in waves])
    return 1.0 / np.sqrt(edges[1:] * edges[:-1]), np.sqrt(power)
