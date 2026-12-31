"""
Sand in front of a wall: how steep a wedge has to be, and a model that builds one.

A mountain belt that is scraped off a sinking plate has the mechanics of the snow
in front of a plough (Davis et al., 1983). It thickens until it is steep enough to
be pushed along as a whole. :func:`critical_slope` is the exact answer to how steep
that is, for a material that has friction and no cohesion (Dahlen, 1984).
:class:`Sandbox` is the experiment: a layer of sand lies on a sheet that is pulled
under a fixed wall, and piles up in front of it.

The model has no scale. Lengths are in thicknesses of the layer, speeds in the
speed of the sheet, stresses in density times gravity times thickness, and time in
the time that the sheet needs to move by one thickness. It is a box of sand on a
table as much as four kilometres of sediment.

Its frame is that of the box, and not the one of the rest of the library: ``x``
runs from the wall along the base, ``y`` is height above the base, and ``vy > 0``
is upwards.

The solver is a finite-element code in miniature. The cells stand in columns that
follow the surface. Velocities are quadratic in a cell and continuous between
cells, pressures are linear in a cell and jump from one to the next. Sand is a
fluid whose viscosity is whatever makes the stress equal to its strength, so the
equations are solved again and again, each time with the viscosity of the last
solution. NumPy and one banded solver of LAPACK are enough, because in a long flat
box the unknowns can be numbered so that neighbours stay close.
"""

from types import SimpleNamespace

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import solveh_banded
from scipy.optimize import brentq
from scipy.spatial import cKDTree

__all__ = ["critical_slope", "triangle", "Sandbox", "Stage", "experiment", "rides"]


# --------------------------------------------------------------------------
# Theory
# --------------------------------------------------------------------------
def critical_slope(friction, base, dip=0.0):
    """Surface slope (degrees) of a wedge that is about to fail everywhere.

    ``friction`` and ``base`` are the friction angles (degrees) of the sand and of
    the base below it, and ``dip`` is that of the base, towards the wall. The
    solution is that of Dahlen (1984) for dry sand without cohesion. The largest
    principal stress makes the same angle with the surface everywhere, and the
    same angle with the base. The difference between the two is the taper, the
    surface slope and the dip together.
    """
    if not 0.0 <= base < friction:
        raise ValueError("the base has to be weaker than the sand")
    phi, phi_b, beta = np.radians([friction, base, dip])

    def angle(tilt):
        """From the largest stress to a plane whose shear stress is tan(tilt) times its normal stress."""
        return 0.5 * np.arcsin(np.sin(tilt) / np.sin(phi)) - 0.5 * tilt

    def mismatch(alpha):
        return alpha + beta - angle(phi_b) + angle(alpha)

    return float(np.degrees(brentq(mismatch, -phi, phi)))


def triangle(x, height):
    """Slope (degrees) and length of the triangle that stands for a relief.

    The triangle is highest at ``x = 0`` and has the area and the centre of the
    relief ``height``. A wedge made of thrusts is anything but smooth, and in this
    way every bump counts for what it is, wherever the toe is thought to be.
    """
    x, height = np.asarray(x, dtype=float), np.asarray(height, dtype=float)
    area = np.trapezoid(height, x)
    if area <= 0.0:
        return 0.0, 0.0
    length = 3.0 * np.trapezoid(height * x, x) / area
    return float(np.degrees(np.arctan(2.0 * area / length**2))), float(length)


# --------------------------------------------------------------------------
# Finite elements
# --------------------------------------------------------------------------
def _parabolas(t):
    """The three parabolas that are 1 at -1, 0 or 1 and 0 at the other two, and their slopes."""
    t = np.asarray(t, dtype=float)
    value = np.stack([0.5 * t * (t - 1.0), 1.0 - t**2, 0.5 * t * (t + 1.0)], axis=-1)
    slope = np.stack([t - 0.5, -2.0 * t, t + 0.5], axis=-1)
    return value, slope


def _simpson(n):
    """Weights that average over a column of n cells, exact for a parabola in each."""
    w = np.zeros(2 * n + 1)
    w[:-2:2] += 1.0
    w[1::2] += 4.0
    w[2::2] += 1.0
    return w / (6.0 * n)


GAUSS = np.sqrt(0.6) * np.array([-1.0, 0.0, 1.0])       # three points on a side, with these weights,
WEIGHT = np.array([5.0, 8.0, 5.0]) / 9.0                # integrate a polynomial of degree five
STRESS = np.array([2.0, 2.0, 1.0])                      # stress over viscosity, for the rates xx, yy and 2 xy
SURFACE = np.array([5, 11, 17])                         # the vertical velocities on the top of a cell
EDGE = np.array([[4.0, 2.0, -1.0], [2.0, 16.0, 2.0], [-1.0, 2.0, 4.0]]) / 30.0      # integrals of their products
VOLUME = 1e5                                            # how strongly a cell resists a change of its volume


class Sandbox:
    """A layer of sand on a sheet that is pulled under a wall.

    Parameters
    ----------
    length : float
        Of the box. The sand has to stay flat at its far end.
    cells : (int, int)
        Along the box, and over the thickness of the sand.
    friction, base, wall : float
        Friction angles (degrees) of the sand, of the sheet below it and of the
        wall. The wall is as rough as the sheet if nothing is said.
    dip : float
        Of the sheet, towards the wall (degrees).
    cohesion : float
        Strength of the sand without any pressure on it.
    rain : float
        The surface is lowered at this rate times its height above the plain.
    surface : array, optional
        Height of the sand at the ``cells[0] + 1`` edges of the columns, for a
        start that is not flat.
    stiff : float
        Viscosity of sand that is not failing. It stands for "rigid".
    damper : float
        A small viscosity that sand keeps while it fails. Shear bands get a width
        from it.
    creep : float
        Slip on the sheet and on the wall meets the full friction from about this
        speed on.
    grain : float
        Distance between the grains that are followed to draw the layers.
    """

    def __init__(self, length=30.0, cells=(120, 8), friction=30.0, base=10.0, wall=None, dip=0.0,
                 cohesion=0.0, rain=0.0, surface=None, stiff=300.0, damper=0.003, creep=0.005,
                 grain=0.04):
        self.nx, self.ny = cells
        self.x = np.linspace(0.0, length, self.nx + 1)
        self.height = np.ones(self.nx + 1) if surface is None else np.array(surface, dtype=float)
        self.incoming = self.height[-1]
        self.phi, self.dip = np.radians(friction), np.radians(dip)
        self.mu_base = np.tan(np.radians(base))
        self.mu_wall = np.tan(np.radians(base if wall is None else wall))
        self.cohesion, self.rain = cohesion, rain
        self.stiff, self.damper, self.creep = stiff, damper, creep
        self.time, self.eroded, self.sweeps, self.history = 0.0, 0.0, 0, []

        # Three nodes to a side, shared with the next cell. They are numbered up one
        # column and then up the next, which keeps the matrix narrow.
        self.columns, self.rows = 2 * self.nx + 1, 2 * self.ny + 1
        node = np.arange(self.columns * self.rows).reshape(self.columns, self.rows)
        self.at_wall, self.at_base, self.far = node[0], node[:, 0], node[-1]
        i, j = (k.ravel() for k in np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="ij"))
        self.nodes = np.stack([node[2 * i + a, 2 * j + b] for a in range(3) for b in range(3)], axis=1)
        self.top = np.flatnonzero(j == self.ny - 1)             # the cells below the surface
        self.unknowns = np.stack([2 * self.nodes, 2 * self.nodes + 1], axis=2).reshape(-1, 18)

        # Nothing passes the wall or the base, and at the far end the sand rides on the sheet.
        fixed, given = np.zeros((node.size, 2), dtype=bool), np.zeros((node.size, 2))
        fixed[self.at_wall, 0] = fixed[self.far, 0] = fixed[self.at_base, 1] = True
        given[self.far, 0] = -1.0
        self.hold(fixed, given)

        # Where the 18 by 18 numbers of each cell go in a matrix that is stored by diagonals.
        self.size = 2 * node.size
        row, col = self.unknowns[:, :, None], self.unknowns[:, None, :]
        self.band = int((row - col).max())
        self.lower = np.broadcast_to(row >= col, (len(i), 18, 18))
        self.place = (row - col + col * (self.band + 1))[self.lower]

        value, slope = _parabolas(GAUSS)
        self.N = np.einsum("pa,qb->pqab", value, value).reshape(9, 9)       # at 9 points, of 9 nodes
        self.N_s = np.einsum("pa,qb->pqab", slope, value).reshape(9, 9)
        self.N_t = np.einsum("pa,qb->pqab", value, slope).reshape(9, 9)
        self.w = np.outer(WEIGHT, WEIGHT).ravel()
        self._shape()

        # Start from sand at rest under its own weight.
        middle = self.points[:, 4]
        depth = np.interp(middle[:, 0], self.x, self.height) - middle[:, 1]
        self.p = np.cos(self.dip) * np.stack([depth, np.zeros_like(depth), -np.ones_like(depth)], axis=1)
        self.v = np.tile([-1.0, 0.0], (node.size, 1))
        self.eta = np.full((len(i), 9), self.stiff + self.damper)
        self.rate = np.zeros_like(self.eta)
        self._forces()
        self._pour(grain)

    def hold(self, fixed, given):
        """Prescribe the velocities ``given`` where ``fixed`` is true, both (nodes, 2)."""
        self.fixed, self.given = np.asarray(fixed), np.where(fixed, given, 0.0)
        cell = self.fixed[self.nodes].reshape(-1, 18)
        self.free = (~cell[:, :, None] & ~cell[:, None, :]).astype(float)
        self.cell_fixed, self.cell_given = cell, self.given[self.nodes].reshape(-1, 18)

    # ---------------------------------------------------------------- geometry
    def _shape(self):
        """What depends on where the nodes are, once for every timestep."""
        x = np.linspace(0.0, self.x[-1], self.columns)
        y = np.interp(x, self.x, self.height)[:, None] * np.linspace(0.0, 1.0, self.rows)
        self.xy = np.stack([np.repeat(x, self.rows), y.ravel()], axis=1)
        X = self.xy[self.nodes]                                             # cell, node, (x, y)
        s, t = (np.einsum("qa,eac->eqc", N, X) for N in (self.N_s, self.N_t))
        det = s[..., 0] * t[..., 1] - s[..., 1] * t[..., 0]
        dx = (t[..., 1, None] * self.N_s - s[..., 1, None] * self.N_t) / det[..., None]
        dy = (s[..., 0, None] * self.N_t - t[..., 0, None] * self.N_s) / det[..., None]
        # B turns the 18 velocities of a cell into the strain rates xx, yy and 2 xy at its 9 points.
        self.B = np.zeros(det.shape + (3, 18))
        self.B[:, :, 0, 0::2] = self.B[:, :, 2, 1::2] = dx
        self.B[:, :, 1, 1::2] = self.B[:, :, 2, 0::2] = dy
        self.area = det * self.w
        self.points = np.einsum("qa,eac->eqc", self.N, X)
        # Pressure: a mean and two slopes for each cell, about its middle.
        self.psi = np.concatenate([np.ones(det.shape + (1,)), self.points - self.points[:, 4:5]], axis=2)
        self.G = np.einsum("eqi,eq,eqa->eia", self.psi, self.area, self.B[:, :, 0] + self.B[:, :, 1])
        mass = np.einsum("eqi,eq,eqj->eij", self.psi, self.area, self.psi)
        self.D = np.linalg.solve(mass, self.G)                              # the divergence, in the same form
        self.K_volume = VOLUME * np.einsum("eia,eib->eab", self.G, self.D)
        load = np.einsum("eq,qa->ea", self.area, self.N)
        self.weight = np.zeros((len(X), 18))
        self.weight[:, 0::2] = -np.sin(self.dip) * load
        self.weight[:, 1::2] = -np.cos(self.dip) * load

    # ---------------------------------------------------------------- mechanics
    def _strain_rates(self):
        return np.einsum("eqca,ea->eqc", self.B, self.v[self.nodes].reshape(-1, 18))

    def _forces(self):
        """What the wall, the sheet and the far end add to the balance of forces, node by node."""
        stress = self._strain_rates() * (self.eta * self.area)[..., None] * STRESS
        f = np.einsum("eqca,eqc->ea", self.B, stress) - np.einsum("eia,ei->ea", self.G, self.p) - self.weight
        self.force = np.bincount(self.unknowns.ravel(), f.ravel(), self.size).reshape(-1, 2)
        self.on_wall = np.maximum(self.force[self.at_wall, 0], 0.0)         # sand can be pressed, not pulled
        self.on_base = np.maximum(self.force[self.at_base, 1], 0.0)

    def _soften(self):
        """The viscosity that keeps the stress at or below the strength of the sand."""
        e = self._strain_rates()
        self.rate = np.hypot(0.5 * (e[..., 0] - e[..., 1]), 0.5 * e[..., 2])
        pressure = np.einsum("eqi,ei->eq", self.psi, self.p)
        strength = self.cohesion * np.cos(self.phi) + np.sin(self.phi) * np.maximum(pressure, 0.0)
        self.eta = np.minimum(self.stiff, strength / np.maximum(2.0 * self.rate, 1e-12)) + self.damper

    def _sweep(self, dt):
        """Solve once with the present viscosity and find the next one. Returns the largest change of velocity."""
        half = (self.B * np.sqrt((self.eta * self.area)[..., None] * STRESS)[..., None]).reshape(-1, 27, 18)
        K = np.matmul(half.transpose(0, 2, 1), half) + self.K_volume
        f = self.weight + np.einsum("eia,ei->ea", self.G, self.p)
        if dt:
            # The surface will have moved by the end of the step, and its new weight is counted now.
            # Otherwise soft sand would slosh (Kaus et al., 2010).
            width = np.diff(self.x)
            lift = np.cos(self.dip) * dt * EDGE * width[:, None, None]
            K[self.top[:, None, None], SURFACE[:, None], SURFACE] += lift
            along = np.einsum("eab,eb->ea", lift, self.v[self.nodes[self.top, 2::3], 0])
            f[self.top[:, None], SURFACE] += along * (np.diff(self.height) / width)[:, None]
        f = np.where(self.cell_fixed, 0.0, f - np.einsum("eab,eb->ea", K, self.cell_given))
        A = np.bincount(self.place, (K * self.free)[self.lower], (self.band + 1) * self.size)
        A = A.reshape(self.band + 1, self.size, order="F")
        b = np.bincount(self.unknowns.ravel(), f.ravel(), self.size)
        fixed = self.fixed.ravel()
        A[0, fixed], b[fixed] = 1.0, self.given.ravel()[fixed]

        # Friction acts against the slip, in proportion to the force that pressed last time.
        slip, rise = self.v[self.at_base, 0] + 1.0, self.v[self.at_wall, 1]
        drag = self.mu_base * self.on_base / np.hypot(slip, self.creep) * ~self.fixed[self.at_base, 0]
        A[0, 2 * self.at_base] += drag
        b[2 * self.at_base] -= drag                                         # the sheet moves at a speed of -1
        A[0, 2 * self.at_wall + 1] += (
            self.mu_wall * self.on_wall / np.hypot(rise, self.creep) * ~self.fixed[self.at_wall, 1])

        old = self.v
        self.v = solveh_banded(A, b, lower=True, overwrite_ab=True, overwrite_b=True,
                               check_finite=False).reshape(-1, 2)
        self.p = self.p - VOLUME * np.einsum("eia,ea->ei", self.D, self.v[self.nodes].reshape(-1, 18))
        self.drag = drag * (self.v[self.at_base, 0] + 1.0)
        self._forces()
        self._soften()
        self.sweeps += 1
        return np.abs(self.v - old).max()

    def settle(self, sweeps=100, tol=1e-5):
        """Find the flow of the sand as it lies, without letting it move."""
        for _ in range(sweeps):
            if self._sweep(0.0) < tol:
                break
        return self

    @property
    def push(self):
        """The force of the wall on the sand."""
        return float(self.on_wall.sum())

    def mean_speed(self):
        """Speed along the box, averaged over each column of nodes: 0 is that of the wall, -1 that of the sheet."""
        return self.v[:, 0].reshape(self.columns, self.rows) @ _simpson(self.ny)

    # ---------------------------------------------------------------- the surface
    def _move(self, dt):
        """Carry the sand from column to column. What leaves one enters the next."""
        h, x, speed = self.height, self.x, self.mean_speed()
        jump = np.diff(h)
        uphill = jump[:-1] * jump[1:] > 0.0
        slope = np.zeros_like(h)                                            # limited, so that no bump grows
        slope[1:-1][uphill] = (2.0 * jump[:-1] * jump[1:])[uphill] / (jump[:-1] + jump[1:])[uphill]
        flux = speed[1::2] * np.where(speed[1::2] > 0.0, h[:-1] + 0.5 * slope[:-1], h[1:] - 0.5 * slope[1:])
        flux = np.concatenate([[0.0], flux, [speed[-1] * self.incoming]])
        width = np.diff(np.concatenate([x[:1], 0.5 * (x[1:] + x[:-1]), x[-1:]]))
        h = h - dt * np.diff(flux) / width
        if self.rain:
            lost = np.maximum(h - self.incoming, 0.0) * -np.expm1(-self.rain * dt)
            self.eroded += float(lost @ width)
            h = h - lost
        self.height = self._slump(h, width)
        self.time += dt

    def _slump(self, h, width):
        """Sand does not stay where it is steeper than its angle of friction."""
        most = np.tan(self.phi) * np.diff(self.x)
        for _ in range(200):
            over = np.diff(h)
            over = np.sign(over) * np.maximum(np.abs(over) - most, 0.0)
            if np.abs(over).max() < 1e-3 * most[0]:
                break
            moved = 0.5 * over / (1.0 / width[1:] + 1.0 / width[:-1])       # volume that goes one place towards the wall
            h = h + np.diff(np.concatenate([[0.0], moved, [0.0]])) / width
        return h

    def run(self, until, dt=0.1, sweeps=10, tol=1e-3, stages=()):
        """Pull the sheet until the time ``until``.

        Returns the :class:`Stage` at each of the times ``stages``. ``history``
        gets a line for every step: time, slope and length of the triangle that
        stands for the relief, and the push.
        """
        if self.sweeps == 0:
            self.settle(40, tol)
        waiting, kept = sorted(stages), []
        while self.time < until - 1e-9:
            step = min([dt, until - self.time] + [t - self.time for t in waiting[:1] if t > self.time + 1e-9])
            for _ in range(sweeps):
                if self._sweep(step) < tol:
                    break
            self._carry(step)
            self._move(step)
            self._shape()
            self._trim()
            if self.height[-2] - self.incoming > 0.02:
                raise RuntimeError(f"the wedge reached the far end at time {self.time:.1f}: the box is too short")
            self.history.append((self.time, *triangle(self.x, self.height - self.incoming), self.push))
            if waiting and self.time > waiting[0] - 1e-9:
                kept.append(Stage(self))
                waiting.pop(0)
        return kept

    # ---------------------------------------------------------------- grains
    def velocity(self, x, y):
        """(vx, vy) at any points of the sand, from the parabolas of their cells."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        across = np.clip(x / self.x[-1], 0.0, 1.0) * self.nx
        up = np.clip(y / np.interp(x, self.x, self.height), 0.0, 1.0) * self.ny
        i, j = np.minimum(across.astype(int), self.nx - 1), np.minimum(up.astype(int), self.ny - 1)
        a, b = _parabolas(2.0 * (across - i) - 1.0)[0], _parabolas(2.0 * (up - j) - 1.0)[0]
        return np.einsum("pa,pb,pabc->cp", a, b, self.v[self.nodes[i * self.ny + j]].reshape(-1, 3, 3, 2))

    def _pour(self, grain):
        """Strew the grains, each with the height above the base at which it was laid down."""
        n = max(1, int(round(1.0 / grain)))
        self.spacing, self.waiting, self.laid = grain, 0.0, (np.arange(n) + 0.5) / n
        x = np.arange(0.5 * grain, self.x[-1], grain)
        self.grain_x, self.grain_layer = np.repeat(x, n), np.tile(self.laid, len(x))
        self.grain_y = self.grain_layer * np.interp(self.grain_x, self.x, self.height)

    def _carry(self, dt):
        """Move the grains, and let new ones in at the far end."""
        x, y, end = self.grain_x, self.grain_y, self.x[-1]
        vx, vy = self.velocity(x, y)
        vx, vy = self.velocity(np.clip(x + 0.5 * dt * vx, 0.0, end), y + 0.5 * dt * vy)
        x, y, layer = np.clip(x + dt * vx, 0.0, end), y + dt * vy, self.grain_layer
        self.waiting += dt
        while self.waiting >= self.spacing:
            self.waiting -= self.spacing
            x = np.concatenate([x, np.full(self.laid.size, end - self.waiting - 0.5 * self.spacing)])
            y, layer = np.concatenate([y, self.laid * self.incoming]), np.concatenate([layer, self.laid])
        self.grain_x, self.grain_y, self.grain_layer = x, y, layer

    def _trim(self):
        """Keep the grains in the sand. Those that the rain has reached are gone."""
        surface = np.interp(self.grain_x, self.x, self.height)
        if self.rain:
            stay = self.grain_y < surface + 0.25 * self.spacing
            self.grain_x, self.grain_y = self.grain_x[stay], self.grain_y[stay]
            self.grain_layer, surface = self.grain_layer[stay], surface[stay]
        self.grain_y = np.clip(self.grain_y, 0.0, surface)


class Stage:
    """What a picture of a :class:`Sandbox` needs, at one time."""

    def __init__(self, box):
        self.time, self.x, self.height = box.time, box.x, box.height
        self.grains, self.grain_layer = np.stack([box.grain_x, box.grain_y], axis=1), box.grain_layer
        # The points at which the cells know their strain rate stand in columns, three to a cell.
        self.across, self.up = (
            (np.add.outer(np.arange(n), 0.5 * (GAUSS + 1.0)) / n).ravel() for n in (box.nx, box.ny))
        self.rate = box.rate.reshape(box.nx, box.ny, 3, 3).transpose(0, 2, 1, 3).reshape(3 * box.nx, 3 * box.ny)

    def _grid(self, x, y):
        X, Y = np.meshgrid(x, y)
        surface = np.interp(X, self.x, self.height)
        return X, Y, surface, Y <= surface

    def layers(self, x, y):
        """The layer at each point of the grid (y, x): the height, from 0 to 1, at which it was laid down.
        Not a number above the sand."""
        X, Y, _, inside = self._grid(x, y)
        _, nearest = cKDTree(self.grains).query(np.stack([X, Y], axis=-1))
        return np.where(inside, self.grain_layer[nearest], np.nan)

    def strain_rate(self, x, y):
        """How fast the sand deforms at each point of the grid (y, x). Not a number above the sand."""
        X, Y, surface, inside = self._grid(x, y)
        known = RegularGridInterpolator((self.across, self.up), self.rate, bounds_error=False, fill_value=None)
        where = np.stack([X / self.x[-1], np.where(inside, Y / surface, 1.0)], axis=-1)
        return np.where(inside, np.maximum(known(where), 0.0), np.nan)


# --------------------------------------------------------------------------
# Whole experiments, as functions that another process can be asked to run
# --------------------------------------------------------------------------
def experiment(until, stages=(), dt=0.1, **options):
    """Build a :class:`Sandbox` with these options and pull its sheet until the time ``until``.

    Returns ``time``, ``slope``, ``length`` and ``push`` for every step, the
    ``stages`` asked for, and the volume that was ``eroded``.
    """
    box = Sandbox(**options)
    kept = box.run(until, dt=dt, stages=stages)
    time, slope, length, push = np.array(box.history).T
    return SimpleNamespace(time=time, slope=slope, length=length, push=push, stages=kept, eroded=box.eroded)


def rides(slope, friction=30.0, base=10.0, cells=(120, 8), sweeps=200):
    """Push a wedge that has been piled up by hand. How much of the push arrives near its toe?

    1 if the wedge rides along as a whole, 0 if it breaks at the back and its
    front stays on the sheet. Its base is flat, and a thin film of sand lies in
    front of it.
    """
    film = 0.02
    run = (1.0 - film) / np.tan(np.radians(slope))
    x = np.linspace(0.0, 1.08 * run, cells[0] + 1)
    box = Sandbox(x[-1], cells, friction=friction, base=base, grain=0.5,
                  surface=np.maximum(1.0 - x * np.tan(np.radians(slope)), film)).settle(sweeps)
    return 1.0 + float(np.interp(0.9 * run, np.linspace(0.0, x[-1], box.columns), box.mean_speed()))
