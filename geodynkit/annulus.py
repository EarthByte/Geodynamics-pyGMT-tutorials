"""
Exact answers for an annulus, against which T14 holds its model.

The annulus lies between the radii ``RMIN`` and ``RMAX``, one unit apart, with
the ratio of the Earth's core and surface. Its base is at a temperature of 1 and
its surface at 0, and both slip freely.
"""

import numpy as np

__all__ = ["RMIN", "RMAX", "conduction", "conductive_flow", "driven_flow"]

RMIN, RMAX = 1.22, 2.22


def conduction(r):
    """Temperature at radius ``r`` when heat is conducted and nothing moves.

    The same heat passes every circle, and circles get longer outwards, so the
    slope falls as 1/r and the temperature is a logarithm.
    """
    return np.log(RMAX / np.asarray(r, dtype=float)) / np.log(RMAX / RMIN)


def conductive_flow(r):
    """Heat flow per unit length through the circle of radius ``r`` in that state."""
    return 1.0 / (np.asarray(r, dtype=float) * np.log(RMAX / RMIN))


def driven_flow(n, ra):
    """The flow that the temperature cos(n theta) / r drives, as a function of ``(r, theta)``.

    With a stream function F(r) sin(n theta), so that the velocity outwards is
    n F cos(n theta) / r and the velocity along the circles is -F' sin(n theta),
    the curl of the Stokes equation is a biharmonic equation,

        Laplacian(Laplacian(F sin(n theta))) = ra n r**-2 sin(n theta).

    One solution is ra r**2 / (n (n**2 - 4)). To it come the four powers of r that
    solve the equation without buoyancy, in the amounts that let no rock through
    the two circles (F = 0) and put no shear stress on them (F'' = F'/r). ``n``
    is 3 or more: for 1 and 2 two of the powers coincide and a logarithm takes
    the place of one of them.
    """
    if n < 3:
        raise ValueError("n has to be 3 or more")
    powers = np.array([n, -n, n + 2, 2 - n], dtype=float)
    given = ra / (n * (n**2 - 4.0))

    def terms(r, d):
        """The four powers, and r**2, differentiated ``d`` times."""
        p = np.append(powers, 2.0)
        factor = np.prod([p - k for k in range(d)], axis=0) if d else np.ones(5)
        return factor * np.asarray(r, dtype=float)[..., None] ** (p - d)

    edges = np.array([RMIN, RMAX])
    conditions = np.vstack([terms(edges, 0), terms(edges, 2) - terms(edges, 1) / edges[:, None]])
    amounts = np.append(np.linalg.solve(conditions[:, :4], -given * conditions[:, 4]), given)

    def velocity(r, theta):
        r, theta = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(theta, dtype=float))
        return (n * (terms(r, 0) @ amounts) / r * np.cos(n * theta),
                -(terms(r, 1) @ amounts) * np.sin(n * theta))

    return velocity
