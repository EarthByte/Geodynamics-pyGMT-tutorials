"""
A section through a plate reconstruction, and the units that take it into a model.

A two-dimensional annulus is a slice through the Earth along a **great circle**.
To drive one with plates, their velocities are read along that circle and split
into two parts: along the slice, which the model can take, and across it, which
it cannot. `section` returns both, so that what is left out can be measured.

G-ADOPT has a function for the same purpose, `GplatesVelocityFunction`, which
serves a three-dimensional shell and puts whole velocity vectors on a sphere. An
annulus has one angle instead of two.

Reading a reconstruction needs `pygplates`. In the project's container both it
and the reconstruction of Müller et al. (2022) are there.
"""

import glob
import os
from types import SimpleNamespace

import numpy as np

__all__ = ["load", "great_circle", "section", "boundaries", "outlines",
           "MANTLE", "model_velocity", "model_time", "rayleigh"]

SECONDS_PER_MYR = 1e6 * 365.25 * 24 * 3600

#: Mean properties of the mantle: depth (m), thermal diffusivity (m2/s), density
#: (kg/m3), gravity (m/s2), thermal expansion (1/K) and the difference in
#: temperature between base and surface (K), without what compression adds.
MANTLE = dict(depth=2890e3, diffusivity=1e-6, density=4400.0, gravity=10.0,
              expansion=2e-5, contrast=2500.0)


def model_velocity(cm_per_year):
    """A velocity in units of kappa / L: 1 cm/yr is 916."""
    return (np.asarray(cm_per_year, dtype=float) * 1e4 / SECONDS_PER_MYR
            * MANTLE["depth"] / MANTLE["diffusivity"])


def model_time(myr):
    """A time in units of L^2 / kappa, which is 265 billion years."""
    return (np.asarray(myr, dtype=float) * SECONDS_PER_MYR
            * MANTLE["diffusivity"] / MANTLE["depth"] ** 2)


def rayleigh(viscosity):
    """Rayleigh number of a mantle with the properties above and this viscosity (Pa s)."""
    m = MANTLE
    return (m["density"] * m["gravity"] * m["expansion"] * m["contrast"] * m["depth"] ** 3
            / (m["diffusivity"] * viscosity))


def great_circle(theta_deg, pole=(90.0, 0.0)):
    """Points at angles ``theta_deg`` along the great circle around ``pole`` (latitude, longitude).

    Around the North Pole that is the equator, and the angle is the longitude.
    Returns the points and the unit vectors along the circle, both as ``(n, 3)``
    arrays of Cartesian components, and the unit vector to the pole.
    """
    lat, lon = np.radians(pole)
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    # The angle starts where the circle comes closest to longitude 0 on the equator.
    start = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.99 else np.array([0.0, 1.0, 0.0])
    a = start - (start @ up) * up
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    th = np.radians(np.asarray(theta_deg, dtype=float))[:, None]
    return np.cos(th) * a + np.sin(th) * b, -np.sin(th) * a + np.cos(th) * b, up


def _latlon(points):
    x, y, z = np.moveaxis(np.asarray(points), -1, 0)
    return np.degrees(np.arcsin(np.clip(z, -1.0, 1.0))), np.degrees(np.arctan2(y, x)) % 360.0


def load(folder):
    """The rotations and the topologies of a reconstruction, from every such file under ``folder``."""
    import pygplates

    def files(*endings):
        return sorted(f for e in endings for f in glob.glob(os.path.join(folder, "**", "*" + e), recursive=True))

    rotations, topologies = files(".rot"), files(".gpml", ".gpmlz")
    if not rotations or not topologies:
        raise FileNotFoundError(f"no rotations (.rot) and topologies (.gpml) under {folder}")
    return SimpleNamespace(rotations=pygplates.RotationModel(rotations),
                           topologies=[pygplates.FeatureCollection(f) for f in topologies])


def section(model, ages, theta_deg, pole=(90.0, 0.0)):
    """Plates and their velocities (cm/yr) along a great circle, at each of ``ages`` (Ma).

    ``along`` is positive in the direction of increasing angle and ``across``
    towards the pole of the circle; along the equator they are the velocities to
    the east and to the north. These two and ``plate`` are arrays of ages by angles.
    """
    import pygplates

    ages, theta_deg = np.atleast_1d(np.asarray(ages, dtype=float)), np.asarray(theta_deg, dtype=float)
    points, along, up = great_circle(theta_deg, pole)
    where = [pygplates.PointOnSphere(*map(float, p)) for p in points]
    shape = (ages.size, theta_deg.size)
    out = SimpleNamespace(age=ages, theta_deg=theta_deg, along=np.zeros(shape), across=np.zeros(shape),
                          plate=np.full(shape, -1), lat=_latlon(points)[0], lon=_latlon(points)[1])
    for i, age in enumerate(ages):
        plates = []
        pygplates.resolve_topologies(model.topologies, model.rotations, plates, float(age))
        find = pygplates.PlatePartitioner(plates, model.rotations)
        for j, point in enumerate(where):
            plate = find.partition_point(point)
            if plate is not None:
                out.plate[i, j] = plate.get_feature().get_reconstruction_plate_id()
        for plate in set(out.plate[i]) - {-1}:
            here = np.flatnonzero(out.plate[i] == plate)
            turn = model.rotations.get_rotation(float(age), int(plate), float(age) + 1.0)
            v = np.array([w.to_xyz() for w in pygplates.calculate_velocities(
                [where[j] for j in here], turn, 1.0, pygplates.VelocityUnits.cms_per_yr)])
            out.along[i, here] = np.sum(v * along[here], axis=1)
            out.across[i, here] = v @ up
    return out


def boundaries(cut, least=1.0):
    """Where plates part or meet along a `section`, faster than ``least`` cm/yr.

    Returns the age, the angle and the rate of each: the velocity on the far side
    minus the one on the near side, positive at a ridge and negative at a trench.
    """
    step = cut.theta_deg[1] - cut.theta_deg[0]
    rate = np.roll(cut.along, -1, axis=1) - cut.along
    i, j = np.nonzero((np.roll(cut.plate, -1, axis=1) != cut.plate) & (np.abs(rate) >= least))
    return SimpleNamespace(age=cut.age[i], theta_deg=(cut.theta_deg[j] + 0.5 * step) % 360.0, rate=rate[i, j])


def outlines(model, age):
    """The plate boundaries at ``age`` (Ma) as a list of lines, each an ``(n, 2)`` array of lon and lat."""
    import pygplates

    plates, shared = [], []
    pygplates.resolve_topologies(model.topologies, model.rotations, plates, float(age), shared)
    lines = []
    for boundary in shared:
        for piece in boundary.get_shared_sub_segments():
            latlon = np.array(piece.get_resolved_geometry().to_lat_lon_list())
            lines.append(latlon[:, ::-1])
    return lines
