"""
Rheological and thermal scaffolding for lithospheric extension and shortening.

What the lithosphere models of Parts 3 and 5 are made of: layer structure,
dislocation creep, Drucker-Prager yielding with strain weakening, and
conductive geotherms. Everything here is plain NumPy, so a set-up can be
inspected, plotted and tested before any finite-element code runs, and the
first check on any lithosphere model, its strength envelope, needs no solver.

Where the numbers come from
---------------------------
The column, its friction and cohesion and the way they weaken follow the
continental-extension set-up of

    Naliboff, J. and Buiter, S. (2015), Rift reactivation and migration during
    multiphase extension, Earth Planet. Sci. Lett. 421, 58-67.
    https://doi.org/10.1016/j.epsl.2015.03.050

as configured in ASPECT's `continental_extension` cookbook. The flow laws are
those of the laboratory:

    wet quartzite   Gleason & Tullis (1995), Tectonophysics 247, 1-23,
                    https://doi.org/10.1016/0040-1951(95)00011-B
    wet anorthite   Rybacki et al. (2006), J. Geophys. Res. 111, B03203, at a
                    water fugacity of 1 MPa,
                    https://doi.org/10.1029/2005JB003663
    dry olivine     Hirth & Kohlstedt (2003), AGU Geophys. Monogr. 138, 83-105,
                    https://doi.org/10.1029/138GM06

`laboratory_prefactor` converts their constants to the form a model needs. The
values are taken from these publications; no code is taken from ASPECT.
"""

from dataclasses import dataclass

import numpy as np

__all__ = [
    "Layer", "UPPER_CRUST", "LOWER_CRUST", "MANTLE_LITHOSPHERE", "ASTHENOSPHERE",
    "DEFAULT_COLUMN", "R_GAS", "laboratory_prefactor",
    "geotherm", "heat_flow_for_base_temperature", "scaled_column",
    "heat_flow_for_moho_temperature", "plate_geotherm",
    "dislocation_creep_viscosity", "drucker_prager_yield_stress",
    "strain_weakening_factor", "effective_viscosity", "strength_envelope",
    "breaking_layers", "columns_in_a_row", "half_width",
]

#: Universal gas constant, J/(mol K).
R_GAS = 8.314


def laboratory_prefactor(A, n):
    """The prefactor of a published flow law, in the form the models use.

    A creep experiment squeezes a cylinder and reports its axial strain rate as
    ``A`` (MPa^-n s^-1) times the differential stress to the power ``n``. A model
    works with the second invariants of strain rate and stress instead. For a
    cylinder in compression the differential stress is sqrt(3) times the stress
    invariant and the axial strain rate 2 / sqrt(3) times the strain-rate
    invariant, so the same law written in invariants has

        A_II = 3^((n + 1) / 2) / 2 * A

    and a factor 10^(-6 n) takes MPa to Pa. Returns A_II in Pa^-n s^-1.
    """
    return 3.0 ** ((n + 1.0) / 2.0) / 2.0 * A * 1e-6 ** n


@dataclass(frozen=True)
class Layer:
    """One lithospheric layer: geometry, density, flow law and yield parameters.

    The dislocation-creep law is the usual form

        eta = 0.5 * A^(-1/n) * epsII^((1-n)/n) * exp((E + P V) / (n R T))

    with ``A`` the prefactor, ``n`` the stress exponent, ``E`` the activation
    energy, ``V`` the activation volume and epsII the second invariant of the
    strain rate, sqrt(0.5 e:e).
    """

    name: str
    thickness_km: float
    density: float             # kg/m3
    prefactor: float           # A, Pa^-n s^-1
    stress_exponent: float     # n
    activation_energy: float   # E, J/mol
    activation_volume: float   # V, m3/mol
    heat_production: float     # W/m3
    conductivity: float = 2.5  # W/(m K)
    friction_deg: float = 30.0
    cohesion: float = 20e6     # Pa


# The column of Naliboff & Buiter (2015): wet quartzite over wet anorthite over
# dry olivine. The creep rate of wet anorthite is proportional to the fugacity of
# water, which is in the units of its prefactor and taken as 1 MPa here.
UPPER_CRUST = Layer("upper crust", 20.0, 2700.0,
                    prefactor=laboratory_prefactor(1.1e-4, 4.0),
                    stress_exponent=4.0,
                    activation_energy=223e3, activation_volume=0.0,
                    heat_production=1.00e-6)

LOWER_CRUST = Layer("lower crust", 20.0, 2900.0,
                    prefactor=laboratory_prefactor(10**0.2, 3.0),
                    stress_exponent=3.0,
                    activation_energy=345e3, activation_volume=0.0,
                    heat_production=0.25e-6)

MANTLE_LITHOSPHERE = Layer("mantle lithosphere", 60.0, 3300.0,
                           prefactor=laboratory_prefactor(1.1e5, 3.5),
                           stress_exponent=3.5,
                           activation_energy=530e3, activation_volume=18e-6,
                           heat_production=0.0)

#: Same flow law as the mantle lithosphere; separated because it is
#: thermally, not compositionally, distinct.
ASTHENOSPHERE = Layer("asthenosphere", 0.0, 3300.0,
                      prefactor=laboratory_prefactor(1.1e5, 3.5),
                      stress_exponent=3.5,
                      activation_energy=530e3, activation_volume=18e-6,
                      heat_production=0.0)

#: 20 km upper crust / 20 km lower crust / 60 km mantle lithosphere = 100 km.
DEFAULT_COLUMN = (UPPER_CRUST, LOWER_CRUST, MANTLE_LITHOSPHERE)


# --------------------------------------------------------------------------
# Thermal structure
# --------------------------------------------------------------------------
def geotherm(depth_km, column=DEFAULT_COLUMN, surface_T=273.0,
             surface_heat_flow=0.055):
    """Steady-state conductive geotherm through a layered column.

    Integrates downwards through each layer, carrying the heat flux and
    reducing it by the radiogenic production of the layer above:

        dT/dz = q(z) / k        q(z) = q_top - A z

    Returns temperature in K at each ``depth_km``.

    A straight line between the same two end temperatures would make the crust
    too cold: heat production is what steepens the geotherm near the surface,
    and so what brings the brittle-ductile transitions up.
    """
    depth_km = np.atleast_1d(np.asarray(depth_km, dtype=float))
    T = np.empty_like(depth_km)

    boundaries, acc = [], 0.0
    for lay in column:
        acc += lay.thickness_km
        boundaries.append(acc)

    # Temperature and flux at the top of each layer.
    T_top, q_top, z_top = [surface_T], [surface_heat_flow], [0.0]
    for lay, z_bot in zip(column, boundaries):
        h = lay.thickness_km * 1e3
        q_b = q_top[-1] - lay.heat_production * h
        T_b = (T_top[-1] + q_top[-1] * h / lay.conductivity
               - lay.heat_production * h**2 / (2 * lay.conductivity))
        T_top.append(T_b)
        q_top.append(q_b)
        z_top.append(z_bot)

    for i, d in enumerate(depth_km):
        k = min(np.searchsorted(boundaries, d, side="right"), len(column) - 1)
        lay = column[k]
        dz = (d - z_top[k]) * 1e3
        T[i] = (T_top[k] + q_top[k] * dz / lay.conductivity
                - lay.heat_production * dz**2 / (2 * lay.conductivity))
    return T if T.size > 1 else float(T[0])


def heat_flow_for_base_temperature(T_base, column=DEFAULT_COLUMN,
                                   surface_T=273.0):
    """Surface heat flow that puts ``T_base`` at the bottom of ``column``.

    For comparing columns this is the way round to work. The temperature at the
    base belongs to the mantle adiabat, around 1600 K, and is the same under
    all of them; the surface heat flow is what differs. Prescribing the heat
    flow would give each column a mantle of its own.

    The steady geotherm is a linear function of the surface heat flow, so two
    evaluations determine it exactly.
    """
    depth = sum(l.thickness_km for l in column)
    a = float(np.atleast_1d(geotherm(depth, column, surface_T, 0.0))[0])
    b = float(np.atleast_1d(geotherm(depth, column, surface_T, 1.0))[0]) - a
    return (T_base - a) / b


def heat_flow_for_moho_temperature(T_moho, column=DEFAULT_COLUMN,
                                   surface_T=273.0):
    """Surface heat flow that puts ``T_moho`` (K) at the base of the crust.

    The crust is every layer of ``column`` but the last. As for
    :func:`heat_flow_for_base_temperature`, the conductive geotherm is affine in
    the surface flux, so the answer is exact.
    """
    moho = sum(l.thickness_km for l in column[:-1])
    a = float(np.atleast_1d(geotherm(moho, column, surface_T, 0.0))[0])
    b = float(np.atleast_1d(geotherm(moho, column, surface_T, 1.0))[0]) - a
    return (T_moho - a) / b


def plate_geotherm(depth_km, T_moho, column=DEFAULT_COLUMN, surface_T=273.0,
                   T_adiabat=1613.0):
    """Geotherm of a lithosphere defined by its Moho temperature.

    The Moho temperature is the variable that the regime diagrams of collision
    are drawn in (Toussaint et al. 2004; Burov & Yamato 2008), and it stands
    for the thermal age of the plate: about 450 degC under a craton, 900 degC
    under young or recently thinned lithosphere. Given it, everything else
    follows. The crust conducts with its own heat production; the mantle
    beneath carries the remaining flux down a straight line until the
    temperature reaches the adiabat, and stays there. That depth is the base of
    the thermal lithosphere, so a hotter Moho means a thinner plate over the
    same mantle — not a hotter mantle.

    Returns ``(T, info)`` with ``T`` in K at ``depth_km`` and ``info`` a dict
    holding the surface heat flow, the mantle heat flow (both W/m2) and the
    depth of the base of the lithosphere (km).
    """
    depth_km = np.atleast_1d(np.asarray(depth_km, dtype=float))
    q0 = heat_flow_for_moho_temperature(T_moho, column, surface_T)
    moho = sum(l.thickness_km for l in column[:-1])
    q_mantle = q0 - sum(l.heat_production * l.thickness_km * 1e3
                        for l in column[:-1])
    if q_mantle <= 0.0:
        raise ValueError(
            f"a Moho at {T_moho - 273.15:.0f} degC is colder than the crust's own "
            "heat production allows: the mantle heat flow would be negative")
    T = np.minimum(np.atleast_1d(geotherm(depth_km, column, surface_T, q0)),
                   T_adiabat)
    lab = moho + (T_adiabat - T_moho) * column[-1].conductivity / q_mantle / 1e3
    info = dict(surface_heat_flow=q0, mantle_heat_flow=q_mantle,
                lithosphere_km=lab)
    return (T if T.size > 1 else float(T[0])), info


def scaled_column(crust_km, mantle_km=None, column=DEFAULT_COLUMN):
    """The default column with the crust rescaled to ``crust_km`` in total.

    Upper and lower crust keep their 1:1 ratio; the mantle lithosphere takes up
    the slack so the column depth stays at 100 km, which is what the fixed
    domain requires.
    """
    from dataclasses import replace
    uc, lc, ml = column
    half = crust_km / 2.0
    total = sum(l.thickness_km for l in column)
    mantle = mantle_km if mantle_km is not None else total - crust_km
    return (replace(uc, thickness_km=half),
            replace(lc, thickness_km=half),
            replace(ml, thickness_km=mantle))


def lithostatic_pressure(depth_km, column=DEFAULT_COLUMN, g=9.81):
    """Lithostatic pressure (Pa) at depth, integrating layer densities."""
    depth_km = np.atleast_1d(np.asarray(depth_km, dtype=float))
    P = np.zeros_like(depth_km)
    for i, d in enumerate(depth_km):
        remaining, acc = d, 0.0
        for lay in column:
            t = min(remaining, lay.thickness_km)
            if t <= 0:
                break
            acc += lay.density * g * t * 1e3
            remaining -= t
        if remaining > 0:                       # below the column
            acc += column[-1].density * g * remaining * 1e3
        P[i] = acc
    return P if P.size > 1 else float(P[0])


# --------------------------------------------------------------------------
# Rheology
# --------------------------------------------------------------------------
def dislocation_creep_viscosity(layer, T, strain_rate, pressure=0.0):
    """Effective viscosity (Pa s) for dislocation creep.

        eta = 0.5 A^(-1/n) epsII^((1-n)/n) exp((E + P V) / (n R T))

    With n between 3 and 4, doubling the strain rate lowers the viscosity by
    about 40 percent: rock that shears faster is weaker, which helps shear zones
    to localise.
    """
    n = layer.stress_exponent
    return (0.5 * layer.prefactor ** (-1.0 / n)
            * np.asarray(strain_rate, dtype=float) ** ((1.0 - n) / n)
            * np.exp((layer.activation_energy + pressure * layer.activation_volume)
                     / (n * R_GAS * np.asarray(T, dtype=float))))


def strain_weakening_factor(plastic_strain, start=0.5, end=1.5, final=0.25):
    """Linear plastic strain weakening, after Naliboff & Buiter (2015).

    Friction angle and cohesion are scaled by 1 at strain <= ``start``, falling
    linearly to ``final`` at strain >= ``end``.

    Without this a model localises briefly and then re-hardens; strain
    weakening is what lets a fault, once formed, keep slipping — and therefore
    what produces a rift rather than diffuse thinning.
    """
    e = np.asarray(plastic_strain, dtype=float)
    f = 1.0 + (final - 1.0) * (e - start) / (end - start)
    return np.clip(f, min(final, 1.0), max(final, 1.0))


def drucker_prager_yield_stress(pressure, friction_deg=30.0, cohesion=20e6,
                                weakening=1.0):
    """Drucker-Prager yield stress (Pa), with optional strain weakening.

        sigma_y = C cos(phi) + P sin(phi)

    Both cohesion and friction are scaled by ``weakening``.
    """
    phi = np.radians(friction_deg) * np.asarray(weakening, dtype=float)
    return (np.asarray(cohesion) * weakening * np.cos(phi)
            + np.asarray(pressure, dtype=float) * np.sin(phi))


def effective_viscosity(layer, T, strain_rate, pressure, plastic_strain=0.0,
                        eta_min=1e18, eta_max=1e26, weight=None):
    """Viscosity actually used by the solver: the weaker of creep and yielding.

    The plastic branch is expressed as a viscosity, ``eta_plast = sigma_y /
    (2 epsII)``, and combined with the ductile branch by taking the minimum —
    the material deforms by whichever mechanism is easier. Bounds follow the
    cookbook: 1e18 to 1e26 Pa s.

    ``pressure`` is the mean stress, which friction depends on. The creep law
    takes the ``weight`` of the rock above instead, as the drivers do, if it is
    given.
    """
    eta_creep = dislocation_creep_viscosity(layer, T, strain_rate,
                                            pressure if weight is None else weight)
    w = strain_weakening_factor(plastic_strain)
    sy = drucker_prager_yield_stress(pressure, layer.friction_deg,
                                     layer.cohesion, w)
    eta_plast = sy / (2.0 * np.asarray(strain_rate, dtype=float))
    return np.clip(np.minimum(eta_creep, eta_plast), eta_min, eta_max)


def strength_envelope(depth_km=None, strain_rate=1e-15, column=DEFAULT_COLUMN,
                      mode="extension", plastic_strain=0.0, damper=0.0,
                      temperature=None, **kw):
    """Differential stress a lithosphere supports at each depth, pulled or pushed.

    Returns a dict with depth, temperature, the ductile and brittle stresses
    separately, and the governing (weaker) one. Plot it before running any
    lithosphere model: it shows where the brittle-ductile transitions are and
    which layers can flow.

    Both stresses are differential stresses, in plane strain twice the second
    invariant. Creep supports 4 eta epsII. Rock breaks at 2 (C cos phi + P sin phi),
    and there the sign of the deformation comes in. The pressure P is the mean
    stress, and only the vertical stress is the weight W of the rock above.
    Pulling makes the horizontal stress smaller than that and P with it;
    pushing makes both larger: P = W -+ stress / 2. Solved for the stress,

        2 (C cos phi + W sin phi) / (1 + sin phi)     ``mode="extension"``
        2 (C cos phi + W sin phi) / (1 - sin phi)     ``mode="shortening"``

    With 30 degrees of friction rock is three times as strong pushed as it is
    pulled.

    ``damper`` (Pa s) is a viscosity in parallel with the plastic element, as in
    the drivers; it adds 4 damper epsII to the stress at which rock breaks. The
    temperature is the steady geotherm of the column unless ``temperature`` (K,
    at ``depth_km``) is given. ``weight`` and ``pressure`` in the result are W and
    P, in Pa.
    """
    if mode not in ("extension", "shortening"):
        raise ValueError(f"mode must be 'extension' or 'shortening', not {mode!r}")
    if depth_km is None:
        depth_km = np.linspace(0.0, sum(l.thickness_km for l in column), 400)
    depth_km = np.asarray(depth_km, dtype=float)

    T = (np.atleast_1d(geotherm(depth_km, column, **kw)) if temperature is None
         else np.broadcast_to(np.asarray(temperature, dtype=float), depth_km.shape))
    W = np.atleast_1d(lithostatic_pressure(depth_km, column))

    boundaries, acc = [], 0.0
    for lay in column:
        acc += lay.thickness_km
        boundaries.append(acc)

    sign = 1.0 if mode == "shortening" else -1.0
    w = strain_weakening_factor(plastic_strain)
    ductile = np.empty_like(depth_km)
    brittle = np.empty_like(depth_km)
    for i, d in enumerate(depth_km):
        k = min(np.searchsorted(boundaries, d, side="right"), len(column) - 1)
        lay = column[k]
        eta = dislocation_creep_viscosity(lay, T[i], strain_rate, W[i])
        ductile[i] = 4.0 * eta * strain_rate
        at_weight = 2.0 * drucker_prager_yield_stress(
            W[i], lay.friction_deg, lay.cohesion, w) + 4.0 * damper * strain_rate
        brittle[i] = at_weight / (1.0 - sign * np.sin(np.radians(lay.friction_deg * w)))

    strength = np.minimum(ductile, brittle)
    return dict(depth_km=depth_km, temperature=T, weight=W,
                pressure=W + 0.5 * sign * strength,
                ductile_MPa=ductile / 1e6, brittle_MPa=brittle / 1e6,
                strength_MPa=strength / 1e6, strain_rate=strain_rate)


def breaking_layers(envelope, column=DEFAULT_COLUMN):
    """How much (km) of each layer of a column breaks before it flows.

    ``envelope`` is what `strength_envelope` returned for the column, on evenly
    spaced depths. What is left of each layer gives way by creep. These are the
    sheets that carry the load when the plate is bent.
    """
    z = envelope["depth_km"]
    breaks = envelope["brittle_MPa"] < envelope["ductile_MPa"]
    base = np.cumsum([layer.thickness_km for layer in column])
    top = np.concatenate([[0.0], base[:-1]])
    return np.array([np.count_nonzero(breaks & (z >= a) & (z < b)) * (z[1] - z[0])
                     for a, b in zip(top, base)])


def columns_in_a_row(x_km, depth_km, temperature, upper_km, moho_km, speed,
                     column=DEFAULT_COLUMN, height_km=0.0, plastic_strain=0.0,
                     damper=0.0, g=9.81):
    """The push that shortens a plate, and how much of it each column takes up.

    A strength envelope says how strong a plate is where it is the same
    everywhere. Where it is not, take the plate for a row of columns that slide
    past each other freely. Each has an envelope of its own, and two things tie
    them together. All of them carry the same push, because nothing holds a
    plate from below. And their rates of shortening add up to the ``speed`` at
    which the ends approach each other. This is the thin sheet of England &
    McKenzie (1982) along one line.

    The push on a column has to do one more thing than break it. A column that
    stands high wants to spread, and one that lies low is squeezed by its
    neighbours. The difference is that of their potential energies per area,

        push = strength(rate) + integral of (W - W_ref) dz,

    with W the weight of the rock above and W_ref that in ``column``, which is
    the undeformed plate and also supplies the materials.

    ``temperature`` (K) and ``plastic_strain`` are ``(depth, x)`` fields on
    ``depth_km`` and ``x_km``, evenly spaced; ``upper_km``, ``moho_km`` and
    ``height_km`` are the depths of the two interfaces and the height of the
    surface along ``x_km``, all as the drivers write them. ``speed`` is in m/s.

    Returns ``(push, rate)``: N/m, and the rate of shortening of each column, 1/s.

        England, P. and McKenzie, D. (1982), A thin viscous sheet model for
        continental deformation, Geophys. J. R. Astron. Soc. 70, 295-321.
        https://doi.org/10.1111/j.1365-246X.1982.tb04969.x
    """
    x, z = np.asarray(x_km, float) * 1e3, np.asarray(depth_km, float)[:, None] * 1e3
    shape = (z.size, x.size)
    T = np.broadcast_to(np.asarray(temperature, float), shape)
    w = strain_weakening_factor(np.broadcast_to(np.asarray(plastic_strain, float), shape))
    h = np.broadcast_to(np.asarray(height_km, float), x.shape) * 1e3
    upper, lower, mantle = column

    def layered(value, top, bottom):
        return np.where(z < top * 1e3, value(upper), np.where(z < bottom * 1e3, value(lower), value(mantle)))

    def weight(rho):
        """What lies on each depth inside the box, Pa."""
        dz = np.diff(z, axis=0, prepend=0.0)
        above = np.vstack([rho[:1], 0.5 * (rho[1:] + rho[:-1])])
        return g * np.cumsum(above * dz, axis=0)

    top, moho = np.asarray(upper_km, float), np.asarray(moho_km, float)
    W_ref = weight(layered(lambda l: l.density, upper.thickness_km, upper.thickness_km + lower.thickness_km)
                   * np.ones(shape))
    W = np.maximum(weight(layered(lambda l: l.density, top, moho) * np.ones(shape))
                   + upper.density * g * h, 0.0)
    potential = (np.trapezoid(W - W_ref, z[:, 0], axis=0)
                 + 0.5 * upper.density * g * np.maximum(h, 0.0) ** 2)

    # The strength of every column at many rates, as in `strength_envelope`.
    phi = np.radians(layered(lambda l: l.friction_deg, top, moho)) * w
    at_weight = 2.0 * (layered(lambda l: l.cohesion, top, moho) * w * np.cos(phi) + W * np.sin(phi))
    rates = np.logspace(-20, -12, 81)
    strength = np.empty((rates.size, x.size))
    for k, rate in enumerate(rates):
        eta = layered(lambda l: dislocation_creep_viscosity(l, T, rate, W_ref), top, moho)
        brittle = (at_weight + 4.0 * damper * rate) / (1.0 - np.sin(phi))
        strength[k] = np.trapezoid(np.minimum(4.0 * eta * rate, brittle), z[:, 0], axis=0)

    def rate_under(push):
        return np.array([np.exp(np.interp(push - p, s, np.log(rates))) for s, p in zip(strength.T, potential)])

    weakest, strongest = (strength + potential).min(), (strength + potential).max()
    for _ in range(60):                       # halve the interval until the ends move at `speed`
        push = 0.5 * (weakest + strongest)
        if np.trapezoid(rate_under(push), x) < speed:
            weakest = push
        else:
            strongest = push
    return push, rate_under(push)


# --------------------------------------------------------------------------
# Reading a deformed model
# --------------------------------------------------------------------------
def half_width(x_km, vx):
    """Width (km) of the part of a profile that takes up half its deformation.

    ``vx`` is the horizontal velocity along ``x_km``, at the surface for
    instance. Its gradient is the local rate of stretching, or of shortening
    where the ends approach each other. The fastest-deforming parts are
    collected first, wherever they are, until together they account for half of
    the total; the answer is how much of the profile that took. It is half the
    profile when everything deforms alike and the width of the outcrop when
    one shear zone does all the work. Parts that deform the other way are left
    out.
    """
    x, v = np.asarray(x_km, float), np.asarray(vx, float)
    size = np.diff(x)
    taken = np.maximum(np.diff(v) * np.sign(v[-1] - v[0]), 0.0)
    order = np.argsort(taken / size)[::-1]
    size, taken = size[order], taken[order]
    before = np.concatenate([[0.0], np.cumsum(taken)])
    half = 0.5 * before[-1]
    k = min(int(np.searchsorted(before, half, side="left")), taken.size) - 1
    k = max(k, 0)
    part = (half - before[k]) / taken[k] if taken[k] > 0 else 0.0
    return float(size[:k].sum() + part * size[k])
