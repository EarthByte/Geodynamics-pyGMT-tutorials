"""
A one-dimensional thermal column: conduction, radiogenic heating and melting.

The first question to ask of an orogen is how hot it gets and how long that
takes, and it can be answered without a flow solver. Thicken a column of crust
and it is, at first, *colder* at every depth than it was — each rock has been
carried down with the temperature it had. It then warms, because there is now
twice as much heat-producing crust under the same surface, and it warms slowly:
tens of millions of years. Whether an orogen is still small and cold or has
become large and hot is largely a matter of where it is on that clock (England &
Thompson 1984; Beaumont et al. 2006).

This module is that clock. It solves

    rho c dT/dt = d/dz ( k dT/dz ) + A

on a column with layered conductivity ``k`` and heat production ``A``, and with
melting it replaces the heat capacity ``c`` by an effective one that carries the
latent heat (``geodynkit.melting``).

The scheme is a cell-centred finite volume, backward Euler in time. Finite
volumes rather than finite differences because the scheme then conserves energy
to rounding error by construction, which turns the enthalpy budget from a rough
sanity check into a sharp test of the latent-heat treatment: any imbalance is
the melting model's doing.

    England, P.C. and Thompson, A.B. (1984), Pressure-temperature-time paths of
    regional metamorphism I. Heat transfer during the evolution of regions of
    thickened continental crust, J. Petrol. 25, 894-928.
    https://doi.org/10.1093/petrology/25.4.894

    McKenzie, D. (1978), Some remarks on the development of sedimentary basins,
    Earth Planet. Sci. Lett. 40, 25-32.
    https://doi.org/10.1016/0012-821X(78)90071-7
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import lithosphere as LI

__all__ = ["SECONDS_PER_MYR", "ColumnHistory", "evolve_column", "cell_centres",
           "layer_values", "thicken", "steady_geotherm", "incubate", "channel"]

#: Seconds in a million years (Julian years, as everywhere in the suite).
SECONDS_PER_MYR = 1e6 * 365.25 * 86400.0


@dataclass
class ColumnHistory:
    """What ``evolve_column`` returns.

    ``T`` and ``melt`` are shaped ``(n_saved, n_cells)``. ``budget_error`` is
    the enthalpy imbalance accumulated up to each saved time, as a fraction of
    the heat exchanged so far — see ``evolve_column``.
    """

    z: np.ndarray               # cell-centre depths, m
    time: np.ndarray            # s
    T: np.ndarray               # K
    melt: np.ndarray            # melt fraction
    budget_error: np.ndarray    # dimensionless
    heat_exchanged: np.ndarray  # J/m2, cumulative |sources| + |boundary fluxes|


def cell_centres(depth_km, n):
    """Depths (m) of the centres of ``n`` equal cells spanning ``depth_km``."""
    dz = depth_km * 1e3 / n
    return (np.arange(n) + 0.5) * dz


def layer_values(z, column, attribute):
    """The value of a layer attribute at each depth ``z`` (m).

    ``column`` is a sequence of ``geodynkit.lithosphere.Layer``; below the last
    layer the last layer's value continues.
    """
    z_km = np.asarray(z, dtype=float) / 1e3
    bottoms = np.cumsum([lay.thickness_km for lay in column])
    k = np.minimum(np.searchsorted(bottoms, z_km, side="right"), len(column) - 1)
    values = np.array([getattr(lay, attribute) for lay in column], dtype=float)
    return values[k]


def thicken(column, factor):
    """The same column with every layer ``factor`` times thicker.

    This is homogeneous thickening — pure shear, every layer shortened by the
    same amount. The rocks keep their heat production per unit volume, so the
    thickened crust generates ``factor`` times as much heat per unit area.
    """
    return tuple(replace(lay, thickness_km=lay.thickness_km * factor)
                 for lay in column)


def steady_geotherm(z, column, T_top=273.0, T_bottom=1613.0):
    """Steady conductive geotherm with the temperature fixed at both ends.

    A thin wrapper around ``lithosphere.geotherm`` that finds the surface heat
    flow for which the base of the column is at ``T_bottom``. Returns
    temperature (K) at depths ``z`` (m).
    """
    q0 = LI.heat_flow_for_base_temperature(T_bottom, column, surface_T=T_top)
    return np.atleast_1d(LI.geotherm(np.asarray(z) / 1e3, column,
                                     surface_T=T_top, surface_heat_flow=q0))


def evolve_column(T0, z, dt, nsteps, *, conductivity, heat_production,
                  density=2800.0, cp=1000.0, T_top=273.0, T_bottom=None,
                  q_bottom=None, melt=None, pressure=None, melt_mask=None,
                  scheme="secant", passes=4, save_every=1):
    """March a thermal column forward in time.

    Parameters
    ----------
    T0 : initial temperature at the cell centres ``z`` (K).
    z : cell-centre depths (m), equally spaced; the surface is at ``z = 0``.
    dt, nsteps : timestep (s) and number of steps.
    conductivity, heat_production, density : scalars or per-cell arrays
        (W/m/K, W/m3, kg/m3).
    T_top : surface temperature (K), held fixed.
    T_bottom, q_bottom : give exactly one. Either the temperature at the base
        of the column is held fixed, or a heat flux ``q_bottom`` (W/m2) enters
        through it.
    melt : a ``geodynkit.melting.MeltModel``, or ``None`` for no melting. Needs
        ``pressure`` (Pa at each cell).
    melt_mask : per-cell booleans, ``True`` where the melting model applies.
        The default is everywhere. A crustal solidus says nothing about the
        mantle beneath, so a lithospheric column passes the crustal cells here.
    scheme : how the latent heat is integrated.

        ``"lagged"`` evaluates the effective heat capacity ``cp + L dM/dT`` at
        the start of the step. One linear solve per step. It is first-order
        accurate in time and its energy error is a few percent — and it is the
        form that drops straight into a linear finite-element solve, which is
        why the G-ADOPT driver uses it.

        ``"secant"`` uses ``cp + L (M(T_new) - M(T_old)) / (T_new - T_old)``
        and repeats the solve ``passes`` times so that ``T_new`` is consistent.
        This counts the melt actually produced over the step, so the enthalpy
        budget closes to the accuracy of the iteration.

    Returns a ``ColumnHistory``.

    The budget
    ----------
    Over a step the enthalpy of the column, ``sum rho dz (cp T + L M)``, should
    change by exactly the heat that came in: radiogenic production plus the two
    boundary fluxes. The scheme conserves energy by construction, so the two
    differ only by what the melting treatment gets wrong, and ``budget_error``
    reports that difference as a fraction of the heat exchanged.
    """
    if (T_bottom is None) == (q_bottom is None):
        raise ValueError("give exactly one of T_bottom and q_bottom")
    if melt is not None and pressure is None:
        raise ValueError("a melting model needs the pressure at each cell")
    if scheme not in ("lagged", "secant"):
        raise ValueError(f"unknown scheme {scheme!r}")

    z = np.asarray(z, dtype=float)
    n = z.size
    dz = z[1] - z[0]
    k = np.broadcast_to(np.asarray(conductivity, dtype=float), (n,)).copy()
    A = np.broadcast_to(np.asarray(heat_production, dtype=float), (n,)).copy()
    rho = np.broadcast_to(np.asarray(density, dtype=float), (n,)).copy()
    T = np.asarray(T0, dtype=float).copy()

    # Conductance between neighbouring cells: the harmonic mean of the two
    # conductivities, which is what continuity of heat flux across a layer
    # boundary requires. The boundary faces are half a cell from the centre.
    g = 2.0 * k[:-1] * k[1:] / (k[:-1] + k[1:]) / dz       # W/m2/K, interior
    g_top = 2.0 * k[0] / dz
    g_bot = 2.0 * k[-1] / dz if T_bottom is not None else 0.0

    melts_here = (np.ones(n, dtype=bool) if melt_mask is None
                  else np.broadcast_to(np.asarray(melt_mask, dtype=bool), (n,)))

    def fraction(temp):
        if melt is None:
            return np.zeros(n)
        return np.where(melts_here, melt.fraction(temp, pressure), 0.0)

    def capacity(T_old, T_new):
        if melt is None:
            return np.full(n, cp)
        if scheme == "lagged":
            c = melt.effective_heat_capacity(T_old, pressure, cp)
        else:
            c = melt.secant_heat_capacity(T_old, T_new, pressure, cp)
        return np.where(melts_here, c, cp)

    def solve(T_old, c):
        """One backward-Euler step with heat capacity ``c``."""
        m = rho * c * dz / dt                                # W/m2/K
        diag = m.copy()
        diag[:-1] += g
        diag[1:] += g
        diag[0] += g_top
        diag[-1] += g_bot
        rhs = m * T_old + A * dz
        rhs[0] += g_top * T_top
        rhs[-1] += g_bot * T_bottom if T_bottom is not None else q_bottom
        M = sp.diags([-g, diag, -g], [-1, 0, 1], format="csc")
        return spla.spsolve(M, rhs)

    saved_T, saved_t, saved_err, saved_q = [T.copy()], [0.0], [0.0], [0.0]
    imbalance, exchanged = 0.0, 0.0
    L = 0.0 if melt is None else melt.latent_heat

    for step in range(1, nsteps + 1):
        T_old = T
        T = solve(T_old, capacity(T_old, T_old))
        if melt is not None and scheme == "secant":
            for _ in range(passes - 1):
                T = solve(T_old, capacity(T_old, T))

        # Enthalpy gained, against heat received (all per unit area, J/m2).
        gained = np.sum(rho * dz * (cp * (T - T_old)
                                    + L * (fraction(T) - fraction(T_old))))
        q_top = g_top * (T_top - T[0])                       # into the column
        q_bot = g_bot * (T_bottom - T[-1]) if T_bottom is not None else q_bottom
        source = np.sum(A * dz)
        received = dt * (q_top + q_bot + source)
        imbalance += gained - received
        exchanged += dt * (abs(q_top) + abs(q_bot) + source)

        if step % save_every == 0 or step == nsteps:
            saved_T.append(T.copy())
            saved_t.append(step * dt)
            saved_err.append(imbalance / exchanged if exchanged > 0 else 0.0)
            saved_q.append(exchanged)

    Ts = np.array(saved_T)
    melts = (np.zeros_like(Ts) if melt is None
             else np.where(melts_here[None, :],
                           melt.fraction(Ts, np.asarray(pressure)[None, :]), 0.0))
    return ColumnHistory(z=z, time=np.array(saved_t), T=Ts, melt=melts,
                         budget_error=np.array(saved_err),
                         heat_exchanged=np.array(saved_q))


def incubate(reference, factor, duration_myr, *, mantle="root", T_top=273.0,
             T_base=1613.0, melt=None, fertile="crust", n=300, dt_myr=0.25,
             cp=1000.0, scheme="secant", save_every=1):
    """Thicken a lithospheric column and follow it while it warms.

    The experiment of England & Thompson (1984), in its simplest form. A column
    in thermal steady state is thickened homogeneously and instantly by
    ``factor``: every rock is carried down with the temperature it had, so the
    thickened column starts out colder at every depth. It then warms, because
    there is ``factor`` times as much heat-producing crust under the surface.

    With a factor below one the column is stretched instead, and then it is the
    experiment of McKenzie (1978): every rock comes up with the temperature it
    had, asthenosphere fills the room below (``mantle="no root"``), and the
    column starts out hotter and cools.

    Parameters
    ----------
    reference : the column before thickening, a sequence of
        ``geodynkit.lithosphere.Layer`` with the crustal layers first and the
        mantle lithosphere last. It is taken to be in steady state with its base
        at ``T_base``.
    factor : thickening factor (1.5 turns a 35 km crust into 52.5 km, and
        1 / 1.5 one of 35 km into 23.3 km).
    duration_myr : how long to follow it.
    mantle : what lies beneath the thickened crust, which decides how much heat
        the mantle goes on supplying.

        ``"root"`` — the mantle lithosphere thickens with the crust and stays.
        The column is ``factor`` times as deep and its base is held at
        ``T_base``, so the mantle heat flow starts ``factor`` times smaller.

        ``"no root"`` — everything below the original base of the lithosphere
        has been replaced by asthenosphere. The column keeps its original depth
        and ``T_base`` is held there, close beneath the thickened crust.

        a number — the crust alone, with that heat flux (W/m2) entering through
        the Moho. This is how crust-only models are set up (20 mW/m2 in
        Beaumont et al. 2004).
    melt : a ``geodynkit.melting.MeltModel``, or ``None``.
    fertile : the layers the melting model applies to. ``"crust"`` is every
        crustal layer; otherwise give the layer names, for example
        ``("upper crust",)`` for a fertile upper crust over a lower crust that
        does not melt.

    Returns ``(history, layers)``: a ``ColumnHistory`` and the thickened column
    it describes.
    """
    crust_ref, mantle_ref = tuple(reference[:-1]), reference[-1]
    depth_ref = sum(lay.thickness_km for lay in reference)
    crust = thicken(crust_ref, factor)
    moho = sum(lay.thickness_km for lay in crust)

    if mantle == "root":
        layers = crust + thicken((mantle_ref,), factor)
        boundary = dict(T_bottom=T_base)
    elif mantle == "no root":
        if moho >= depth_ref:
            raise ValueError(f"the thickened crust ({moho:g} km) leaves no room "
                             f"above the old base of the lithosphere ({depth_ref:g} km)")
        layers = crust + (replace(mantle_ref, thickness_km=depth_ref - moho),)
        boundary = dict(T_bottom=T_base)
    else:
        layers = crust
        boundary = dict(q_bottom=float(mantle))

    depth = sum(lay.thickness_km for lay in layers)
    z = cell_centres(depth, n)
    # Each rock keeps the temperature it had at depth z / factor. What comes from
    # below the reference column is asthenosphere.
    T0 = np.minimum(steady_geotherm(z / factor, reference, T_top=T_top, T_bottom=T_base), T_base)

    if fertile == "crust":
        fertile = tuple(lay.name for lay in crust)
    names = [lay.name for lay in layers]
    unknown = [name for name in fertile if name not in names]
    if unknown:
        raise ValueError(f"no layer called {unknown[0]!r}; the column has {names}")
    bottoms = np.cumsum([lay.thickness_km for lay in layers])
    index = np.minimum(np.searchsorted(bottoms, z / 1e3, side="right"),
                       len(layers) - 1)
    mask = np.isin(np.array(names)[index], fertile)

    history = evolve_column(
        T0, z, dt_myr * SECONDS_PER_MYR, int(round(duration_myr / dt_myr)),
        conductivity=layer_values(z, layers, "conductivity"),
        heat_production=layer_values(z, layers, "heat_production"),
        density=layer_values(z, layers, "density"), cp=cp, T_top=T_top,
        melt=melt, melt_mask=mask if melt is not None else None,
        pressure=LI.lithostatic_pressure(z / 1e3, layers) if melt is not None else None,
        scheme=scheme, save_every=save_every, **boundary)
    return history, layers


def channel(z, viscosity):
    """How much rock a layer lets through per unit of pressure gradient, m3/(Pa s).

    A layer between two walls that do not move, with a viscosity (Pa s) that varies
    across it, at evenly spaced depths ``z`` (m). Its flow is the integral of
    (z - z0)^2 / viscosity, with z0 the depth at which the shear changes sign, so
    that the velocity is zero at both walls. For one viscosity throughout and a
    thickness h that is Poiseuille's h^3 / (12 viscosity). The strong parts of a
    column let nothing through and can be left in.
    """
    z, ease = np.asarray(z, dtype=float), 1.0 / np.asarray(viscosity, dtype=float)
    z0 = np.sum(z * ease) / np.sum(ease)
    return float(np.sum((z - z0) ** 2 * ease) * (z[1] - z[0]))
