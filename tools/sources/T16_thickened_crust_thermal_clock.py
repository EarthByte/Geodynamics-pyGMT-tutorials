# %% [markdown]
# # T16 — Thickened crust and the thermal clock: when a mountain belt gets hot enough to melt
#
# **Cluster F — Part 5, orogens.** No container needed.
#
# The first question about a mountain belt can be answered without a flow solver. How
# hot does thick crust get, and how long does that take? Young belts are cold. Old
# ones, if they are thick enough, melt inside, and partly molten rock flows, as it is
# thought to do under Tibet. Which of the two a belt is depends above all on the time
# since its crust thickened (England & Thompson, 1984; Beaumont et al., 2006).
#
# This notebook is that clock: conduction in one dimension with radioactive heating
# and melting, in NumPy. It introduces the melting model that T19 puts into a flow
# model, and tests the one delicate part of it, the latent heat, against an exact
# solution. Then it returns to T13, where plates turned out to be too weak to push
# cold lithosphere together. How long does a thick plate have to wait until it can be
# pushed? And how long until it flows by itself?
#
# ## Learning objectives
#
# 1. Explain why thickened crust is at first colder and later hotter than it was, and
#    estimate how long the change takes.
# 2. Read a melt fraction off a solidus and a liquidus, and say how far to trust it.
# 3. Put latent heat into a conduction solver in two ways, and judge both by an exact
#    solution and by their energy budget.
# 4. Say what decides whether thick crust melts after 10 million years, after 60, or
#    never.
# 5. Tell what heat does to the strength of a mountain belt from what melt does to it.
#
# ## Prerequisites and runtime
#
# * T01 for implicit conduction, T13 for the strength of a plate that is pushed.
#   NumPy and SciPy, and pyGMT for one figure.
# * **Measured runtime: about 45 seconds.**

# %%
# === USER CONFIGURATION ===
CRUST_KM = 35.0            # crust before thickening, half upper and half lower
T_BASE = 1613.0            # K at the base of the lithosphere: the mantle adiabat
HEAT = {                   # heat production of upper and lower crust, W/m3
    "Naliboff & Buiter (2015)": (1.00e-6, 0.25e-6),      # the column of Part 3
    "Wolf et al. (2021)": (1.15e-6, 0.50e-6),
    "Beaumont et al. (2004)": (2.00e-6, 0.75e-6),
}
CASE = "Beaumont et al. (2004)"        # the column that is followed in detail
FACTOR = 2.0               # how many times thicker: 35 km of crust become 70
FERTILE = "crust"          # layers that can melt; ("upper crust",) is the alternative
T_END_MYR = 80.0
N_CELLS, DT_MYR = 300, 0.25

# %%
import sys
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import column as CO
from geodynkit import lithosphere as LI
from geodynkit import melting as ME
from geodynkit import plotting

MYR = CO.SECONDS_PER_MYR
YEAR = 86400 * 365.25
t_start = time.perf_counter()


def celsius(kelvin):
    return np.asarray(kelvin) - 273.15


def plate(heat):
    """The lithosphere before thickening. `heat` is a name in HEAT or a pair (W/m3)."""
    upper, lower, mantle = LI.scaled_column(CRUST_KM)
    a_upper, a_lower = HEAT[heat] if isinstance(heat, str) else heat
    return (replace(upper, heat_production=a_upper),
            replace(lower, heat_production=a_lower), mantle)


def thicken(heat, factor=FACTOR, mantle="root", fertile=FERTILE, melt=ME.CRUST):
    """Make the plate `factor` times thicker and follow it for T_END_MYR."""
    return CO.incubate(plate(heat), factor, T_END_MYR, mantle=mantle,
                       T_base=T_BASE, melt=melt, fertile=fertile,
                       n=N_CELLS, dt_myr=DT_MYR)


def at(history, myr):
    """Index of the saved state closest to a time."""
    return int(np.argmin(np.abs(history.time / MYR - myr)))


def crust_of(layers):
    return sum(layer.thickness_km for layer in layers[:-1])


# %% [markdown]
# ## 1. Thicken a plate and it gets colder
#
# Take a lithosphere in thermal steady state and make it twice as thick, crust and
# mantle together, in a time that is short compared with the time heat needs to move.
# Every rock goes down and takes its temperature along. Rock from 20 km now lies at
# 40 km and is as cool as it was. So the thick plate is colder at every depth than the
# one it was made of.
#
# It does not stay that way. Twice as much heat-producing crust now lies under the
# same surface, and the steady state it is heading for is much hotter than the one it
# left. The equation is that of T01 with a source,
#
# $$\rho c_p \frac{\partial T}{\partial t} =
#   \frac{\partial}{\partial z}\!\left(k \frac{\partial T}{\partial z}\right) + A,$$
#
# solved by `geodynkit.column` with finite volumes, implicitly in time. The surface is
# held at 0 °C and the base of the lithosphere at the temperature of the mantle
# adiabat, 1340 °C.

# %%
before = plate(CASE)
q0 = LI.heat_flow_for_base_temperature(T_BASE, before)
radiogenic = sum(layer.heat_production * layer.thickness_km * 1e3 for layer in before)
print(f"the plate before, with the heat production of {CASE}:")
print(f"  surface heat flow {1e3 * q0:.0f} mW/m2, {1e3 * radiogenic:.0f} of it made in the crust")
print(f"  Moho at {celsius(LI.geotherm(CRUST_KM, before, surface_heat_flow=q0)):.0f} °C\n")

kept, layers = thicken(CASE)
gone, layers_gone = thicken(CASE, mantle="no root")
z_km, moho_km = kept.z / 1e3, crust_of(layers)
T_before = CO.steady_geotherm(kept.z, before, T_bottom=T_BASE)
T_steady = CO.steady_geotherm(kept.z, layers, T_bottom=T_BASE)

print(f"the plate made {FACTOR:g} times thicker: Moho at {moho_km:.0f} km, base at "
      f"{sum(layer.thickness_km for layer in layers):.0f} km")
print(f"{'depth':>8} {'before':>8} {'just after':>11} {'after 80 Myr':>13} {'steady state':>13}")
for d in (20.0, 35.0, 50.0, moho_km):
    i = np.argmin(np.abs(z_km - d))
    print(f"{d:>5.0f} km {celsius(T_before[i]):>6.0f} °C {celsius(kept.T[0, i]):>8.0f} °C "
          f"{celsius(kept.T[-1, i]):>10.0f} °C {celsius(T_steady[i]):>10.0f} °C")


def moho_heat_flow(history, layers):
    """Heat that comes up through the Moho at each time, mW/m2."""
    first = np.searchsorted(history.z / 1e3, crust_of(layers))          # top mantle cell
    slope = np.diff(history.T[:, first:first + 2], axis=1)[:, 0] / (history.z[1] - history.z[0])
    return 1e3 * layers[-1].conductivity * slope


rho_cp = before[0].density * 1000.0
diffusivity = before[0].conductivity / rho_cp
print(f"\nradioactivity warms rock by {1e-6 / rho_cp * MYR:.0f} K per million years and "
      f"microwatt per cubic metre;\nconduction across the thick crust takes L²/(π²κ) = "
      f"{(moho_km * 1e3) ** 2 / (np.pi ** 2 * diffusivity) / MYR:.0f} Myr\n")
for name, h, lay in (("root kept", kept, layers), ("root gone", gone, layers_gone)):
    q = moho_heat_flow(h, lay)
    print(f"heat through the Moho, {name}: " + ", ".join(
        f"{q[at(h, t)]:.0f} mW/m2 after {t:.0f} Myr" for t in (1, 10, 50)))
assert (kept.T[0] < T_before + 1e-6).all() and (T_steady > T_before)[z_km < moho_km].all()
assert 0 < moho_heat_flow(kept, layers)[at(kept, 50)] < 2

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
shown, t_myr = z_km <= 120.0, kept.time / MYR
ax[0].plot(celsius(T_before[shown]), z_km[shown], color="0.55", lw=1.5, label="before")
for when, colour in ((0, "C0"), (20, "C2"), (40, "C1"), (80, "C3")):
    ax[0].plot(celsius(kept.T[at(kept, when), shown]), z_km[shown], colour, lw=1.8,
               label="just after" if when == 0 else f"{when} Myr later")
ax[0].plot(celsius(T_steady[shown]), z_km[shown], "k:", lw=1.2, label="new steady state")
ax[0].axhline(moho_km, color="0.4", lw=0.8, ls="--")
ax[0].set(xlabel="temperature (°C)", ylabel="depth (km)", xlim=(0, 1400), ylim=(120, 0))
ax[0].legend(fontsize=9, frameon=False, loc="lower left")
for name, depth, colour in (("Moho", moho_km, "C3"), ("mid-crust", moho_km / 2, "C0")):
    for h, ls, root in ((kept, "-", "root kept"), (gone, "--", "root gone")):
        ax[1].plot(t_myr, celsius(h.T[:, np.argmin(np.abs(h.z / 1e3 - depth))]), colour,
                   ls=ls, lw=1.8, label=f"{name}, {root}")
ax[1].set(xlabel="time since thickening (Myr)", ylabel="temperature (°C)",
          xlim=(0, T_END_MYR), ylim=(380, 1250))
ax[1].legend(fontsize=9, frameon=False, loc="upper left", ncols=2)
for a in ax:
    a.grid(alpha=0.3)
plotting.letter(ax, ["geotherms, root kept", "warming"])
plotting.finish(fig)

# %% [markdown]
# The dashed line in (a) is the new Moho. The dotted steady state will never be
# reached. What radioactivity adds to the temperature grows with the square of the
# thickness, so the doubled crust is on its way to a Moho at 1150 °C, and long before
# that it will have melted, flowed or been eroded.
#
# It is a slow way. Both of the times printed above, that of heating and that of
# conduction, are of the order of ten million years.
#
# At depth the mantle sets the pace. With its root in place the mantle is thick and
# cold, and the heat it sends up through the Moho drops to next to nothing: the crust
# has to warm on its own account. Without the root, hot asthenosphere stands 30 km
# below the Moho and the crust is heated from below as well. How a thickened root comes to
# fall off is a subject of its own (Houseman et al., 1981). Here it is a switch.
#
# ## 2. A model of melting
#
# Crust that gets hot enough starts to melt. A model with one velocity cannot move the
# melt through the rock, but it can do what the lithosphere models of this kind do,
# which is four pieces of algebra: a melt fraction that depends on temperature and
# pressure, a viscosity and a density that fall with it, and the latent heat that
# melting takes up. All four are in `geodynkit.melting`.
#
# The melt fraction is interpolated between a solidus and a liquidus. With
# $\theta = (T - T_s)/(T_l - T_s)$, zero at the solidus and one at the liquidus, the
# function of McKenzie & Bickle (1988) is
#
# $$M = 2.0684\,\theta - 4.0564\,\theta^2 + 2.988\,\theta^3,$$
#
# cut off here at 0.3. The solidus and the liquidus are quadratic in pressure, with the
# values that Rey et al. (2009) use for crust.

# %%
melt = ME.CRUST
linear = replace(melt, law="linear")
P_gpa = np.linspace(0.0, 2.0, 201)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(celsius(melt.T_solidus(P_gpa * 1e9)), P_gpa, "C3", lw=2, label="solidus")
ax[0].plot(celsius(melt.T_liquidus(P_gpa * 1e9)), P_gpa, "C1", lw=2, label="liquidus")
P_kept = LI.lithostatic_pressure(z_km, layers) / 1e9
in_crust = z_km < moho_km
for when, style in ((0, "C0-"), (40, "C0--"), (80, "C0:")):
    ax[0].plot(celsius(kept.T[at(kept, when), in_crust]), P_kept[in_crust], style, lw=1.6,
               label=f"crust, {when} Myr")
ax[0].set(xlabel="temperature (°C)", ylabel="pressure (GPa)", xlim=(0, 1500), ylim=(2.0, 0))
# Between solidus and liquidus, above 0.9 GPa, no curve passes.
ax[0].legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.655, 1.0))

T_c = np.linspace(650.0, 1000.0, 351)
ax[1].axhspan(melt.weak_start, melt.weak_end, color="0.85", zorder=0)
for P, colour in ((0.5e9, "C2"), (1.0e9, "C4")):
    ax[1].plot(T_c, melt.fraction(T_c + 273.15, P), colour, lw=2,
               label=f"cubic, {P / 1e9:.1f} GPa")
    ax[1].plot(T_c, linear.fraction(T_c + 273.15, P), colour, lw=1.4, ls="--",
               label=f"straight, {P / 1e9:.1f} GPa")
ax[1].text(655.0, 0.5 * (melt.weak_start + melt.weak_end), "weakening",
           va="center", fontsize=9, color="0.3")
ax[1].set(xlabel="temperature (°C)", ylabel="melt fraction", xlim=(650, 1000), ylim=(0, 0.35))
ax[1].legend(fontsize=9, frameon=False, loc="lower right")
for a in ax:
    a.grid(alpha=0.3)
plotting.letter(ax)
plotting.finish(fig)

print(f"{'':>10} {'solidus':>9} {'liquidus':>9}   melt fraction at 700, 750, 800, 850, 900 °C")
for P in (0.2e9, 0.5e9, 1.0e9, 1.5e9):
    M = melt.fraction(np.array([700, 750, 800, 850, 900]) + 273.15, P)
    print(f"{P / 1e9:>6.1f} GPa {celsius(melt.T_solidus(P)):>6.0f} °C {celsius(melt.T_liquidus(P)):>6.0f} °C   "
          + "  ".join(f"{m:.2f}" for m in M))

# %% [markdown]
# **a** Solidus and liquidus, with the crust of section 1 at three times. **b** Melt
# fraction against temperature for the cubic and for a straight line between the same
# end points. The grey band is the range over which melt weakens the rock in section 5.
#
# Above 1 GPa the solidus climbs steeply. The crust has to chase a melting temperature
# that runs away from it with depth, and in (a) it catches up in its middle and not at
# its base.
#
# How far can this be trusted? In experiments on metapelites from the Himalaya, melting
# without added water begins at 750–800 °C between 0.6 and 1 GPa (Patiño Douce & Harris,
# 1998), so this solidus is a few tens of degrees early. Muscovite and biotite together
# give at most 25 % of melt in such a rock (Thompson & Connolly, 1995). The cubic gets
# there at 810 °C and 1 GPa. It describes crust that is rich in mica, and granite or
# gabbro would give much less at the same temperature. The cut at 0.3 stands for the
# fertility of the rock and for the melt that drains away once there is that much of
# it. Real melting goes in steps, one mineral after the other, which no function with
# two end points can show.
#
# Which rocks melt is a separate decision, `FERTILE`. By default the whole crust does,
# as in the models that this parameterisation comes from. A lower crust of mafic
# granulite would not melt at these temperatures. Section 4 shows what that changes.
#
# ## 3. Latent heat, tested against an exact answer
#
# Melting takes up heat without raising the temperature. With $L$ the latent heat and
# $M(T)$ the melt fraction, the energy equation loses $\rho L\,\partial M/\partial t$, and since
# $M$ depends on temperature this is the same as a larger heat capacity:
#
# $$\rho\left(c_p + L \frac{\partial M}{\partial T}\right)\frac{\partial T}{\partial t}
#   = \frac{\partial}{\partial z}\!\left(k \frac{\partial T}{\partial z}\right) + A.$$

# %%
P1 = 1.0e9
Ts1 = float(melt.T_solidus(P1))
ratio = melt.effective_heat_capacity(Ts1 + 0.5, P1) / 1000.0
print(f"heat capacity just above the solidus at 1 GPa: {ratio:.1f} times that of solid rock")

dry = ME.heating_time(973.15, 1073.15, P1, 2e-6, model=ME.NO_MELT) / MYR
wet = ME.heating_time(973.15, 1073.15, P1, 2e-6) / MYR
print(f"\nfrom 700 to 800 °C at 1 GPa with 2 µW/m3 and no conduction:")
print(f"  without melting  {dry:.1f} Myr")
print(f"  with melting     {wet:.1f} Myr, and a melt fraction of {float(melt.fraction(1073.15, P1)):.2f}")

# A column that is insulated and has the same temperature everywhere is the same problem.
n0 = 20
h0 = CO.evolve_column(np.full(n0, 973.15), CO.cell_centres(10.0, n0), wet * MYR / 400, 400,
                      conductivity=1e-12, heat_production=2e-6, density=2700.0,
                      T_top=973.15, q_bottom=0.0, melt=melt, pressure=np.full(n0, P1))
print(f"  the solver gets to {celsius(h0.T[-1].mean()):.2f} °C in that time, "
      f"energy budget off by {abs(h0.budget_error[-1]):.0e}")
assert abs(celsius(h0.T[-1].mean()) - 800.0) < 0.1

# %% [markdown]
# The heating slows down as soon as the crust begins to melt, just when it starts to
# matter. The time printed here is exact, because it is nothing but an energy budget,
# and the solver keeps to it.
#
# A harder test has conduction in it. Take a half-space just below its solidus and
# raise its surface to a temperature between solidus and liquidus. A front of partial
# melting moves in. If the melt fraction grows in a straight line, the partly molten
# zone is a material with a larger heat capacity and nothing else, each side of the
# front obeys the ordinary diffusion equation, and the solution is two error functions
# that meet at the solidus. The front is at
#
# $$X(t) = 2\lambda\sqrt{\kappa_m t},$$
#
# where $\kappa_m$ is the diffusivity of the partly molten zone and $\lambda$ follows
# from the heat flux on the two sides of the front (`melting.mushy_zone_lambda`).
#
# There are two ways to take the heat capacity through a timestep.
#
# * **Lagged**: evaluate $c_p + L\,\partial M/\partial T$ at the start of the step. This costs
#   one linear solve.
# * **Secant**: use $c_p + L\,\Delta M/\Delta T$ across the step, with the melt that the
#   step really makes, and repeat the solve a few times until the two agree.
#
# The column keeps books as well. The change in $\sum\rho\,(c_p T + L M)$ has to equal the
# heat that came in. Finite volumes conserve energy by construction, so whatever is
# missing was lost by the treatment of the latent heat.

# %%
law = ME.MeltModel(name="test", solidus=(973.15, 0.0, 0.0),
                   liquidus=(1473.15, 0.0, 0.0), law="linear", cap=1.0)
rho_t, cp_t, k_t = 2700.0, 1000.0, 2.5
lam, ratio = ME.mushy_zone_lambda(873.15, 1173.15, 973.15, 1473.15, law.latent_heat)
print(f"lambda = {lam:.5f}; the partly molten zone has {ratio:.3f} times the diffusivity of the solid")


def front_test(n, nt, scheme):
    z = CO.cell_centres(60.0, n)
    h = CO.evolve_column(np.full(n, 873.15), z, MYR / nt, nt, conductivity=k_t,
                         heat_production=0.0, density=rho_t, cp=cp_t, T_top=1173.15,
                         T_bottom=873.15, melt=law, pressure=np.zeros(n),
                         scheme=scheme, save_every=nt)
    T_exact, X = ME.mushy_zone_temperature(z, MYR, k_t / (rho_t * cp_t), 873.15,
                                           1173.15, 973.15, 1473.15, law.latent_heat)
    i = np.argmax(h.T[-1] < 973.15)
    X_num = np.interp(973.15, h.T[-1][i - 1:i + 1][::-1], z[i - 1:i + 1][::-1])
    return z, h, T_exact, X, X_num


print(f"\n{'':>24} {'lagged':^20}   {'secant':^20}")
print(f"{'cells':>6} {'steps':>6} {'dt (kyr)':>9}   {'front':>9} {'budget':>9}    {'front':>9} {'budget':>9}")
results = {}
for n, nt in ((120, 50), (240, 200), (480, 800)):
    row = f"{n:>6} {nt:>6} {1e3 / nt:>9.2f}   "
    for scheme in ("lagged", "secant"):
        z, h, T_exact, X, X_num = results[n, scheme] = front_test(n, nt, scheme)
        row += f"{100 * (X_num - X) / X:>+8.2f}% {100 * h.budget_error[-1]:>+8.3f}%   "
    print(row)
lam_dry = ME.mushy_zone_lambda(873.15, 1173.15, 973.15, 1473.15, 0.0)[0]
X_dry = 2.0 * lam_dry * np.sqrt(k_t / (rho_t * cp_t) * MYR)
print(f"\nexact position of the front after 1 Myr: {X / 1e3:.3f} km "
      f"({X_dry / 1e3:.3f} km if melting took no heat)")
assert all(abs(X_num / X - 1) < 0.006 for _, _, _, X, X_num in results.values())

# %%
z, h, T_exact, X, X_num = results[240, "secant"]
steps = np.array([25, 50, 100, 200, 400, 800])
budget = {s: [abs(front_test(240, int(nt), s)[1].budget_error[-1]) for nt in steps]
          for s in ("lagged", "secant")}

fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
ax[0].plot(z / 1e3, celsius(T_exact), "k-", lw=2.5, alpha=0.35, label="exact")
ax[0].plot(z[::4] / 1e3, celsius(h.T[-1][::4]), "C3o", ms=3.5, label="solver")
ax[0].axvline(X / 1e3, color="0.4", lw=0.8, ls="--")
ax[0].axhline(700.0, color="0.4", lw=0.8, ls=":")
ax[0].set(xlabel="distance from the heated surface (km)", ylabel="temperature (°C)", xlim=(0, 30))
ax[0].legend(fontsize=9, frameon=False, loc="upper right")
ax[1].loglog(1e3 / steps, budget["lagged"], "C0o-", lw=1.8, label="lagged")
ax[1].loglog(1e3 / steps, budget["secant"], "C3s-", lw=1.8, label="secant")
ax[1].set(xlabel="timestep (kyr)", ylabel="part of the energy that is missing")
ax[1].set_xticks(1e3 / steps, labels=[f"{v:g}" for v in 1e3 / steps])
ax[1].minorticks_off()
ax[1].legend(fontsize=9, frameon=False, loc="center right")
for a in ax:
    a.grid(alpha=0.3, which="both")
plotting.letter(ax, ["after 1 Myr", "energy budget"])
plotting.finish(fig)
print(f"energy missing with steps of {1e3 / steps[0]:.0f} kyr: {100 * budget['lagged'][0]:.1f} % (lagged), "
      f"{100 * budget['secant'][0]:.3f} % (secant); with steps of {1e3 / steps[-1]:.2f} kyr: "
      f"{100 * budget['lagged'][-1]:.1f} % and {100 * budget['secant'][-1]:.3f} %")
assert budget["lagged"][0] > 4 * budget["lagged"][-1] and min(budget["lagged"]) > 50 * max(budget["secant"])

# %% [markdown]
# The dashed line in (a) is the exact position of the front and the dotted one the
# solidus. Both schemes get the front right to half a percent. They differ in their
# books. The lagged one loses up to a few percent of the energy, because it goes by the
# slope of $M$ at the start of each step and miscounts the melt of every cell that
# crosses the solidus within one. Shorter steps help, slowly. The secant one counts the
# melt that was made, and its budget closes at any step.
#
# So this notebook uses the secant. The flow model of T19 cannot: it solves the energy
# equation once per step. T19 therefore starts by letting its model warm with nothing
# moving and holds it up against the column of this notebook.
#
# ## 4. The clock
#
# When does thick crust begin to melt, and when does its melt fraction pass 0.15, where
# melt begins to weaken it? Vary the heat production of the crust, over three published
# columns; the thickening, by a half or to the double; and the mantle. The root stays,
# or it is gone, or, as models of the crust alone assume, the mantle goes on sending
# 20 mW/m² through the Moho.

# %%
def clock(history):
    """Times (Myr) of the first melt and of M > 0.15, and the depth of the first melt (km)."""
    t, peak = history.time / MYR, history.melt.max(axis=1)
    if not (peak > 0).any():
        return np.nan, np.nan, np.nan
    start = np.argmax(peak > 0)
    weak = t[np.argmax(peak > melt.weak_start)] if (peak > melt.weak_start).any() else np.nan
    return t[start], weak, history.z[np.argmax(history.melt[start])] / 1e3


def cell(first, weak, depth):
    if np.isnan(first):
        return f"{'never':>22}"
    late = "  --" if np.isnan(weak) else f"{weak:4.0f}"
    return f"{first:5.0f} /{late} at {depth:3.0f} km"


mantles = {"root kept": "root", "root gone": "no root", "20 mW/m2 at the Moho": 0.020}
print("first melt / melt fraction above 0.15 (Myr after thickening), and the depth where it starts\n")
print(f"{'heat production':>26} {'':>4}  " + "  ".join(f"{name:>22}" for name in mantles))
histories = {}
for heat in HEAT:
    for factor in (1.5, 2.0):
        row = f"{heat:>26} x{factor:.1f}  "
        for name, mantle in mantles.items():
            histories[heat, factor, name] = thicken(heat, factor, mantle)
            row += cell(*clock(histories[heat, factor, name][0])) + "  "
        print(row)
worst = max(abs(h.budget_error[-1]) for h, _ in histories.values())
print(f"\nlargest hole in the energy budget of these {len(histories)} runs: {worst:.0e}")
first_melt = {key: clock(h)[0] for key, (h, _) in histories.items()}
assert sum(np.isfinite(first_melt[key]) for key in first_melt if key[2] == "root kept") == 1
assert sum(np.isfinite(first_melt[key]) for key in first_melt if key[2] == "root gone") == 5
assert worst < 1e-4

# %% [markdown]
# With its root in place, thick crust of ordinary heat production does not melt in
# 80 Myr. Only the most radiogenic column gets there. Take the root away and five of
# the six columns melt.
#
# The heat production matters as much. From the first column to the third it doubles,
# and with the root gone that moves crust thickened by a half from "never" to 31 Myr.
#
# Look at where the melting starts, too. On a cold root it starts in the middle of the
# crust, because little heat comes from below and the solidus rises with depth. Heated
# from below, the doubled crust starts to melt at its base. The same crust gets a molten
# layer in its middle in one case and a molten foundation in the other.
#
# ### The Himalaya's clock is faster
#
# Rocks can be asked the same question. In the eastern Himalaya, monazite and zircon
# date the burial of the rocks that later melted to about 50 Ma, and their first melt to
# 42–40 Ma (Ding et al., 2021). Eight to ten million years: no column of the table is
# as fast. What would it take?

# %%
A_upper = np.linspace(1.0, 5.0, 21)               # µW/m3; the lower crust makes 0.5
sweep = {name: np.array([clock(thicken((a * 1e-6, 0.5e-6), mantle=mantles[name])[0])
                         for a in A_upper]) for name in ("root kept", "root gone")}

fig, a = plt.subplots(figsize=(7.6, 4.3))
a.axvspan(4.0, 5.0, color="0.88", zorder=0)
a.axhspan(8.0, 10.0, color="0.88", zorder=0)
for name, colour, x, y in (("root kept", "C0", 1.72, 70), ("root gone", "C3", 1.05, 29)):
    a.plot(A_upper, sweep[name][:, 0], colour, lw=2, label="first melt" if y > 50 else None)
    a.plot(A_upper, sweep[name][:, 1], colour, lw=1.4, ls="--",
           label="melt fraction 0.15" if y > 50 else None)
    a.text(x, y, name, color=colour, fontsize=10)
a.text(4.5, 78, "measured\nin Himalayan rocks", ha="center", va="top", fontsize=9)
a.text(1.05, 9.0, "dated in the eastern Himalaya", va="center", fontsize=9)
a.set(xlabel="heat production of the upper crust (µW/m³)",
      ylabel="time after thickening (Myr)", xlim=(1.0, 5.0), ylim=(0, T_END_MYR))
a.legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.60, 1.0))
a.grid(alpha=0.3)
plotting.finish(fig)

fast = np.interp(4.5, A_upper, sweep["root kept"][:, 0]), np.interp(4.5, A_upper, sweep["root kept"][:, 2])
hot_plate = plate((4.5e-6, 0.5e-6))
print(f"4.5 µW/m3 in the upper crust, root kept: first melt after {fast[0]:.0f} Myr, at {fast[1]:.0f} km or "
      f"{np.interp(fast[1], z_km, P_kept):.1f} GPa")
print(f"surface heat flow of that plate before it was thickened: "
      f"{1e3 * LI.heat_flow_for_base_temperature(T_BASE, hot_plate):.0f} mW/m2")
assert 8.0 < fast[0] < 14.0 and 25 < fast[1] < 40

# %% [markdown]
# Solid lines are the first melt, dashed ones a melt fraction of 0.15, both for crust
# made twice as thick. The metamorphic rocks of the Himalaya produce 4–5 µW/m³ (Faccenda
# et al., 2008), twice the largest value in the table. Crust whose upper half is made of
# such rock melts almost as early as the Himalaya did, in its middle, and whether it has
# lost its root no longer matters: it carries its own fire.
#
# There is a catch in the last line. A plate like that would have had an enormous heat
# flow before it was thickened, far above that of India. The radiogenic rocks of the
# Himalaya were sediments, a thin skin on the plate, and it took thrusts to pile them
# up. Thickening every layer by the same factor is a simplification, and here it shows.
#
# ### A lower crust that does not melt
#
# So far the whole crust could melt. Restrict melting to the upper crust, rich in mica,
# over a lower crust that has none.

# %%
print(f"{CASE}, {FACTOR:g} times thicker, root gone\n")
print(f"{'can melt':>14} {'first melt':>11} {'at':>7} {'M > 0.15':>9} {'partly molten at 40, 60, 80 Myr':>34}")
thick = {}
for label, fertile in (("whole crust", "crust"), ("upper crust", ("upper crust",))):
    h, lay = thicken(CASE, mantle="no root", fertile=fertile)
    first, weak, depth = clock(h)
    thick[label] = [(h.z[1] - h.z[0]) / 1e3 * (h.melt[at(h, t)] > 0).sum() for t in (40, 60, 80)]
    print(f"{label:>14} {first:>7.0f} Myr {depth:>4.0f} km {weak:>5.0f} Myr "
          + "".join(f"{v:>9.0f} km" for v in thick[label]))
assert thick["upper crust"][-1] < 0.35 * thick["whole crust"][-1]

# %% [markdown]
# Melting starts later then, at half the depth, and the molten layer stays thin: a sheet
# in the middle of the crust, between a cold lid and a lower crust that keeps its
# strength. That is the geometry of the channel that Beaumont et al. (2004) propose for
# the Himalaya, and for this reason they leave the lower crust out of the weakening.
#
# ## 5. What heat does to viscosity, and what melt does
#
# Follow the column named in `CASE`, twice as thick and without its root, through 80
# million years.

# %%
case, case_layers = histories[CASE, FACTOR, "root gone"]
zc_km, tc_myr, moho_case = case.z / 1e3, case.time / MYR, crust_of(case_layers)
P_case = LI.lithostatic_pressure(zc_km, case_layers)

fig = plotting.field_panel(
    celsius(case.T).T, tc_myr, zc_km, kind="temperature", label="temperature",
    unit="°C", series=[0, 1400, 20], xlabel="time since thickening (Myr)",
    ylabel="depth (km)", width_cm=15.0, height_cm=8.0)
isotherms = plotting.to_grid(celsius(case.T).T, tc_myr, zc_km, name="temperature")
fig.grdcontour(grid=isotherms, levels=200, limit=[300, 1300], annotation="200+f8p,gray15",
               pen="0.4p,gray25", label_placement="n1/1c")
molten = plotting.to_grid(case.melt.T, tc_myr, zc_km, name="melt fraction")
fig.grdcontour(grid=molten, levels=[0.01], annotation="n", pen="1.6p,white")
fig.grdcontour(grid=molten, levels=[melt.weak_start], annotation="n", pen="1.6p,white,4_2:0")
fig.plot(x=[0, T_END_MYR], y=[moho_case, moho_case], pen="1p,black,2_2:0")
fig.show()

# %% [markdown]
# Temperature against depth and time, with an isotherm every 200 °C. Rock inside the solid
# white line is partly molten, and inside the dashed one its melt fraction is above
# 0.15. The black dashes are the Moho. Melting starts at the base of the crust and climbs.
#
# Now the viscosity of that column, from the flow laws of T10 at a strain rate of
# 10⁻¹⁵ s⁻¹. Two published rules turn melt into weakness. Rey et al. (2009) let the
# viscosity fall by a factor of a thousand while the melt fraction goes from 0.15 to
# 0.30. Beaumont et al. (2004) go by temperature alone and bring the viscosity of the
# upper crust down to 10¹⁹ Pa s between 700 and 750 °C. A third curve applies the first
# rule to the logarithm of the viscosity.

# %%
RULES = {"none": "flow law alone",
         "ramp": "melt, 0.15 to 0.30",
         "log-ramp": "the same, in log-viscosity",
         "window": "700 to 750 °C, upper crust"}


def viscosity(T, rule="none", strain_rate=1e-15):
    """Viscosity (Pa s) through the column `case` at the temperatures T."""
    eta = np.empty_like(T)
    bottoms = np.cumsum([layer.thickness_km for layer in case_layers])
    for i, layer in enumerate(case_layers):
        here = (zc_km < bottoms[i]) & (zc_km >= (bottoms[i - 1] if i else 0.0))
        eta[here] = LI.dislocation_creep_viscosity(layer, T[here], strain_rate, P_case[here])
    if rule in ("ramp", "log-ramp"):
        M = np.where(zc_km < moho_case, melt.fraction(T, P_case), 0.0)
        eta = eta * melt.viscosity_factor(M, form=rule)
    elif rule == "window":
        eta = np.where(zc_km < bottoms[0], ME.temperature_window_viscosity(eta, T), eta)
    return np.clip(eta, 1e19, 1e26)


fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for when, colour in ((0, "C0"), (20, "C2"), (40, "C1"), (60, "k")):
    ax[0].semilogx(viscosity(case.T[at(case, when)]), zc_km, colour, lw=1.8,
                   label=f"{when} Myr")
for rule, style in (("none", "k-"), ("ramp", "C3--"), ("log-ramp", "C1-."), ("window", "C0:")):
    ax[1].semilogx(viscosity(case.T[at(case, 60)], rule), zc_km, style, lw=2, label=RULES[rule])
for a in ax:
    a.axhline(moho_case, color="0.4", lw=0.8, ls="--")
    a.axhline(case_layers[0].thickness_km, color="0.7", lw=0.8)
    a.set(xlabel="viscosity (Pa s)", xlim=(5e18, 2e26), ylim=(100, 0))
    a.legend(fontsize=9, frameon=False, loc="lower right")
    a.grid(alpha=0.3)
ax[0].set_ylabel("depth (km)")
plotting.letter(ax, ["flow law alone", "after 60 Myr"])
plotting.finish(fig)

print("thickness of crust weaker than 1e20 Pa s, and its depth range (km)\n")
print(f"{'Myr':>5}  " + "  ".join(f"{label:>28}" for label in RULES.values()))
weak_km = {}
for when in (40, 50, 60, 80):
    row = f"{when:>5}  "
    for rule in RULES:
        weak = (viscosity(case.T[at(case, when)], rule) < 1e20) & (zc_km < moho_case)
        weak_km[when, rule] = weak.sum() * (zc_km[1] - zc_km[0])
        span = f" ({zc_km[weak].min():.0f}-{zc_km[weak].max():.0f})" if weak.any() else ""
        row += f"{f'{weak_km[when, rule]:.0f}{span}':>28}  "
    print(row)
assert weak_km[60, "none"] < 0.5 * weak_km[60, "ramp"]
assert weak_km[40, "log-ramp"] > 2 * weak_km[40, "ramp"]

# %% [markdown]
# The dashed line is the Moho and the grey one the base of the upper crust. Heat does
# most of the work: between (a) at 0 and at 60 Myr the lower crust loses two to three
# orders of magnitude, before any rule about melt comes in.
#
# The rules then cut a weak layer into what is left, each its own. The one that goes by
# melt fraction weakens the lower crust, where most of the melt is. The one that goes
# by temperature is confined to the upper crust and weakens its base, 35 km higher up.
# Which of them a model uses decides whether its plateau rides on a flowing lower crust
# or on a channel in its middle.
#
# Taken in log-viscosity, the first rule opens its weak layer some ten million years
# earlier, although start, end and factor are the same. A ramp that is linear in
# viscosity spends nearly all of its thousandfold drop on the last percent of melt.
# Experiments put the main loss of strength even earlier: Rosenberg & Handy (2005) find
# it below a melt fraction of 0.07, as soon as the films of melt between the grains
# connect. A model of a hot orogen should say which rule it uses.
#
# ## 6. How hard is it to push?
#
# T13 worked out what it takes to shorten a plate from the area under its strength
# envelope, and set that against the 7 TN/m by which Tibet pushes on its surroundings
# (Schmalholz et al., 2014). Do the same for the thick plates of this notebook as they
# warm, evenly shortened at the speed of T13.

# %%
AVAILABLE = 7.0                                     # TN/m, around Tibet
RATE = 0.5e-2 / YEAR / 400e3                        # 5 mm/yr across 400 km


def push(T, layers, z_m, weak=1.0):
    """Force per metre (TN/m) that shortens a column evenly; `weak` multiplies creep strength."""
    env = LI.strength_envelope(z_m / 1e3, strain_rate=RATE, column=layers, temperature=T,
                               mode="shortening", damper=3e21)
    strength = np.minimum(env["strength_MPa"], env["ductile_MPa"] * weak)
    return strength.sum() * 1e6 * (z_m[1] - z_m[0]) / 1e12


colours = dict(zip(HEAT, ("C0", "C2", "C3")))
when = np.arange(0, 81, 2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
print(f"{'':>26} {'before':>7}   {'':>9} {'at 0':>6} {'20':>6} {'40':>6} {'60':>6} {'80 Myr':>8} "
      f"{'as before':>11} {'below 7':>10}")
force = {}
for heat, colour in colours.items():
    thin = plate(heat)
    F0 = push(CO.steady_geotherm(kept.z, thin, T_bottom=T_BASE)[z_km <= 100], thin, kept.z[z_km <= 100])
    for a, name in zip(ax, ("root kept", "root gone")):
        h, lay = histories[heat, 2.0, name]
        F = force[heat, name] = np.array([push(h.T[at(h, t)], lay, h.z) for t in when])
        a.semilogy(when, F, colour, lw=1.8, label=heat)
        a.plot(0, F0, "o", color=colour, ms=6, mfc="white", clip_on=False, zorder=5)

        def reaches(level):
            return f"{np.interp(-np.log(level), -np.log(F), when):.0f} Myr" if F.min() < level else "never"

        print(f"{heat if name == 'root kept' else '':>26} {F0:7.0f}   {name:>9} "
              + " ".join(f"{F[when == t][0]:6.1f}" for t in (0, 20, 40, 60, 80))
              + f" {reaches(F0):>13} {reaches(AVAILABLE):>10}")
        assert 3.0 < F[0] / F0 < 4.2 and (np.diff(F) < 0).all()
for a in ax:
    a.axhline(AVAILABLE, color="k", lw=1.2, ls=":")
    a.set(xlabel="time since thickening (Myr)", xlim=(0, 80), ylim=(2, 300))
    a.set_yticks([2, 5, 10, 20, 50, 100, 200], labels=["2", "5", "10", "20", "50", "100", "200"])
    a.grid(alpha=0.3)
ax[0].set_ylabel("force (TN/m)")
ax[0].text(1, AVAILABLE * 0.93, "around Tibet", va="top", fontsize=9)
ax[1].legend(fontsize=9, frameon=False, loc="upper right")
plotting.letter(ax, ["root kept", "root gone"])
plotting.finish(fig)

M60 = np.where(zc_km < moho_case, melt.fraction(case.T[at(case, 60)], P_case), 0.0)
solid, molten60 = (push(case.T[at(case, 60)], case_layers, case.z, weak)
                   for weak in (1.0, melt.viscosity_factor(M60)))
print(f"\n{CASE}, root gone, 60 Myr: {solid:.2f} TN/m, and {molten60:.2f} with its melt")
assert abs(molten60 / solid - 1) < 0.05

# %% [markdown]
# The open circles mark the plates before they were thickened. Doubling a plate makes it
# three and a half times as hard to push. The layers that break are twice as thick and
# their base is under twice the weight, which alone would make four. No belt can grow
# like that for long, and T13's did not.
#
# Then the clock takes the strength back. Without its root a thick plate is as easy to
# push as it was before the collision after 5 to 12 million years, and it comes within
# reach of what plates can do after 15 to 60. With the root in place it takes far
# longer, because most of the strength is in the cold mantle. A belt can stand still for
# tens of millions of years and then take up the shortening again with nothing changed
# but its temperature.
#
# Melt has no part in this. The last line is the same with it and without it: rock that
# is hot enough to melt had lost its strength long before. What holds a hot belt up
# against a push is the cold crust near its surface.
#
# ## 7. Does it flow by itself?
#
# A plateau needs no plates to change its shape. Its weight squeezes the weak lower crust
# out towards the lowlands. Between a strong upper crust and a strong mantle this is flow
# in a channel, which T03 had in two dimensions. If $\eta(z)$ is the viscosity in it, the
# rock that passes per unit of pressure gradient is
#
# $$C = \int \frac{(z - z_0)^2}{\eta}\,dz, \qquad
#   z_0 = \int \frac{z}{\eta}\,dz \Big/ \int \frac{1}{\eta}\,dz ,$$
#
# or $h^3/12\eta$ for a channel of thickness $h$ with the same viscosity throughout. The
# pressure gradient comes from the slope of the surface, and what flows out thickens the
# crust next door, which rises by the part $(\rho_m - \rho_c)/\rho_m$ of that. Topography
# then spreads like heat, with a diffusivity
#
# $$\kappa = \rho_c\, g\, \frac{\rho_m - \rho_c}{\rho_m}\, C ,$$
#
# and the edge of a plateau is smeared out over a distance $\sqrt{\kappa t}$ in the
# time $t$.

# %%
crust_here = zc_km < moho_case
rho_c = sum(layer.density * layer.thickness_km for layer in case_layers[:-1]) / moho_case
rho_m = case_layers[-1].density


def channel(eta):
    """What the crust lets through per unit of pressure gradient, m3/(Pa s)."""
    z, ease = case.z[crust_here], 1.0 / eta[crust_here]
    z0 = (z * ease).sum() / ease.sum()
    return ((z - z0) ** 2 * ease).sum() * (z[1] - z[0])


def smeared(C, myr=10.0):
    """Distance (km) over which the edge of a plateau is smeared out."""
    return np.sqrt(rho_c * 9.81 * (rho_m - rho_c) / rho_m * C * myr * MYR) / 1e3


uniform = np.where((zc_km >= 40) & (zc_km < 55), 1e19, 1e40)       # a channel of 15 km
width = (uniform < 1e30).sum() * (case.z[1] - case.z[0])
assert abs(channel(uniform) / (width ** 3 / (12 * 1e19)) - 1) < 0.01

print("viscosity (Pa s) of a channel 15 km thick that lets as much through, and the distance (km)\n"
      "over which the edge of a plateau is smeared out in 10 Myr\n")
print(f"{'Myr':>5}  " + "  ".join(f"{label:>27}" for label in RULES.values()))
same_as, edge = {}, {}
for t in (0, 20, 40, 60, 80):
    row = f"{t:>5}  "
    for rule in RULES:
        C = channel(viscosity(case.T[at(case, t)], rule))
        same_as[t, rule], edge[t, rule] = 15e3 ** 3 / (12 * C), smeared(C)
        row += f"{f'{same_as[t, rule]:.1e}{edge[t, rule]:8.0f} km':>27}  "
    print(row)
assert 3e20 < same_as[0, "none"] < 3e21 and 5e17 < same_as[60, "ramp"] < 2e18
assert edge[60, "ramp"] > 2 * edge[60, "none"]

# %% [markdown]
# Here melt makes the difference. Clark & Royden (2000) read the viscosity of the lower
# crust off the slopes at the margins of Tibet, for a channel 15 km thick. Where the
# plateau ends in a steep step they need 10²¹ Pa s, and where it slopes down gently over
# hundreds of kilometres 10¹⁸. Those are the two ends of the table. Crust that has just
# been thickened holds a steep edge. Crust that has been thick for 60 Myr and has melted
# lets the edge run out over more than five hundred kilometres. Without the weakening by
# melt it stays several times stiffer. Beaumont et al. (2004) came to the same
# conclusion from a flow model: with the flow law of wet quartz alone their channel
# hardly develops.
#
# So temperature decides whether plates can go on building a mountain belt, and melt
# whether the belt can keep its shape.
#
# ## 8. Small and cold, or large and hot
#
# Put the clock next to the time it takes to build the thickness in the first place. A
# belt 150 km wide whose crust is twice as thick as normal has swallowed 150 km of plate.

# %%
width_km = 150.0
print(f"to double the crust under a belt {width_km:.0f} km wide takes "
      f"{(FACTOR - 1) * width_km:.0f} km of convergence")
for speed in (1.0, 2.0, 5.0):
    print(f"  at {speed:.0f} cm/yr: {(FACTOR - 1) * width_km / (10.0 * speed):4.0f} Myr")
print("until it melts:")
for name in ("root gone", "root kept"):
    first, weak, _ = clock(histories[CASE, 2.0, name][0])
    print(f"  {CASE}, {name}: {first:.0f} Myr")

# %% [markdown]
# Thickening is fast and heating is slow. At the speed of plates the crust is thick
# within a few million years, and then it waits, cold, for tens of millions more. A belt
# seen in that time is of the small, cold kind, however large it is going to be. To be
# hot it has to be old as well as thick, unless its rocks are very radiogenic or its root
# has gone.
#
# That is the temperature–magnitude view of mountain belts (Beaumont et al., 2006;
# Jamieson & Beaumont, 2013). The same clock runs in models that grow their orogen
# instead of assuming it. In the reference model of Wolf et al. (2021), with 1.15 µW/m³
# in the upper crust, a plateau begins to form when the weak part of the crust has
# reached 700 °C, after 500 km of convergence.
#
# For Part 5 this settles a practical matter. A flow model that has to finish on a laptop
# cannot sit through 50 million years of warming, and it does not have to. T18 builds
# its belts on plates of different temperature, and T19 starts from a column that has
# been thickened and warmed by the function of this notebook.

# %%
print(f"runtime of this notebook: {time.perf_counter() - t_start:.0f} s")

# %% [markdown]
# ## What this model leaves out
#
# * **Erosion.** Nothing is taken off the top. England & Thompson (1984) let their
#   thickened crust be unroofed, which carries hot rock towards the surface and takes
#   away crust that makes heat.
# * **Thickening that takes time, or that goes by thrusts.** Here it is instant and the
#   same at every depth. A thrust sheet puts hot rock on cold and gives a geotherm with
#   a kink in it.
# * **Melt that moves.** The melt stays where it forms, with its latent heat and its
#   radioactive elements. In nature it rises, cools its source and warms the rock it
#   gets stuck in.
# * **Heat from deformation**, and a conductivity that changes with temperature.
#
# ## Extend this
#
# * Thicken by a thrust: put the crust on top of itself, four crustal layers of 17.5 km
#   over the mantle, with the geotherm of the top 35 km twice (`CO.evolve_column`). How
#   long does the kink last?
# * Let only the upper crust melt and work out the table of section 7 again. How far does
#   the edge of the plateau get now?
# * Let the weakening start at the solidus and end at a melt fraction of 0.07
#   (`replace(ME.CRUST, weak_start=0.0, weak_end=0.07)`), as the experiments suggest.
#   How much earlier does the crust begin to flow?
# * Cut the melt fraction off at 0.2 instead of 0.3 (`cap=0.2`). Which of the tables of
#   sections 4 and 7 changes, and why only that one?
#
# **Next:** T17 asks what holds a mountain belt up, and takes the belt of T13 apart into
# what floats and what a bent plate carries.
#
# ## References
#
# Beaumont, C., Jamieson, R. A., Nguyen, M. H., & Medvedev, S. (2004). Crustal channel
# flows: 1. Numerical models with applications to the tectonics of the Himalayan-Tibetan
# orogen. *Journal of Geophysical Research*, 109, B06406.
# https://doi.org/10.1029/2003JB002809
#
# Beaumont, C., Nguyen, M. H., Jamieson, R. A., & Ellis, S. (2006). Crustal flow modes in
# large hot orogens. *Geological Society, London, Special Publications*, 268, 91–145.
# https://doi.org/10.1144/GSL.SP.2006.268.01.05
#
# Clark, M. K., & Royden, L. H. (2000). Topographic ooze: Building the eastern margin of
# Tibet by lower crustal flow. *Geology*, 28(8), 703–706.
# https://doi.org/10.1130/0091-7613(2000)28%3C703:TOBTEM%3E2.0.CO;2
#
# Ding, H., Kohn, M. J., & Zhang, Z. (2021). Long-lived (ca. 22–24 Myr) partial melts in
# the eastern Himalaya: Petrochronologic constraints and tectonic implications. *Earth
# and Planetary Science Letters*, 558, 116764. https://doi.org/10.1016/j.epsl.2021.116764
#
# England, P. C., & Thompson, A. B. (1984). Pressure–temperature–time paths of regional
# metamorphism I. Heat transfer during the evolution of regions of thickened continental
# crust. *Journal of Petrology*, 25(4), 894–928.
# https://doi.org/10.1093/petrology/25.4.894
#
# Faccenda, M., Gerya, T. V., & Chakraborty, S. (2008). Styles of post-subduction
# collisional orogeny: Influence of convergence velocity, crustal rheology and radiogenic
# heat production. *Lithos*, 103(1–2), 257–287. https://doi.org/10.1016/j.lithos.2007.09.009
#
# Houseman, G. A., McKenzie, D. P., & Molnar, P. (1981). Convective instability of a
# thickened boundary layer and its relevance for the thermal evolution of continental
# convergent belts. *Journal of Geophysical Research*, 86(B7), 6115–6132.
# https://doi.org/10.1029/JB086iB07p06115
#
# Jamieson, R. A., & Beaumont, C. (2013). On the origin of orogens. *Geological Society of
# America Bulletin*, 125(11–12), 1671–1702. https://doi.org/10.1130/B30855.1
#
# McKenzie, D., & Bickle, M. J. (1988). The volume and composition of melt generated by
# extension of the lithosphere. *Journal of Petrology*, 29(3), 625–679.
# https://doi.org/10.1093/petrology/29.3.625
#
# Naliboff, J., & Buiter, S. J. H. (2015). Rift reactivation and migration during multiphase
# extension. *Earth and Planetary Science Letters*, 421, 58–67.
# https://doi.org/10.1016/j.epsl.2015.03.050
#
# Patiño Douce, A. E., & Harris, N. (1998). Experimental constraints on Himalayan anatexis.
# *Journal of Petrology*, 39(4), 689–710. https://doi.org/10.1093/petroj/39.4.689
#
# Rey, P. F., Teyssier, C., & Whitney, D. L. (2009). The role of partial melting and
# extensional strain rates in the development of metamorphic core complexes.
# *Tectonophysics*, 477(3–4), 135–144. https://doi.org/10.1016/j.tecto.2009.03.010
#
# Rosenberg, C. L., & Handy, M. R. (2005). Experimental deformation of partially melted
# granite revisited: implications for the continental crust. *Journal of Metamorphic
# Geology*, 23(1), 19–28. https://doi.org/10.1111/j.1525-1314.2005.00555.x
#
# Schmalholz, S. M., Medvedev, S., Lechmann, S. M., & Podladchikov, Y. (2014).
# Relationship between tectonic overpressure, deviatoric stress, driving force, isostasy
# and gravitational potential energy. *Geophysical Journal International*, 197(2), 680–696.
# https://doi.org/10.1093/gji/ggu040
#
# Thompson, A. B., & Connolly, J. A. D. (1995). Melting of the continental crust: Some
# thermal and petrological constraints on anatexis in continental collision zones and
# other tectonic settings. *Journal of Geophysical Research*, 100(B8), 15565–15579.
# https://doi.org/10.1029/95JB00191
#
# Wolf, S. G., Huismans, R. S., Muñoz, J.-A., Curry, M. E., & van der Beek, P. (2021).
# Growth of collisional orogens from small and cold to large and hot: Inferences from
# geodynamic models. *Journal of Geophysical Research: Solid Earth*, 126, e2020JB021168.
# https://doi.org/10.1029/2020JB021168
