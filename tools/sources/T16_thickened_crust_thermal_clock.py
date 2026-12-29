# %% [markdown]
# # T16 — Thickened crust and the thermal clock: when an orogen gets hot enough to melt
#
# **Cluster F — Part 5, orogens.** No installation beyond `environment.yml`.
#
# Part 5 builds mountains, and the first question about a mountain belt needs no
# flow solver at all: **how hot does thickened crust get, and how long does that
# take?** The answer sorts orogens into two kinds. Small, young ones are cold and
# deform as wedges of brittle crust. Large, old ones are hot enough to melt in
# their interior, and partly molten rock flows — the plateaux and crustal channels
# of the Himalaya and Tibet. Which kind you are looking at is mostly a matter of
# where the orogen is on a clock that starts when the crust thickens (England &
# Thompson 1984; Beaumont et al. 2006).
#
# This notebook is that clock: one-dimensional conduction with radiogenic heating
# and melting, in NumPy. It also introduces the melting model that the flow
# models of T19 use, and tests the one numerically delicate part of it — latent
# heat — against an exact solution.
#
# ## Learning objectives
#
# 1. Explain why thickened crust is at first colder and later hotter than it was, and estimate the timescale.
# 2. Read a melt fraction off a solidus and a liquidus, and say what such a model gets right and wrong.
# 3. Put latent heat into a conduction solver in two ways, and judge both against a similarity solution and an energy budget.
# 4. Say what decides whether an orogen melts after 20 Myr, after 60 Myr, or never.
#
# ## Prerequisites and runtime
#
# * T01 for implicit conduction. NumPy and SciPy; pyGMT for one figure.
# * **Measured runtime: about 35 seconds.**

# %%
# === USER CONFIGURATION ===
CRUST_KM = 35.0            # crust before thickening, split equally into upper and lower
T_BASE = 1613.0            # K at the base of the lithosphere: the mantle adiabat
HEAT = {                   # radiogenic heat production (upper, lower crust), W/m3
    "Naliboff & Buiter 2015": (1.00e-6, 0.25e-6),      # the column of Part 3
    "Wolf et al. 2021": (1.15e-6, 0.50e-6),
    "Beaumont et al. 2004": (2.00e-6, 0.75e-6),
}
CASE_HEAT = "Beaumont et al. 2004"     # the column followed in detail
CASE_FACTOR = 2.0                      # thickening factor: 35 km of crust becomes 70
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
t_start = time.perf_counter()


def celsius(kelvin):
    return np.asarray(kelvin) - 273.15


def reference(heat):
    """The lithosphere before thickening, with the chosen heat production."""
    upper, lower, mantle = LI.scaled_column(CRUST_KM)
    a_upper, a_lower = HEAT[heat]
    return (replace(upper, heat_production=a_upper),
            replace(lower, heat_production=a_lower), mantle)


def incubate(heat, factor, mantle, fertile=FERTILE, melt=ME.CRUST):
    """Thicken the reference column by `factor` and follow it for T_END_MYR."""
    return CO.incubate(reference(heat), factor, T_END_MYR, mantle=mantle,
                       T_base=T_BASE, melt=melt, fertile=fertile,
                       n=N_CELLS, dt_myr=DT_MYR)


def finish(fig):
    """Lay the figure out, check that no lettering collides, and show it."""
    fig.tight_layout()
    plotting.check_text(fig)
    plt.show()


# %% [markdown]
# ## 1. Thicken a column, and it is colder at every depth
#
# Take a lithosphere in thermal steady state and thicken it — crust and mantle
# together, by the same factor, quickly compared with the time heat needs to
# move. Every rock is carried down with the temperature it had. A rock that sat at
# 20 km is now at 40 km and is still as cool as it was at 20, so **the thickened
# column is colder at every depth than the one it replaced.**
#
# It does not stay that way. There is now twice the thickness of heat-producing
# crust under the same surface, and the steady state it is heading for is far
# hotter than where it started. The equation is the one from T01 with a source,
#
# $$\rho c_p \frac{\partial T}{\partial t} =
#   \frac{\partial}{\partial z}\!\left(k \frac{\partial T}{\partial z}\right) + A,$$
#
# solved here by `geodynkit.column` on a finite-volume grid, implicitly in time.
# The surface is held at 0 °C and the base of the lithosphere at the mantle
# adiabat.

# %%
ref = reference(CASE_HEAT)
q0 = LI.heat_flow_for_base_temperature(T_BASE, ref)
radiogenic = sum(lay.heat_production * lay.thickness_km * 1e3 for lay in ref)
print(f"reference column, heat production after {CASE_HEAT}:")
print(f"  surface heat flow {1e3 * q0:.0f} mW/m2, of which {1e3 * radiogenic:.0f} "
      f"from the crust and {1e3 * (q0 - radiogenic):.0f} from the mantle")
print(f"  Moho at {celsius(LI.geotherm(CRUST_KM, ref, surface_heat_flow=q0)):.0f} °C\n")

kept, layers = incubate(CASE_HEAT, CASE_FACTOR, "root")
z_km, t_myr = kept.z / 1e3, kept.time / MYR
moho_km = sum(lay.thickness_km for lay in layers[:-1])
T_before = CO.steady_geotherm(kept.z, ref, T_bottom=T_BASE)
T_steady = CO.steady_geotherm(kept.z, layers, T_bottom=T_BASE)

print(f"thickened {CASE_FACTOR:g} times: Moho at {moho_km:.0f} km, lithosphere "
      f"{z_km[-1] + z_km[0]:.0f} km")
print(f"{'depth':>8} {'before':>8} {'just after':>11} {'after 80 Myr':>13} {'steady state':>13}")
for d in (20.0, 35.0, 50.0, moho_km):
    i = np.argmin(np.abs(z_km - d))
    print(f"{d:>5.0f} km {celsius(T_before[i]):>6.0f} °C {celsius(kept.T[0, i]):>8.0f} °C "
          f"{celsius(kept.T[-1, i]):>10.0f} °C {celsius(T_steady[i]):>10.0f} °C")

# %%
gone, layers_gone = incubate(CASE_HEAT, CASE_FACTOR, "no root")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
shown = z_km <= 120.0
ax[0].plot(celsius(T_before[shown]), z_km[shown], color="0.55", lw=1.5,
           label="before thickening")
for when, colour in ((0.0, "C0"), (20.0, "C2"), (40.0, "C1"), (80.0, "C3")):
    k = np.argmin(np.abs(t_myr - when))
    ax[0].plot(celsius(kept.T[k, shown]), z_km[shown], colour, lw=1.8,
               label="just after" if when == 0 else f"{when:.0f} Myr later")
ax[0].plot(celsius(T_steady[shown]), z_km[shown], "k:", lw=1.2, label="new steady state")
ax[0].axhline(moho_km, color="0.4", lw=0.8, ls="--")
ax[0].set(xlabel="temperature (°C)", ylabel="depth (km)", xlim=(0, 1400), ylim=(120, 0))
ax[0].legend(fontsize=9, loc="lower left")
ax[0].text(0.97, 0.96, "(a)", transform=ax[0].transAxes, ha="right", va="top", fontsize=11)

i_mid = np.argmin(np.abs(z_km - moho_km / 2))
i_moho = np.argmin(np.abs(z_km - moho_km))
zg = gone.z / 1e3
j_mid, j_moho = np.argmin(np.abs(zg - moho_km / 2)), np.argmin(np.abs(zg - moho_km))
ax[1].plot(t_myr, celsius(kept.T[:, i_moho]), "C3", lw=1.8, label="Moho, root kept")
ax[1].plot(t_myr, celsius(gone.T[:, j_moho]), "C3--", lw=1.8, label="Moho, root removed")
ax[1].plot(t_myr, celsius(kept.T[:, i_mid]), "C0", lw=1.8, label="mid-crust, root kept")
ax[1].plot(t_myr, celsius(gone.T[:, j_mid]), "C0--", lw=1.8, label="mid-crust, root removed")
ax[1].set(xlabel="time since thickening (Myr)", ylabel="temperature (°C)",
          xlim=(0, T_END_MYR))
ax[1].legend(fontsize=9, loc="upper left")
ax[1].text(0.97, 0.05, "(b)", transform=ax[1].transAxes, ha="right", va="bottom", fontsize=11)
for a in ax:
    a.grid(alpha=0.3)
finish(fig)

# %% [markdown]
# **(a)** Geotherms of a lithosphere thickened to twice its thickness, with its
# mantle root in place. The dashed line is the new Moho. **(b)** Temperature at the
# Moho and in the middle of the crust, with the root kept and with it removed.
#
# Three things to take from this.
#
# **The steady state is irrelevant.** The radiogenic part of the temperature grows
# with the square of the thickness of the heat-producing layer, so the doubled
# crust is heading for a Moho at 1150 °C, two hundred degrees above its solidus.
# It will never arrive. Long before it could, the crust has melted, flowed, or
# been eroded.
#
# **The approach is slow.** Heat production alone warms rock at no more than
# $A/\rho c_p$ — about 12 K/Myr for 1 µW/m³ and 23 K/Myr for 2 — and conduction
# across the thickened crust takes $L^2/\pi^2\kappa$, 18 Myr for 70 km. Tens of
# millions of years is the natural unit.
#
# **The mantle decides the pace at depth.** With the root in place the lower crust
# sits on cold, thickened mantle that conducts heat *away* from it for the first
# tens of Myr, and the Moho warms slowly. Take the root away, so that hot
# asthenosphere stands 30 km below the Moho, and the base of the crust is heated
# from both sides. Removal of a thickened root is a process in its own right
# (Houseman et al. 1981); here it is a switch.

# %% [markdown]
# ## 2. The melting model
#
# Crust that warms far enough starts to melt. A model with one velocity field
# cannot move melt through rock, but it can do what every lithosphere-scale code
# of this kind does, which is four pieces of algebra: a **melt fraction** that
# depends on temperature and pressure, a **viscosity** that falls with it, a
# **density** that falls with it, and the **latent heat** consumed in producing
# it. `geodynkit.melting` holds all four. This section is about the first.
#
# The melt fraction is interpolated between a solidus and a liquidus. Write
# $\theta = (T - T_s)/(T_l - T_s)$, zero at the solidus and one at the liquidus;
# then the function of McKenzie & Bickle (1988) is
#
# $$M = 2.0684\,\theta - 4.0564\,\theta^2 + 2.988\,\theta^3,$$
#
# capped here at 0.3. The solidus and liquidus are quadratics in pressure. These
# are the values used for crust in Ellipsis and Underworld (Rey, Teyssier &
# Whitney 2009).

# %%
melt = ME.CRUST
linear = replace(melt, law="linear")
P_gpa = np.linspace(0.0, 2.0, 201)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(celsius(melt.T_solidus(P_gpa * 1e9)), P_gpa, "C3", lw=2, label="solidus")
ax[0].plot(celsius(melt.T_liquidus(P_gpa * 1e9)), P_gpa, "C1", lw=2, label="liquidus")
P_kept = LI.lithostatic_pressure(z_km, layers) / 1e9
crust_kept = z_km < moho_km
for when, style in ((0.0, "C0-"), (40.0, "C0--"), (80.0, "C0:")):
    k = np.argmin(np.abs(t_myr - when))
    ax[0].plot(celsius(kept.T[k, crust_kept]), P_kept[crust_kept], style, lw=1.6,
               label=f"crust, {when:.0f} Myr")
ax[0].set(xlabel="temperature (°C)", ylabel="pressure (GPa)", xlim=(0, 1500), ylim=(2.0, 0))
# Between solidus and liquidus, above 0.9 GPa, no curve passes.
ax[0].legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.655, 1.0))
ax[0].text(0.97, 0.96, "(a)", transform=ax[0].transAxes, ha="right", va="top", fontsize=11)

T_c = np.linspace(650.0, 1000.0, 351)
for P, colour in ((0.5e9, "C2"), (1.0e9, "C4")):
    ax[1].plot(T_c, melt.fraction(T_c + 273.15, P), colour, lw=2,
               label=f"cubic, {P / 1e9:.1f} GPa")
    ax[1].plot(T_c, linear.fraction(T_c + 273.15, P), colour, lw=1.4, ls="--",
               label=f"linear, {P / 1e9:.1f} GPa")
ax[1].axhspan(melt.weak_start, melt.weak_end, color="0.85", zorder=0)
ax[1].text(655.0, 0.5 * (melt.weak_start + melt.weak_end), "weakening",
           va="center", fontsize=9, color="0.3")
ax[1].set(xlabel="temperature (°C)", ylabel="melt fraction", xlim=(650, 1000), ylim=(0, 0.35))
ax[1].legend(fontsize=9, loc="lower right")
ax[1].text(0.03, 0.96, "(b)", transform=ax[1].transAxes, ha="left", va="top", fontsize=11)
for a in ax:
    a.grid(alpha=0.3)
finish(fig)

print(f"{'':>10} {'solidus':>9} {'liquidus':>9}   melt fraction at 700, 750, 800, 850, 900 °C")
for P in (0.2e9, 0.5e9, 1.0e9, 1.5e9):
    M = melt.fraction(np.array([700, 750, 800, 850, 900]) + 273.15, P)
    print(f"{P / 1e9:>6.1f} GPa {celsius(melt.T_solidus(P)):>6.0f} °C {celsius(melt.T_liquidus(P)):>6.0f} °C   "
          + "  ".join(f"{m:.2f}" for m in M))

# %% [markdown]
# **(a)** Solidus and liquidus, with the geotherm of the thickened crust of
# section 1 at three times. **(b)** Melt fraction against temperature for the cubic
# law and for a straight line between the same end points. The grey band is the
# range of melt fraction over which viscosity is reduced (section 5).
#
# The solidus sits at 690–720 °C between 0.2 and 1 GPa. Above 1 GPa it climbs
# steeply, and that matters in thick crust: the geotherm has to chase a solidus
# that retreats with depth, which is why in panel (a) the crust first touches it
# in its middle and not at its base.
#
# **How far to trust it.** Experiments on Himalayan metapelites put the start of
# muscovite dehydration melting at 750–800 °C between 0.6 and 1 GPa (Patiño Douce
# & Harris 1998), so this solidus starts a few tens of degrees early. Muscovite
# and biotite together yield at most about a quarter of the rock as melt
# (Thompson & Connolly 1995). The cubic reaches a quarter near 810 °C at 1 GPa, so
# it describes fertile, mica-rich crust; granitic or mafic crust yields much less
# at the same temperature. The cap at 0.3 stands for two things at once, the
# fertility of the rock and the fact that melt beyond that much would segregate
# and leave. Real melting is stepped — muscovite out, then biotite out — and no
# two-curve model reproduces the steps. The onset is right to within tens of
# degrees and the total is right once capped.
#
# **Which rock melts** is a separate decision, made with `FERTILE`. The default
# lets the whole crust melt, as in the models this parameterisation comes from,
# which have one crustal material. A lower crust of mafic granulite would not
# melt at these temperatures, and section 4 shows what that changes.

# %% [markdown]
# ## 3. Latent heat, and a test with an exact answer
#
# Melting absorbs heat without raising temperature. With $L$ the latent heat and
# $M(T)$ the melt fraction, the energy equation gains a sink $-\rho L\,\partial M/\partial t$,
# and since $M$ is a function of temperature that is the same as a larger heat
# capacity,
#
# $$\rho\left(c_p + L \frac{\partial M}{\partial T}\right)\frac{\partial T}{\partial t}
#   = \frac{\partial}{\partial z}\!\left(k \frac{\partial T}{\partial z}\right) + A.$$
#
# With $L$ = 300 kJ/kg, crust that has just begun to melt behaves as if its heat
# capacity were twice that of the solid. Heating slows down exactly when it
# starts to matter.

# %%
P1 = 1.0e9
Ts1 = float(melt.T_solidus(P1))
print(f"effective heat capacity just above the solidus at 1 GPa: "
      f"{melt.effective_heat_capacity(Ts1 + 0.5, P1) / 1000.0:.2f} x the solid value")

dry = ME.heating_time(973.15, 1073.15, P1, 2e-6, model=ME.NO_MELT) / MYR
wet = ME.heating_time(973.15, 1073.15, P1, 2e-6) / MYR
print(f"\nheating from 700 to 800 °C at 1 GPa with 2 µW/m3 and no conduction:")
print(f"  without melting  {dry:.2f} Myr")
print(f"  with melting     {wet:.2f} Myr   (melt fraction reaches "
      f"{float(melt.fraction(1073.15, P1)):.2f})")

# An insulated column with no temperature gradient is the same problem.
n0 = 20
h0 = CO.evolve_column(np.full(n0, 973.15), CO.cell_centres(10.0, n0), wet * MYR / 400, 400,
                      conductivity=1e-12, heat_production=2e-6, density=2700.0,
                      T_top=973.15, q_bottom=0.0, melt=melt, pressure=np.full(n0, P1))
print(f"  column solver    reaches {celsius(h0.T[-1].mean()):.2f} °C in that time, "
      f"energy imbalance {h0.budget_error[-1]:+.1e}")

# %% [markdown]
# That clock is exact — it is an energy budget, not an approximation — so a
# numerical column with no temperature gradient has to reproduce it, and does.
#
# The harder test has conduction in it. Take a half-space just below its solidus
# and raise its surface to a temperature between solidus and liquidus. A front of
# partial melting moves in. With a *linear* melt law the partly molten zone simply
# has a larger heat capacity, so each zone obeys the ordinary diffusion equation
# with its own diffusivity, and the solution is a pair of error functions joined
# at the solidus isotherm. The front is at
#
# $$X(t) = 2\lambda\sqrt{\kappa_m t},$$
#
# where $\kappa_m$ is the diffusivity of the partly molten zone and $\lambda$
# follows from continuity of heat flux at the front (`melting.mushy_zone_lambda`).
#
# There are two ways to step the heat capacity through time, and the test
# separates them:
#
# * **lagged** — evaluate $c_p + L\,\partial M/\partial T$ at the start of the step.
#   One linear solve.
# * **secant** — use $c_p + L\,\Delta M/\Delta T$ across the step, with $\Delta M$ the
#   melt actually produced, and repeat the solve a few times until that is
#   consistent.
#
# Alongside the front position, the column reports its **enthalpy budget**: the
# change in $\sum\rho\,(c_p T + L M)$ against the heat that entered. The scheme is a
# finite-volume one and conserves energy by construction, so any imbalance is the
# latent-heat treatment's doing.

# %%
law = ME.MeltModel(name="test", solidus=(973.15, 0.0, 0.0),
                   liquidus=(1473.15, 0.0, 0.0), law="linear", cap=1.0)
rho_t, cp_t, k_t = 2700.0, 1000.0, 2.5
lam, ratio = ME.mushy_zone_lambda(873.15, 1173.15, 973.15, 1473.15, law.latent_heat)
print(f"similarity constant lambda = {lam:.5f};  kappa_m / kappa_s = {ratio:.3f}")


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


print(f"\n{'cells':>6} {'steps':>6} {'dt (kyr)':>9}   "
      f"{'lagged: front':>14} {'budget':>8}   {'secant: front':>14} {'budget':>8}")
results = {}
for n, nt in ((120, 50), (240, 200), (480, 800)):
    row = f"{n:>6} {nt:>6} {1e3 / nt:>9.2f}   "
    for scheme in ("lagged", "secant"):
        z, h, T_exact, X, X_num = front_test(n, nt, scheme)
        results[(n, scheme)] = (z, h, T_exact, X, X_num)
        row += f"{100 * (X_num - X) / X:>+13.2f}% {100 * h.budget_error[-1]:>+7.3f}%   "
    print(row)
lam_dry = ME.mushy_zone_lambda(873.15, 1173.15, 973.15, 1473.15, 0.0)[0]
X_dry = 2.0 * lam_dry * np.sqrt(k_t / (rho_t * cp_t) * MYR)
print(f"\nexact front position after 1 Myr: {X / 1e3:.3f} km "
      f"({X_dry / 1e3:.3f} km if melting took no heat)")

# %%
z, h, T_exact, X, X_num = results[(240, "secant")]
steps = np.array([25, 50, 100, 200, 400, 800])
budget = {s: [abs(front_test(240, int(nt), s)[1].budget_error[-1]) for nt in steps]
          for s in ("lagged", "secant")}

fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
ax[0].plot(z / 1e3, celsius(T_exact), "k-", lw=2.5, alpha=0.35, label="similarity solution")
ax[0].plot(z[::4] / 1e3, celsius(h.T[-1][::4]), "C3o", ms=3.5, label="column solver")
ax[0].axvline(X / 1e3, color="0.4", lw=0.8, ls="--")
ax[0].axhline(700.0, color="0.4", lw=0.8, ls=":")
ax[0].set(xlabel="distance from the heated surface (km)", ylabel="temperature (°C)", xlim=(0, 30))
ax[0].legend(fontsize=9, loc="upper right")
ax[0].text(0.97, 0.05, "(a)", transform=ax[0].transAxes, ha="right", va="bottom", fontsize=11)

ax[1].loglog(1e3 / steps, budget["lagged"], "C0o-", lw=1.8, label="lagged")
ax[1].loglog(1e3 / steps, budget["secant"], "C3s-", lw=1.8, label="secant")
ax[1].set(xlabel="timestep (kyr)", ylabel="enthalpy imbalance (fraction)")
ax[1].set_xticks(1e3 / steps, labels=[f"{v:g}" for v in 1e3 / steps])
ax[1].minorticks_off()
ax[1].legend(fontsize=9, loc="center right")
ax[1].text(0.03, 0.96, "(b)", transform=ax[1].transAxes, ha="left", va="top", fontsize=11)
for a in ax:
    a.grid(alpha=0.3, which="both")
finish(fig)

# %% [markdown]
# **(a)** Temperature after 1 Myr against the similarity solution; the dashed line
# is the exact position of the melting front and the dotted one the solidus.
# **(b)** Energy imbalance of the two schemes against the timestep.
#
# Both schemes put the front where it belongs, to within half a percent. They
# differ in the books. The lagged form is out by a few percent of the energy, in
# proportion to the timestep: it uses the slope of $M$ at the start of each step,
# and so miscounts the melt produced in a cell that crosses the solidus within
# one. The secant form counts the melt actually produced and closes the budget to
# about one part in a hundred thousand.
#
# This is why the rest of this notebook uses the secant scheme. It is also why
# T19, whose flow model solves the energy equation once per step with a lagged
# coefficient, first runs that model with nothing moving and checks it against
# this column: the lagged form is accurate enough, and the comparison is what
# says so.

# %% [markdown]
# ## 4. The clock
#
# Now the question the notebook set out with. Thicken the lithosphere, and ask
# when the crust first melts and when the melt fraction first passes 0.15, where
# melt begins to weaken rock. Three things are varied:
#
# * the **heat production** of the crust, from three published columns;
# * the **amount of thickening**, by 1.5 or by 2;
# * what the **mantle** does: the root stays, the root is removed, or — the
#   assumption of crust-only models — the mantle goes on delivering a fixed
#   20 mW/m² through the Moho.

# %%
def clock(history):
    """Times (Myr) of first melt and of M > 0.15, and the depth of first melt (km)."""
    t, peak = history.time / MYR, history.melt.max(axis=1)
    first = t[np.argmax(peak > 0)] if (peak > 0).any() else np.nan
    weak = t[np.argmax(peak > melt.weak_start)] if (peak > melt.weak_start).any() else np.nan
    depth = (history.z[np.argmax(history.melt[np.argmax(peak > 0)])] / 1e3
             if (peak > 0).any() else np.nan)
    return first, weak, depth


def cell(first, weak, depth):
    if np.isnan(first):
        return f"{'never':>22}"
    late = "  --" if np.isnan(weak) else f"{weak:4.0f}"
    return f"{first:5.0f} /{late} at {depth:3.0f} km"


scenarios = (("root kept", "root"), ("root removed", "no root"), ("20 mW/m2 at the Moho", 0.020))
print("first melt / melt fraction above 0.15 (Myr after thickening), and where melting starts\n")
print(f"{'heat production':>24} {'x':>4}  " + "  ".join(f"{name:>22}" for name, _ in scenarios))
histories = {}
for heat in HEAT:
    for factor in (1.5, 2.0):
        row = f"{heat:>24} {factor:>4.1f}  "
        for name, mantle in scenarios:
            histories[(heat, factor, name)] = incubate(heat, factor, mantle)
            row += cell(*clock(histories[(heat, factor, name)][0])) + "  "
        print(row)
worst = max(abs(h.budget_error[-1]) for h, _ in histories.values())
print(f"\nlargest enthalpy imbalance in these {len(histories)} runs: {worst:.1e}")

# %% [markdown]
# Read the table by columns first. **With its root in place, thickened crust of
# ordinary heat production does not melt in 80 Myr**, even doubled. Only the most
# radiogenic column gets there, after 51 Myr. Remove the root and five of the six
# columns melt; hold the mantle heat flow at 20 mW/m² and three do.
#
# Then by rows. Between the least and the most radiogenic column the heat
# production of the crust doubles, and that alone moves crust thickened by a half
# from "never" to "25–31 Myr". Heat production is not well known for any real
# orogen, and it controls the answer as strongly as everything else together.
#
# And look at *where* melting starts. On a cold root it starts in the middle of
# the crust, because the Moho is being cooled from below and the solidus rises
# with depth. Heated from below it starts at the Moho. The same crust produces a
# mid-crustal melt layer in one case and a molten base in the other.

# %%
A_upper = np.linspace(1.0e-6, 2.6e-6, 17)
sweep = {name: [] for name, _ in scenarios}
for a in A_upper:
    HEAT["sweep"] = (a, 0.375 * a)            # lower crust in Beaumont et al.'s ratio
    for name, mantle in scenarios:
        sweep[name].append(clock(incubate("sweep", 2.0, mantle)[0])[:2])
del HEAT["sweep"]

fig, ax = plt.subplots(figsize=(7.2, 4.2))
for (name, _), colour in zip(scenarios, ("C0", "C3", "C2")):
    first, weak = np.array(sweep[name]).T
    ax.plot(A_upper * 1e6, first, colour, lw=2, label=name)
    ax.plot(A_upper * 1e6, weak, colour, lw=1.4, ls="--")
ax.set(xlabel="heat production of the upper crust (µW/m³)",
       ylabel="time after thickening (Myr)", xlim=(1.0, 2.6), ylim=(0, T_END_MYR))
ax.legend(fontsize=9, loc="lower left")
ax.grid(alpha=0.3)
finish(fig)

# %% [markdown]
# Time to the first melt (solid) and to a melt fraction of 0.15 (dashed) in crust
# thickened to twice its thickness, against the heat production of its upper half.
# Where a curve stops, nothing melts within 80 Myr.
#
# ### A fertile upper crust over a lower crust that does not melt
#
# So far the whole crust could melt. Restrict melting to the upper crust — felsic
# and mica-bearing, over a mafic lower crust that is not — and the picture
# changes in a way that matters for the flow models.

# %%
print(f"{CASE_HEAT}, thickened {CASE_FACTOR:g} times, root removed\n")
print(f"{'fertile':>14} {'first melt':>11} {'at':>7} {'M > 0.15':>9} {'partly molten at 40, 60, 80 Myr':>34}")
for label, fertile in (("whole crust", "crust"), ("upper crust", ("upper crust",))):
    h, lay = incubate(CASE_HEAT, CASE_FACTOR, "no root", fertile=fertile)
    first, weak, depth = clock(h)
    dz = (h.z[1] - h.z[0]) / 1e3
    thick = [dz * (h.melt[np.argmin(np.abs(h.time / MYR - when))] > 0).sum()
             for when in (40.0, 60.0, 80.0)]
    print(f"{label:>14} {first:>7.0f} Myr {depth:>4.0f} km {weak:>5.0f} Myr "
          + "".join(f"{v:>9.0f} km" for v in thick))

# %% [markdown]
# With only the upper crust fertile, melting starts later and at half the depth,
# at the base of the fertile layer, and the partly molten layer stays thin: a
# mid-crustal sheet between a cold lid and a lower crust that keeps its strength.
# That is the geometry of the crustal channels proposed for the Himalaya
# (Beaumont et al. 2004, who exclude the lower crust from melt weakening for this
# reason). With the whole crust fertile the lower crust melts through, and it is
# the base of the crust that flows.

# %% [markdown]
# ## 5. What heating does to strength
#
# The reason any of this matters to a mountain belt is viscosity. Take the column
# of the configuration block — the most radiogenic one, doubled, root removed —
# and follow its temperature and melt through time.

# %%
case, case_layers = histories[(CASE_HEAT, CASE_FACTOR, "root removed")]
zc_km, tc_myr = case.z / 1e3, case.time / MYR
moho_case = sum(lay.thickness_km for lay in case_layers[:-1])
P_case = LI.lithostatic_pressure(zc_km, case_layers)

fig = plotting.field_panel(
    celsius(case.T).T, tc_myr, zc_km, kind="temperature", label="temperature",
    unit="°C", series=[0, 1400, 20], contours=[400, 600, 800, 1000, 1200],
    xlabel="time since thickening (Myr)", ylabel="depth (km)",
    width_cm=15.0, height_cm=8.0)
melt_grid = plotting.to_grid(case.melt.T, tc_myr, zc_km, name="melt fraction")
fig.grdcontour(grid=melt_grid, levels=[0.01], pen="1.6p,white")
fig.grdcontour(grid=melt_grid, levels=[melt.weak_start], pen="1.6p,white,4_2:0")
fig.plot(x=[0, T_END_MYR], y=[moho_case, moho_case], pen="1p,black,2_2:0")
fig.show()

# %% [markdown]
# Temperature through time in the doubled column with its root removed, with
# isotherms every 200 °C. The solid white line encloses rock that is partly molten
# and the dashed white line rock with a melt fraction above 0.15; the black dashes
# mark the Moho. Melting starts at the base of the crust and climbs.
#
# Now the viscosity of that column, from the flow laws of Part 3 at a strain rate
# of 10⁻¹⁵ s⁻¹. Two published rules turn melt into weakness. In the Sydney codes
# viscosity falls by a factor of a thousand as the melt fraction goes from 0.15 to
# 0.30 (Rey, Teyssier & Whitney 2009). Beaumont et al. (2004) skip the melt
# fraction altogether and ramp the viscosity of the upper and middle crust down to
# 10¹⁹ Pa s between 700 and 750 °C. A third curve applies the first rule in
# log-viscosity, for a reason that the figure makes plain.

# %%
STRAIN_RATE = 1e-15
RULES = {"none": "flow law alone",
         "ramp": "melt fraction, 0.15 to 0.30",
         "log-ramp": "the same, in log-viscosity",
         "window": "700 to 750 °C, upper crust"}


def crust_viscosity(T, rule):
    """Viscosity (Pa s) through the column `case` at temperature profile T."""
    eta = np.empty_like(T)
    bottoms = np.cumsum([lay.thickness_km for lay in case_layers])
    for i, lay in enumerate(case_layers):
        sel = (zc_km < bottoms[i]) & (zc_km >= (bottoms[i - 1] if i else 0.0))
        eta[sel] = LI.dislocation_creep_viscosity(lay, T[sel], STRAIN_RATE, P_case[sel])
    M = np.where(zc_km < moho_case, melt.fraction(T, P_case), 0.0)
    if rule in ("ramp", "log-ramp"):
        eta = eta * melt.viscosity_factor(M, form=rule)
    elif rule == "window":
        upper = zc_km < case_layers[0].thickness_km
        eta = np.where(upper, ME.temperature_window_viscosity(eta, T), eta)
    return np.clip(eta, 1e19, 1e26)


t_hot = 60.0
k_hot = np.argmin(np.abs(tc_myr - t_hot))
styles = {"none": "k-", "ramp": "C3--", "log-ramp": "C1-.", "window": "C0:"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for a, k, letter in ((ax[0], 0, "(a)"), (ax[1], k_hot, "(b)")):
    for rule, label in RULES.items():
        a.semilogx(crust_viscosity(case.T[k], rule), zc_km, styles[rule], lw=2, label=label)
    a.axhline(moho_case, color="0.4", lw=0.8, ls="--")
    a.axhline(case_layers[0].thickness_km, color="0.7", lw=0.8)
    a.set(xlabel="viscosity (Pa s)", xlim=(5e18, 2e26), ylim=(zc_km[-1] + zc_km[0], 0))
    a.text(0.97, 0.04, letter, transform=a.transAxes, ha="right", va="bottom", fontsize=11)
    a.grid(alpha=0.3)
ax[0].set_ylabel("depth (km)")
ax[0].legend(fontsize=9, loc="lower left")
finish(fig)

print("thickness of crust weaker than 1e20 Pa s, and its depth range (km)\n")
print(f"{'Myr':>5}  " + "  ".join(f"{label:>28}" for label in RULES.values()))
for when in (40.0, 50.0, 60.0, 80.0):
    row = f"{when:>5.0f}  "
    for rule in RULES:
        eta = crust_viscosity(case.T[np.argmin(np.abs(tc_myr - when))], rule)
        weak = (eta < 1e20) & (zc_km < moho_case)
        span = f" ({zc_km[weak].min():.0f}-{zc_km[weak].max():.0f})" if weak.any() else ""
        row += f"{f'{weak.sum() * (zc_km[1] - zc_km[0]):.0f}{span}':>28}  "
    print(row)
k80 = np.argmin(np.abs(tc_myr - 80.0))
i_uc = np.argmin(np.abs(zc_km - case_layers[0].thickness_km + 0.5 * (zc_km[1] - zc_km[0])))
print(f"\nbase of the upper crust after 80 Myr: {celsius(case.T[k80, i_uc]):.0f} °C, "
      f"{crust_viscosity(case.T[k80], 'none')[i_uc]:.1e} Pa s by the flow law alone")

# %% [markdown]
# Viscosity of the lithosphere **(a)** just after thickening and **(b)** 60 Myr
# later, by the flow law alone and with each weakening rule. The dashed line is
# the Moho and the grey line the base of the upper crust.
#
# Just after thickening the crust is cold and nothing is weak. Sixty million
# years on, each rule has cut a weak layer into the column — and not the same
# layer. The melt-fraction rule weakens the lower crust, where the melt is. The
# temperature window acts on the upper crust alone and weakens its base, 35 km
# higher. Which of the two an orogen has decides whether its plateau rides on a
# flowing lower crust or on a channel in its middle.
#
# The table shows something about the published ramp that is easy to miss. It is
# linear in *viscosity*, so nearly all of its thousandfold drop comes in the last
# few percent of melt below the cap. In this column that makes it a switch: the
# lower crust keeps most of its strength until 50 Myr and has lost all of it by
# 60. The same ramp taken in log-viscosity opens ten million years earlier. Both
# are defensible, and no experiment on partly molten crust at geological strain
# rates decides between them; the point is to know which one a model uses.
#
# The flow law alone is not far behind. It brings the base of the upper crust to
# 10²⁰ Pa s after 80 Myr, at 860 °C — the temperature Beaumont et al. (2004) give
# for the same event in their model without melt weakening, which has to pass
# 850 °C before a channel forms.

# %% [markdown]
# ## 6. Small and cold, or large and hot: a race
#
# Put the clock beside the time it takes to build the thickness in the first
# place. A belt that ends up 150 km wide with crust of twice the normal thickness
# has absorbed 150 km of convergence:

# %%
width_km, factor = 150.0, 2.0
first, weak, _ = clock(histories[(CASE_HEAT, factor, "root removed")][0])
print(f"convergence needed for a {width_km:.0f} km wide belt of {factor:g}x crust: "
      f"{(factor - 1) * width_km:.0f} km")
for rate in (1.0, 2.0, 5.0):
    print(f"  at {rate:.0f} cm/yr: {(factor - 1) * width_km / (10.0 * rate):5.1f} Myr to thicken")
print(f"first melt after thickening: {first:.0f} Myr; melt fraction above 0.15: {weak:.0f} Myr"
      f"   (most radiogenic column, root removed)")
first, weak, _ = clock(histories[(CASE_HEAT, factor, "root kept")][0])
print(f"                             {first:.0f} Myr with the root kept")

# %% [markdown]
# Thickening is fast and heating is slow. At plate rates the crust is thick within
# a few million years and then waits, cold, for tens of millions more. An orogen
# observed in that interval is the small, cold kind however large it is going to
# become. To be hot it has to be old as well as thick — or radiogenic, or have
# lost its root.
#
# That is the temperature–magnitude view of orogens (Beaumont et al. 2006;
# Jamieson & Beaumont 2013), and the same clock appears in models that grow the
# orogen instead of assuming it: in those of Wolf et al. (2021), with 1.15 µW/m³
# in the upper crust, the plateau stage begins when the middle crust reaches about
# 700 °C, after roughly 500 km of convergence.
#
# It also sets the plan for the rest of Part 5. A flow model that has to finish in
# half an hour of laptop time cannot run for 50 Myr of incubation, and does not
# need to: the cold orogens of T17 and T18 are built by shortening, and the hot
# one of T19 starts from a column that has already been thickened and incubated —
# by the function used in this notebook.

# %%
print(f"runtime of this notebook: {time.perf_counter() - t_start:.0f} s")

# %% [markdown]
# ## What this model leaves out
#
# * **Erosion.** Nothing is removed from the top. England & Thompson (1984) unroof
#   their thickened crust over 50–200 Myr, which carries hot rock towards the
#   surface and takes heat-producing crust away.
# * **Thickening that takes time, or that is not uniform.** Here it is instant and
#   homogeneous. A thrust sheet emplaced on top of another gives a sawtooth
#   geotherm with a cold slab in the middle.
# * **Melt that moves.** Melt stays in its source, with its latent heat and its
#   heat-producing elements. In nature it rises, cools the source and heats what
#   it intrudes. The cap on melt fraction is the only stand-in for that.
# * **Heat from deformation**, and any change of conductivity with temperature.
#
# ## Extend this
#
# * Add erosion: remove the top of the column at a steady rate and move the grid
#   with it. How fast does it have to be to stop the crust melting at all?
# * Replace homogeneous thickening by a thrust sheet — the reference geotherm
#   stacked on itself — and compare the first 20 Myr.
# * Set `FERTILE = ("upper crust",)` and repeat section 5. How thick is the weak
#   layer now, and how many cells of a 4 km mesh would it span?
# * Give the melt law a narrower interval, liquidus 100 K above solidus. Where
#   does the lagged scheme's energy error go, and why?
# * The cap is 0.3. Set it to 0.2 and find what changes in the clock and what does
#   not.
#
# ## References
#
# * Beaumont, C., Jamieson, R.A., Nguyen, M.H. & Medvedev, S. (2004). Crustal channel flows: 1. Numerical models with applications to the tectonics of the Himalayan-Tibetan orogen. *J. Geophys. Res.* 109, B06406. https://doi.org/10.1029/2003JB002809
# * Beaumont, C., Nguyen, M.H., Jamieson, R.A. & Ellis, S. (2006). Crustal flow modes in large hot orogens. *Geol. Soc. London Spec. Publ.* 268, 91–145. https://doi.org/10.1144/GSL.SP.2006.268.01.05
# * England, P.C. & Thompson, A.B. (1984). Pressure–temperature–time paths of regional metamorphism I. Heat transfer during the evolution of regions of thickened continental crust. *J. Petrol.* 25, 894–928. https://doi.org/10.1093/petrology/25.4.894
# * Houseman, G.A., McKenzie, D.P. & Molnar, P. (1981). Convective instability of a thickened boundary layer and its relevance for the thermal evolution of continental convergent belts. *J. Geophys. Res.* 86, 6115–6132. https://doi.org/10.1029/JB086iB07p06115
# * Jamieson, R.A. & Beaumont, C. (2013). On the origin of orogens. *GSA Bull.* 125, 1671–1702. https://doi.org/10.1130/B30855.1
# * McKenzie, D. & Bickle, M.J. (1988). The volume and composition of melt generated by extension of the lithosphere. *J. Petrol.* 29, 625–679. https://doi.org/10.1093/petrology/29.3.625
# * Naliboff, J. & Buiter, S.J.H. (2015). Rift reactivation and migration during multiphase extension. *Earth Planet. Sci. Lett.* 421, 58–67. https://doi.org/10.1016/j.epsl.2015.03.050
# * Patiño Douce, A.E. & Harris, N. (1998). Experimental constraints on Himalayan anatexis. *J. Petrol.* 39, 689–710. https://doi.org/10.1093/petroj/39.4.689
# * Rey, P.F., Teyssier, C. & Whitney, D.L. (2009). The role of partial melting and extensional strain rates in the development of metamorphic core complexes. *Tectonophysics* 477, 135–144. https://doi.org/10.1016/j.tecto.2009.03.010
# * Thompson, A.B. & Connolly, J.A.D. (1995). Melting of the continental crust: some thermal and petrological constraints on anatexis in continental collision zones and other tectonic settings. *J. Geophys. Res.* 100, 15565–15579. https://doi.org/10.1029/95JB00191
# * Wolf, S.G., Huismans, R.S., Muñoz, J.-A., Curry, M.E. & van der Beek, P. (2021). Growth of collisional orogens from small and cold to large and hot — inferences from geodynamic models. *J. Geophys. Res. Solid Earth* 126, e2020JB021168. https://doi.org/10.1029/2020JB021168
#
# **Next:** T17 gives the flow model a base that can sink, so that the mountains
# it builds have roots.
