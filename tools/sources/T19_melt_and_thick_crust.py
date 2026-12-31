# %% [markdown]
# # T19 — A plateau that flows: what melt does, and what the lowland allows
#
# **Part 5, mountain belts.**
#
# T16 ended with an estimate. Crust that has been thick for tens of millions of years is
# weak enough to be squeezed out from under a plateau by the plateau's own weight, and
# melt decides how fast. The estimate assumed a channel with rigid walls that goes on for
# ever. This notebook puts it to the test with a model that solves for the flow.
#
# The model is a plateau that is already there: crust twice as thick as normal, fifty
# million years after it was thickened, next to a lowland with crust of 35 km. The walls
# stand still, and whatever happens is the crust's own doing. Two things are varied. Melt
# may weaken the rock or not. And the Moho of the lowland is at 600, 700 or 800 °C.
#
# The second turns out to matter more. In front of a cold lowland the plateau stays
# where it is, molten or not. In front of a hot one its lower crust pours out, and what
# was a steep edge becomes a long slope. Eastern Tibet has a margin of each kind, and the
# last section puts them side by side with the models.
#
# ## Learning objectives
#
# 1. Put melting into a flow model as algebra on fields it already has, and test it
#    against a column solver.
# 2. Start a model from a plateau that already exists, and have it start afloat.
# 3. Recognise channel flow, by comparing a velocity profile with lubrication theory.
# 4. Judge a scaling law by the assumption it rests on.
# 5. Cut profiles across the margins of eastern Tibet with `pygmt.grdtrack`, and say what the
#    models explain about them and what they do not.
#
# ## Prerequisites and runtime
#
# * T16 (the melting model, the clock and the channel), T17 (the floating box).
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 15 minutes** on two cores, for two benchmarks and five model runs.

# %%
# === USER CONFIGURATION ===
HEAT = (2.0e-6, 0.75e-6)      # heat production of upper and lower crust, W/m3: T16's column
FACTOR = 2.0                  # the plateau's crust is this many times the lowland's 35 km
AGE_MYR = 50.0                # how long ago it was thickened
PLATEAU_KM = 150.0            # its edge, from the left wall: the middle of a ramp ...
RAMP_KM = 60.0                # ... this wide, from the plateau down to the lowland
COLD, WARM, HOT = 600, 700, 800     # temperature at the Moho of the lowland, °C
NX, NY = 96, 24               # cells across and down a box of 400 km by 100 km
TIME_MYR = 4.0                # how long the plateau is left to itself
DT_MAX = 1e-3                 # longest timestep, 40 kyr; the first is a tenth of that
MU_MIN = 1e19                 # lower limit on viscosity, Pa s

# %%
import os
import sys
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
import pygmt
import xarray as xr

sys.path.insert(0, "..")
from geodynkit import column as CO, launch, lithosphere as LI, melting as ME, plotting

DRIVER = os.path.join("..", "tools", "gadopt_orogen_case.py")
MYR, YEAR, G = CO.SECONDS_PER_MYR, CO.SECONDS_PER_MYR / 1e6, 9.81
CRUST_KM, T_BASE = 35.0, 1613.0
melt = ME.CRUST


def celsius(kelvin):
    return np.asarray(kelvin) - 273.15


# %% [markdown]
# ## 1. A plateau from T16's clock
#
# The column is the one that T16 follows: the plate of Part 3 with the heat production of
# Beaumont et al. (2004), its crust made twice as thick, its mantle root gone.
# `column.incubate` thickens it and lets it warm. The flow model gets the temperature after
# `AGE_MYR` as a table.

# %%
upper, lower, mantle = LI.scaled_column(CRUST_KM)
plate = (replace(upper, heat_production=HEAT[0]), replace(lower, heat_production=HEAT[1]), mantle)
history, layers = CO.incubate(plate, FACTOR, AGE_MYR, mantle="no root", T_base=T_BASE, melt=melt)
z_col = history.z / 1e3
T_col, M_col = history.T[-1], history.melt[-1]
moho_col = sum(layer.thickness_km for layer in layers[:-1])


def save_geotherm(path, T):
    """Depth below the column's own surface (km) and temperature (K), for the driver."""
    np.savetxt(path, np.column_stack([np.r_[0.0, z_col, 100.0], np.r_[273.0, T, T_BASE]]), fmt="%.4f")


def crust_viscosity(z_km, T, top_km, upper_km, melts, strain_rate=1e-15):
    """Viscosity (Pa s) of a column of crust, from the flow laws and, if `melts`, the ramp of T16.

    The surface is `top_km` above depth zero, the base of the upper crust at `upper_km`.
    """
    P = G * 1e3 * (upper.density * (np.minimum(z_km, upper_km) + top_km)
                   + lower.density * np.maximum(z_km - upper_km, 0.0))
    eta = np.where(z_km < upper_km, LI.dislocation_creep_viscosity(upper, T, strain_rate, P),
                   LI.dislocation_creep_viscosity(lower, T, strain_rate, P))
    if melts:
        eta = eta * melt.viscosity_factor(melt.fraction(T, P))
    return np.clip(eta, MU_MIN, 1e26)


os.makedirs("runs", exist_ok=True)
save_geotherm("runs/plateau.txt", T_col)

in_crust, half = z_col < moho_col, FACTOR * upper.thickness_km
print(f"{AGE_MYR:.0f} Myr after thickening: crust {moho_col:.0f} km thick, "
      f"Moho at {celsius(np.interp(moho_col, z_col, T_col)):.0f} °C")
for level, what in ((0.0, "partly molten"), (melt.weak_start, f"melt fraction above {melt.weak_start}")):
    here = M_col > level
    print(f"  {what}: {z_col[here].min():.0f} to {z_col[here].max():.0f} km")
print("\nviscosity at 1e-15 1/s (Pa s), and a channel 15 km thick that lets as much through")
print(f"{'':>24}" + "".join(f"{d:>9.0f} km" for d in (30, 40, 50, 60, 69)) + f"{'channel':>12}")
let_through = {}
for melts, name in ((False, "flow law alone"), (True, "weakened by its melt")):
    eta = crust_viscosity(z_col[in_crust], T_col[in_crust], 0.0, half, melts)
    let_through[melts] = CO.channel(history.z[in_crust], eta)
    print(f"{name:>24}" + "".join(f"{np.interp(d, z_col[in_crust], eta):>12.1e}" for d in (30, 40, 50, 60, 69))
          + f"{15e3 ** 3 / (12 * let_through[melts]):>12.1e}")
assert 1000 < celsius(np.interp(moho_col, z_col, T_col)) < 1130
assert 2 < let_through[True] / let_through[False] < 5

# %% [markdown]
# The lower half of the crust is partly molten and all of the lower crust is past the melt
# fraction at which weakening sets in. The channel in the last column is T16's measure. With
# the melt, the crust lets three times as much rock through as without.
#
# ## 2. Melt in the flow model
#
# The driver gains one block, and all of it is algebra on fields that the model has
# already:
#
# ```python
# P = (p_reference + p_lagged) * STRESS                    # total pressure, Pa
# theta = clip((T - T_solidus(P)) / (T_liquidus(P) - T_solidus(P)), 0, 1)
# M = min(2.0684*theta - 4.0564*theta**2 + 2.988*theta**3, cap)   # of crust
#
# viscosity *= factor(M) ** crust_fraction
# density   *= 1 - 0.13 * M * crust_fraction
# rhocp      = 1 + (L / cp) * dM/dT                        # latent heat, in the energy equation
# ```
#
# Three choices in it deserve a word.
#
# The solidus needs the **total pressure**. The solver returns the pressure in excess of a
# reference column (T17), and under a plateau the excess is the weight of the plateau. It is
# taken from the step before, so that the melt stands still while the flow is found.
#
# Every effect is **blended like the property it acts on**. The level set smears the Moho
# over a cell or so, density is averaged across it arithmetically and viscosity
# geometrically. So the change in density is multiplied by the fraction of crust, and the
# factor on the viscosity is raised to it.
#
# The latent heat is **lagged**. G-ADOPT's energy equation carries a factor `rhocp` in front
# of the time derivative and the advection, which is just what a larger heat capacity
# needs. The driver evaluates it at the temperature of the step before, so the solve stays
# linear. T16 showed that this form loses a little energy where the secant form loses none.
# The next section measures how much that matters here.
#
# ## 3. A column in which nothing moves
#
# Take the plateau's column from wall to wall, with walls that stand still, and let melt do
# one thing, take up heat. Then the flow solver has nothing to do, and the full driver, with
# its mesh and its time stepping, solves the problem of T16. Start both from the
# temperature the column had ten million years ago and compare where they arrive.

# %%
STILL_MYR = 10.0
save_geotherm("runs/still_start.txt", history.T[np.argmin(np.abs(history.time / MYR - (AGE_MYR - STILL_MYR)))])
still = launch.launch_all(DRIVER, {
    "still, with latent heat": dict(melt_feedbacks=["latent"]),
    "still, without": dict(melt_feedbacks=[]),
}, benchmark="still-column", plateau_geotherm="runs/still_start.txt", crust_km=moho_col,
   heat_production=list(HEAT), time_myr=STILL_MYR, ny=50)

thick, zc = LI.scaled_column(moho_col), CO.cell_centres(100.0, 400)
solver = {}
for name, r in still.items():                 # T16's solver, with the driver's plainer constants
    f, th = r.fields, r.result["thermal"]
    solver[name] = CO.evolve_column(
        np.interp(zc / 1e3, f["depth_km"], f["start_temperature"]), zc, STILL_MYR * MYR / 400, 400,
        conductivity=th["conductivity"], heat_production=CO.layer_values(
            zc, [replace(layer, heat_production=a) for layer, a in zip(thick, th["heat_production"])],
            "heat_production"),
        density=th["density"], cp=th["heat_capacity"], T_top=th["T_top"], T_bottom=th["T_bottom"],
        melt=melt if "with latent" in name else None, pressure=LI.lithostatic_pressure(zc / 1e3, thick),
        melt_mask=zc / 1e3 < moho_col, save_every=400).T[-1]

on, off = still.values()
zd = on.fields["depth_km"]
away = {name: r.fields["temperature"] - np.interp(zd, zc / 1e3, solver[name]) for name, r in still.items()}
held = off.fields["temperature"] - on.fields["temperature"]
warmed = off.fields["temperature"] - off.fields["start_temperature"]

fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.4), sharey=True)
ax[0].plot(celsius(on.fields["start_temperature"]), zd, color="0.6", lw=1.5, label="start")
for name, colour in zip(still, ("C3", "C0")):
    ax[0].plot(celsius(solver[name]), zc / 1e3, colour, lw=1.6, label=name.removeprefix("still, "))
    ax[0].plot(celsius(still[name].fields["temperature"][::5]), zd[::5], "o", color=colour, ms=3.5)
    ax[1].plot(away[name], zd, colour, lw=1.6)
ax[1].plot(-held, zd, "k--", lw=1.2, label="what latent heat does")
for a in ax:
    a.axhline(moho_col, color="0.4", lw=0.8, ls="--")
    a.grid(alpha=0.3)
ax[0].set(xlabel="temperature (°C)", ylabel="depth (km)", xlim=(600, 1200), ylim=(80, 20))
ax[1].set(xlabel="flow model minus column solver (K)")
ax[0].legend(frameon=False, loc=(0.01, 0.19))          # above the Moho
ax[1].legend(frameon=False, loc="lower left")
plotting.letter(ax, [f"after {STILL_MYR:.0f} Myr", "difference"])
plotting.finish(fig)

inside = (zd > 2.0) & (zd < 98.0)
print(f"in {STILL_MYR:.0f} Myr the column warms by up to {warmed.max():.0f} K, "
      f"and latent heat holds it back by up to {held.max():.0f} K")
for name, d in away.items():
    print(f"  {name}: flow model and column solver differ by at most {np.abs(d[inside]).max():.1f} K")
    assert np.abs(d[inside]).max() < 1.0
assert held.max() > 10.0

# %% [markdown]
# Lines are the column solver, circles the flow model, and the horizontal dashes are the
# Moho. The two agree to half a degree, with latent heat and without it. So the lagged heat
# capacity costs nothing that could be seen here. A driver that forgot the latent heat would
# follow the dashed line in (b).
#
# ## 4. Let go
#
# Now the plateau. The driver puts the thick column on the left, the lowland on the right
# and a ramp between them. The plateau stands kilometres above the lowland, and the mesh
# ends at the level of the lowland, so its layers are hung from its own surface, and what
# stands above the mesh is a load (T11). How high it stands is not prescribed. The driver
# looks for the height at which each column floats, melt included, and starts the surface
# there. Nothing would move if rock could not flow sideways.
#
# Five plateaux are let go. They are the same in everything but the two things in question.
# Density and latent heat answer to melt in all of them, viscosity where the name says so.

# %%
CASES = {f"{COLD} °C, no weakening": (COLD, False), f"{COLD} °C, melt weakens": (COLD, True),
         f"{WARM} °C, melt weakens": (WARM, True), f"{HOT} °C, melt weakens": (HOT, True),
         f"{HOT} °C, no weakening": (HOT, False)}
COLOUR = dict(zip(CASES, ("C0", "C0", "C2", "C3", "C3")))
STYLE = {name: "-" if melts else "--" for name, (_, melts) in CASES.items()}

runs = launch.launch_all(DRIVER, {
    name.replace(" °C", ""): dict(moho_c=moho, melt_feedbacks=["density", "latent"] + ["viscosity"] * melts)
    for name, (moho, melts) in CASES.items()
}, mode="static", base="open", width_km=400, nx=NX, ny=NY, crust_km=CRUST_KM,
   heat_production=list(HEAT), melt="ramp", mu_min=MU_MIN, seed_mode="random", seed_amp=0,
   plateau_km=PLATEAU_KM, plateau_ramp_km=RAMP_KM, plateau_factor=FACTOR,
   plateau_geotherm="runs/plateau.txt", time_myr=TIME_MYR, steps=1000,
   dt_max=DT_MAX, dt_first=DT_MAX / 10, dt_growth=1.3, snapshots=1)
runs = {name: runs[name.replace(" °C", "")] for name in CASES}
assert all(r.result["failure"] is None and r.result["steps_not_converged"] == 0 for r in runs.values())
x, z = runs[f"{COLD} °C, melt weakens"].fields["x_km"], runs[f"{COLD} °C, melt weakens"].fields["depth_km"]


# %%
def interfaces(fig, i):
    """The base of the upper crust and the Moho on panel i, now and (dotted) at the start."""
    f = list(runs.values())[i].fields
    for key in ("upper_km", "moho_km"):
        fig.plot(x=x, y=f["start_" + key], pen="0.8p,white,1_2:0")
        fig.plot(x=x, y=f[key], pen="1p,white")


fig = plotting.field_stack(
    [np.log10(r.fields["viscosity"]) for r in runs.values()], x, z,
    stamps=[f"{letter}  {name}" for letter, name in zip("abcde", runs)],
    kind="viscosity", series=[19, 25, 0.1], each=interfaces,
    label="log@-10@- viscosity", unit="Pa s", width_cm=16.0)
fig.show()

# %% [markdown]
# Viscosity after four million years; the temperature in the name of each model is that at
# the Moho of its lowland. White lines are the base of the upper crust and the Moho, dotted
# where they were at the start. In front of the cold lowland they have hardly moved. In
# front of the hot one a tongue of lower crust has come out of the plateau, has lifted the
# upper crust of the lowland and pushed its mantle down.

# %%
def crossing(at, height, level):
    """Where a surface that falls from left to right first drops below `level`."""
    i = int(np.argmax(np.asarray(height) < level))
    return at[i - 1] + (at[i] - at[i - 1]) * (height[i - 1] - level) / (height[i - 1] - height[i])


def margin(at, height):
    """Distance over which a surface comes down from 3/4 to 1/4 of the way to its lowest point."""
    foot, rise = height.min(), np.ptp(height)
    return crossing(at, height, foot + 0.25 * rise) - crossing(at, height, foot + 0.75 * rise)


fig, ax = plt.subplots(2, 1, figsize=(6.7, 4.2), sharex=True)
start = runs[f"{HOT} °C, melt weakens"].fields
h_start = float(start["start_topography_km"][0])
for a, key in zip(ax, ("topography_km", "moho_km")):
    a.plot(x, start["start_" + key], "k:", lw=1.2, label="start")
    for name, r in runs.items():
        a.plot(x, r.fields[key], COLOUR[name], ls=STYLE[name], lw=1.6, label=name)
    a.grid(alpha=0.3)
ax[0].set(ylabel="surface (km)", ylim=(-0.5, 7.5))
ax[1].set(xlabel="distance (km)", ylabel="depth of the Moho (km)", xlim=(0, 400), ylim=(68, 30))
ax[0].legend(frameon=False, loc="upper right")
plotting.letter(ax)
plotting.finish(fig)

print(f"the plateau starts {h_start:.1f} km high, with a margin "
      f"{margin(x, start['start_topography_km']):.0f} km wide\n")
print(f"{'':>22} {'fastest flow (cm/yr)':^24} {f'after {TIME_MYR:.0f} Myr':^44}")
print(f"{'lowland':>22} {'first step':>11} {'at the end':>11}  {'height':>8} {'margin':>9} "
      f"{'front of the root':>18}")
width, front = {}, {}
for name, r in runs.items():
    f, s = r.fields, r.steps
    width[name] = margin(x, f["topography_km"])
    front[name] = crossing(x, f["moho_km"], 45.0) - crossing(x, f["start_moho_km"], 45.0)
    print(f"{name:>22} {s[0]['u_max_cm_yr']:11.1f} {s[-1]['u_max_cm_yr']:11.2f}  "
          f"{np.interp(25, x, f['topography_km']):5.1f} km {width[name]:6.0f} km {front[name]:+14.0f} km")
    crust = [np.trapezoid(f[pre + "moho_km"] + f[pre + "topography_km"], x) for pre in ("start_", "")]
    assert abs(crust[1] / crust[0] - 1) < 0.01                      # the box is closed
    assert abs(np.trapezoid(f["topography_km"] - f["isostatic_km"], x) / 400) < 0.02     # and afloat
assert max(width[n] for n in width if n.startswith("600")) < 25
assert min(width[n] for n in width if n.startswith("800")) > 50
assert front[f"{HOT} °C, melt weakens"] > front[f"{HOT} °C, no weakening"] + 20

# %% [markdown]
# The margin is measured between the points where the surface has come down by a quarter and
# by three quarters of its height, and the front of the root where the Moho passes 45 km.
#
# In four million years the plateau in front of the cold lowland loses some two hundred
# metres, and its edge stays as steep as it was, with weakening by melt and without. In
# front of the hot lowland it sinks by about two kilometres, its root comes out by a hundred
# and its margin is nearly five times as wide. **What stands around the plateau decides, and
# not how weak the plateau is.** Melt has its say only where there is a way out: it brings the
# front of the root some thirty kilometres farther.
#
# The change from one to the other is not gradual either. At 700 °C the root has moved out
# by less than twenty kilometres and the margin is still steep.
#
# The speeds of the first step belong to a dam that breaks. In nature nothing holds a plateau
# in place for fifty million years and then lets go. After a few hundred thousand years the
# flow is down to centimetres a year, and what comes then can be compared with nature. At
# the end the fastest rock in the hot plateau with melt moves at about 1 cm/yr. Rey et
# al. (2010) put the limit for a channel that flows out of a growing plateau at 1 cm/yr, for
# much the same reason: the crust in front is cold.
#
# ## 5. Is it a channel?
#
# In a layer that is much longer than it is thick, nearly all of the motion is along the
# layer, and of the balance of forces only
#
# $$\frac{\partial}{\partial z}\!\left(\eta\,\frac{\partial u}{\partial z}\right)
#   = \frac{\partial p}{\partial x}$$
#
# is left. That is lubrication theory, and T16's channel rests on it. The model does not
# know about it: it solves the full equations. But it has a viscosity and a pressure gradient
# at every depth, so the equation can be integrated down through its lower crust, between
# the velocity at the top and the velocity at the Moho, and laid over what the model does in
# between.

# %%
def running(f, s):
    """The integral of f ds from the first point to every other."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))])


def through_the_crust(f, x_km, rate_cm_yr):
    """Depth (km) and velocity (cm/yr) from upper crust to Moho: the model's, and lubrication theory's."""
    i = int(np.argmin(np.abs(x - x_km)))
    rows = np.where((z >= f["upper_km"][i]) & (z <= f["moho_km"][i]))[0]
    zz, eta, u = z[rows] * 1e3, f["viscosity"][rows, i], f["vx"][rows, i] * rate_cm_yr * 1e-2 / YEAR
    slope = (f["pressure"][rows, i + 6] - f["pressure"][rows, i - 6]) / ((x[i + 6] - x[i - 6]) * 1e3)
    driven, sheared = running(running(slope, zz) / eta, zz), running(1.0 / eta, zz)
    theory = u[0] + driven + ((u[-1] - u[0]) - driven[-1]) / sheared[-1] * sheared
    return zz / 1e3, u * YEAR * 100, theory * YEAR * 100


SECTION_KM = 100.0
fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.2), sharey=True)
print(f"{SECTION_KM:.0f} km from the wall, after {TIME_MYR:.0f} Myr (cm/yr)")
print(f"{'':>22} {'top':>6} {'Moho':>6} {'fastest':>8} {'bow, model':>11} {'bow, theory':>12}")
bow = {}
for a, name in zip(ax, (f"{HOT} °C, no weakening", f"{HOT} °C, melt weakens")):
    zz, u, theory = through_the_crust(runs[name].fields, SECTION_KM, runs[name].result["rate_cm_yr"])
    a.plot(theory, zz, COLOUR[name], lw=1.8, label="lubrication theory")
    a.plot(u, zz, "ko", ms=3.5, label="the model")
    a.set(xlabel="velocity towards the lowland (cm/yr)", xlim=(0, None))
    a.locator_params(axis="x", nbins=5)
    a.grid(alpha=0.3)
    line = np.interp(zz, zz[[0, -1]], u[[0, -1]])
    bow[name] = (u - line).max(), (theory - line).max()
    print(f"{name:>22} {u[0]:6.2f} {u[-1]:6.2f} {u.max():8.2f} {bow[name][0]:11.2f} {bow[name][1]:12.2f}")
ax[0].set(ylabel="depth (km)", ylim=(56, 26))
ax[0].legend(frameon=False, loc="lower left")
plotting.letter(ax, ["no weakening", "melt weakens"])
plotting.finish(fig)
assert bow[f"{HOT} °C, melt weakens"][0] > 5 * bow[f"{HOT} °C, no weakening"][0]
assert 0.5 < bow[f"{HOT} °C, melt weakens"][1] / bow[f"{HOT} °C, melt weakens"][0] < 1.5

# %% [markdown]
# With the weakening (b) the lower crust is a channel. It outruns the rock above it and
# the mantle below it, and lubrication theory gives the shape of the profile and most of
# its bow. Without the weakening (a) there is no bow. The velocity grows all the way down
# to the Moho: this lower crust has a roof and no floor, because the mantle under it is as
# weak as it is, and the two flow out together. That is a second thing that melt does, and
# it is more than a matter of speed. A channel carries crust only. A plateau without one
# takes its mantle along.
#
# Even the channel's floor is not at rest. A plateau that has lost its root stands on
# asthenosphere.
#
# ## 6. An estimate, and what it rests on
#
# T16 turned what a channel lets through into a law for the topography, which spreads like
# heat with the diffusivity $\kappa = \rho_c\,g\,C\,(\rho_m - \rho_c)/\rho_m$. Solve that for
# the plateau of this notebook, in a box with the same walls, in two ways. In the first the
# channel under the plateau goes on under the lowland for ever, as in T16. In the second
# every column gets the channel that its own temperature gives it at the start.

# %%
def spread(height, kappa, myr, steps=400):
    """Diffuse a surface (km) between two closed walls, implicitly; kappa (m2/s) varies along x."""
    dx, dt = (x[1] - x[0]) * 1e3, myr * MYR / steps
    between = 2 * kappa[1:] * kappa[:-1] / (kappa[1:] + kappa[:-1]) * dt / dx**2
    A = np.diag(1.0 + np.r_[between, 0] + np.r_[0, between]) - np.diag(between, 1) - np.diag(between, -1)
    h = height.copy()
    for _ in range(steps):
        h = np.linalg.solve(A, h)
    return h


def diffusivity(f, i):
    """kappa (m2/s) of column i as it was at the start, weakened by its melt."""
    crust = z < f["start_moho_km"][i]
    eta = crust_viscosity(z[crust], f["start_temperature"][crust, i], f["start_topography_km"][i],
                          f["start_upper_km"][i], melts=True)
    rho_c, rho_m = 0.5 * (upper.density + lower.density), mantle.density
    return rho_c * G * (rho_m - rho_c) / rho_m * CO.channel(z[crust] * 1e3, eta)


fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.6), sharey=True)
print(f"{'lowland':>22} {'diffusivity (m2/s)':^24} {f'height of the plateau after {TIME_MYR:g} Myr (km)':>42}")
print(f"{'':>22} {'plateau':>11} {'lowland':>11}  {'model':>9} {'it goes on':>13} {'it ends':>10}")
law = {}
for a, name in zip(ax, (f"{COLD} °C, melt weakens", f"{HOT} °C, melt weakens")):
    f = runs[name].fields
    kappa = np.array([diffusivity(f, i) for i in range(x.size)])
    law[name] = [spread(f["start_topography_km"], k, TIME_MYR) for k in (np.full(x.size, kappa[8]), kappa)]
    a.plot(x, f["start_topography_km"], "k:", lw=1.2, label="start")
    a.plot(x, f["topography_km"], "k-", lw=2, label="the model")
    a.plot(x, law[name][0], "C1--", lw=1.6, label="law, the channel goes on")
    a.plot(x, law[name][1], "C4-", lw=1.6, label="law, every column its own")
    a.set(xlabel="distance (km)", xlim=(0, 400), ylim=(-0.5, 9.8))
    a.grid(alpha=0.3)
    heights = [np.interp(25, x, h) for h in (f["topography_km"], *law[name])]
    print(f"{name:>22} {kappa[8]:11.1e} {kappa[-8]:11.1e}  {heights[0]:9.1f} {heights[1]:13.1f} {heights[2]:10.1f}")
ax[0].set(ylabel="surface (km)")
ax[1].legend(frameon=False, loc="upper right")
plotting.letter(ax, [f"lowland with its Moho at {COLD} °C", f"lowland with its Moho at {HOT} °C"])
plotting.finish(fig)
far = {name: [np.sqrt(np.mean((h - runs[name].fields["topography_km"]) ** 2)) for h in law[name]] for name in law}
print("\naway from the model (km, root mean square): " + "; ".join(
    f"{name} {a:.1f} and {b:.1f}" for name, (a, b) in far.items()))
assert far[f"{COLD} °C, melt weakens"][1] < 0.3 * far[f"{COLD} °C, melt weakens"][0]

# %% [markdown]
# A channel that goes on for ever would drain the plateau in front of either lowland and
# leave a gentle ramp from wall to wall. Neither model does that. The cold one keeps close to
# the second law, in which the crust of the lowland, thousands of times harder to push rock
# through, stops the flow at the edge. The law of T16 is sound. What it rests on, a channel
# that goes on, is missing under a cold lowland.
#
# The hot plateau lies between the two. Its lowland offers no ready-made channel either, and
# yet its margin spreads far beyond what the second law allows. The flow makes its own
# channel: it carries thick, hot crust out with it, and what was lowland becomes plateau.
# That works as long as the rock in front can be pushed aside. At 800 °C it can.
#
# Beaumont et al. (2004) ran into the same limit. When they made their channel five times
# less viscous it did not flow five times as fast, because the cold crust between plateau
# and foreland held it back.
#
# ## 7. The two margins of eastern Tibet
#
# Eastern Tibet comes down to the lowlands in two ways. Clark & Royden (2000) read a strong
# lower crust under its steep margins, and under the gentle ones a crust a thousand times
# less viscous. Its relief is public (ETOPO1; NOAA National Geophysical Data Center, 2009), and
# `pygmt.grdtrack` cuts profiles across any line, so the margins can be measured just as the
# models were. The grid has a point every ten arc-minutes, or 18 km (Uieda, 2022).

# %%
relief = xr.open_dataset("../tools/eastern_tibet.nc")["relief"].astype(float) / 1e3
LINES = {"Longmen Shan": ([[102.6, 30.0], [104.8, 32.3]], 900),      # along the margin; length of
         "southeast": ([[98.6, 25.6], [101.8, 27.0]], 1500)}         # the profiles across it, km


def across(ends, length_km):
    """Profiles across a line, one every 25 km: where they run, and their mean height (km)."""
    lon, lat, d, _, height = pygmt.grdtrack(
        grid=relief, points=np.array(ends), crossprofile=f"{length_km}k/10k/25k", output_type="numpy").T
    d = 10.0 * np.round(d / 10.0)
    at = np.unique(d)
    return lon, lat, at, np.array([height[d == there].mean() for there in at])


tibet = {name: across(*line) for name, line in LINES.items()}
surfaces = {name: (at, height) for name, (_, _, at, height) in tibet.items()}
surfaces |= {f"model {name[:6]}": (x, runs[name].fields["topography_km"])
             for name in (f"{COLD} °C, melt weakens", f"{HOT} °C, melt weakens")}

fig = pygmt.Figure()
with pygmt.config(FONT_ANNOT_PRIMARY="8p", FONT_LABEL="9p", MAP_FRAME_TYPE="plain",
                  MAP_FRAME_PEN="1p", MAP_TICK_LENGTH_PRIMARY="3p", MAP_GRID_PEN_PRIMARY="0.25p,gray80"):
    pygmt.makecpt(cmap="SCM/oleron", series=[-6, 6, 0.1])
    fig.grdimage(relief, region=[88, 111, 18.5, 37], projection="M7.3c", frame=["WSne", "xa5f1", "ya5f1"])
    for name, (ends, _) in LINES.items():
        fig.plot(x=tibet[name][0], y=tibet[name][1], style="p0.6p", fill="black")
        for pen in ("2.5p,white", "1.5p,red3"):
            fig.plot(data=np.array(ends), pen=pen)
    fig.text(x=[92.5, 107.0, 101.3], y=[33.5, 30.2, 22.7], text=["Tibet", "Sichuan Basin", "Yunnan"],
             font="8p,Helvetica-Bold", fill="white@35")
    fig.text(position="TL", text="a", font="11p,Helvetica-Bold", offset="0.15c/-0.15c", fill="white@35")
    with pygmt.config(**plotting.bar_fonts(5.4)):
        fig.colorbar(position="JBC+w5.4c/0.25c+h+o0c/0.9c", frame="xa2f1+lheight (km)", truncate=[0, 6])
    fig.shift_origin(xshift="8.9c")
    fig.basemap(region=[-620, 720, -0.6, 7.4], projection="X7.4c/6.65c",
                frame=["WSne", "xa200f100g200+ldistance from half height (km)", "ya1g1+lheight (km)"])
    for (name, (at, height)), pen in zip(surfaces.items(), ("1.6p,black", "1.6p,black,4_2:0", "1.6p,royalblue", "1.6p,red3")):
        half = crossing(at, height, height.min() + 0.5 * np.ptp(height))
        fig.plot(x=at - half, y=height, pen=pen, label=name)
    fig.text(position="TL", text="b", font="11p,Helvetica-Bold", offset="0.15c/-0.15c")
    fig.legend(position="JTR+jTR+o0.15c", box="+gwhite")
fig.show()

print("width of the margin, from 3/4 to 1/4 of its height")
for name, (at, height) in surfaces.items():
    print(f"  {name:<14} {margin(at, height):4.0f} km")
southeast = margin(*surfaces["southeast"])
ready = (southeast * 1e3 / 1.908) ** 2 / kappa[8] / MYR          # a step that spreads: 1.908 sqrt(kappa t)
print(f"with the channel of the plateau everywhere, a margin like that of the southeast takes {ready:.0f} Myr")
assert margin(*surfaces["Longmen Shan"]) < 100 < 400 < southeast

# %% [markdown]
# (a) The relief, the lines along the two margins in red and the profiles across them as
# dots. (b) The mean of the profiles, and the two models with melt, all shifted so that they
# pass half their height at zero.
#
# The Longmen Shan comes down within about 60 km. It faces the Sichuan Basin. The Moho is at
# 1000 to 1200 °C under the plateau there and at 600 to 700 °C under the basin (Huang et
# al., 2023), like the two sides of the cold model. The model says that such a front can last:
# a hot plateau, molten at depth, stands behind it for as long as the lowland is cold. The
# edge of the model is steeper still. It has neither faults nor rivers, and the mean of
# fourteen profiles from a grid of 18 km makes the real edge look gentler than it is.
#
# The southeast takes more than 500 km. There the plateau descends towards the western part
# of the South China block, whose lithosphere is weak (Deng & Tesauro, 2016). The hot model goes the
# right way, but its margin is five times too short, and it grows more and more slowly. With
# the channel of the plateau everywhere, the first law of section 6, a few million years
# would be enough. So a channel can account for the southeast *if* the crust there was hot and
# weak before the plateau arrived. Clark & Royden (2000) assumed that it was. Rey et al. (2010)
# come to the same condition and doubt that it was met: from the height of Tibet and the pace
# of its rise they put the Moho at 500 to 600 °C before the crust was thickened. Penney &
# Copley (2021) do without a channel of low viscosity and get steep and gentle margins from
# differences in strength alone.
#
# Time does not settle it either. The gorges of the southeast have been cut since 9 to 13
# million years ago, which has been read as the time when it rose (Clark et al., 2005). Stable
# isotopes say that it has been high since the Paleogene (Hoke et al., 2014).
#
# ## What this leaves out
#
# * **Plates that push.** A real plateau is fed on one side while it loses crust on the
#   other.
# * **Melt that moves.** Melt stays in the rock it came from. In nature it collects and
#   rises, and takes its heat along.
# * **Erosion.** Where rock is taken off the front of a plateau, a channel can come to the
#   surface (Beaumont et al., 2004).
# * **The third dimension.** Crust that cannot get past the Sichuan Basin can go around it.
#
# ## Extend this
#
# * Let the plateau be younger (`AGE_MYR = 40`), with less melt in it. How much of the
#   difference between the two hot models is left?
# * Raise the lower limit on viscosity, `MU_MIN = 1e20`. Which of the five models change, and
#   which do not notice?
# * Halve `DT_MAX`, or take 128 by 32 cells, in the hot model with melt. How far does the
#   front move? What does that say about the numbers of section 4?
# * Pull at the plateau in front of the cold lowland (`mode="extension"`). Does it find
#   another way to sink?
# * Give the hot model a larger plateau, a larger box and more time (`plateau_km=350`,
#   `width_km=800`, `nx=192`, `time_myr=12`, about 25 minutes). How long is its margin now,
#   and how fast does the flow still go?
#
# **Next:** T20 leaves out heat and viscosity altogether. A mountain front is a wedge that is
# pushed over its base, and friction alone decides what it looks like.
#
# ## References
#
# Beaumont, C., Jamieson, R. A., Nguyen, M. H., & Medvedev, S. (2004). Crustal channel
# flows: 1. Numerical models with applications to the tectonics of the Himalayan-Tibetan
# orogen. *Journal of Geophysical Research*, 109, B06406.
# https://doi.org/10.1029/2003JB002809
#
# Clark, M. K., & Royden, L. H. (2000). Topographic ooze: Building the eastern margin of
# Tibet by lower crustal flow. *Geology*, 28(8), 703–706.
# https://doi.org/10.1130/0091-7613(2000)28%3C703:TOBTEM%3E2.0.CO;2
#
# Clark, M. K., House, M. A., Royden, L. H., Whipple, K. X., Burchfiel, B. C., Zhang, X., &
# Tang, W. (2005). Late Cenozoic uplift of southeastern Tibet. *Geology*, 33(6), 525–528.
# https://doi.org/10.1130/G21265.1
#
# Deng, Y., & Tesauro, M. (2016). Lithospheric strength variations in Mainland China:
# Tectonic implications. *Tectonics*, 35(10), 2313–2333.
# https://doi.org/10.1002/2016TC004272
#
# Hoke, G. D., Liu-Zeng, J., Hren, M. T., Wissink, G. K., & Garzione, C. N. (2014). Stable
# isotopes reveal high southeast Tibetan Plateau margin since the Paleogene. *Earth and
# Planetary Science Letters*, 394, 270–278. https://doi.org/10.1016/j.epsl.2014.03.007
#
# Huang, S., Rao, S., Hu, S., Zhang, C., Lu, J., Zhang, Q., & Gao, T. (2023). Terrestrial
# heat flow measurement and numerical simulation of lithospheric thermal structure in
# western Sichuan, China. *Geoenergy Science and Engineering*, 228, 212009.
# https://doi.org/10.1016/j.geoen.2023.212009
#
# NOAA National Geophysical Data Center (2009). *ETOPO1 1 arc-minute global relief model* [Data
# set]. https://doi.org/10.7289/V5C8276M
#
# Penney, C., & Copley, A. (2021). Lateral variations in lower crustal strength control the
# temporal evolution of mountain ranges: Examples from south-east Tibet. *Geochemistry,
# Geophysics, Geosystems*, 22(2), e2020GC009092. https://doi.org/10.1029/2020GC009092
#
# Rey, P. F., Teyssier, C., & Whitney, D. L. (2010). Limit of channel flow in orogenic
# plateaux. *Lithosphere*, 2(5), 328–332. https://doi.org/10.1130/L114.1
#
# Uieda, L. (2022). *Fatiando a Terra data: Earth – topography grid at 10 arc-minute
# resolution* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.5882203
