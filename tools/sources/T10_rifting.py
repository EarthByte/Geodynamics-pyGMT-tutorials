# %% [markdown]
# # T10 — A rift that makes itself: strain weakening and what it needs
#
# **Part 3, the lithosphere.**
#
# The shear bands of T09 were snapshots. One solution for the flow, and nothing
# that happened in a band could make a difference to the band. In rock it does.
# A fault zone that has slipped is full of broken grains and clay and is weaker
# than the rock beside it, so the next increment of deformation goes there too:
#
# $$\text{yielding} \;\rightarrow\; \text{plastic strain} \;\rightarrow\;
#   \text{weaker rock} \;\rightarrow\; \text{more yielding}$$
#
# This notebook stretches a layered lithosphere for four million years with that
# loop closed, and once with it cut. Then it asks the two questions that decide
# whether the result is worth anything: is it a property of the model or of its
# mesh, and for how long does the set-up stay meaningful?
#
# ## Learning objectives
#
# 1. Read a strength envelope: which layers break, which flow, and what that
#    means for the way a lithosphere can stretch.
# 2. Assemble a model that evolves: advected materials, accumulated strain, and
#    a strength that depends on it.
# 3. Show with a control experiment what causes localisation.
# 4. Say what sets the width of a shear zone in a visco-plastic model, and choose
#    the regularisation and the mesh to go with each other.
# 5. Work out from the boundary conditions how long a model may run.
#
# ## Prerequisites and runtime
#
# * T09.
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 4 minutes** on two cores, for eight model runs, side by side where
#   the machine has the cores.

# %%
# === USER CONFIGURATION ===
NX, NY = 64, 32           # cells across and down a box of 200 km by 100 km
CRUST_KM = 35.0           # half upper, half lower crust
SEED_KM = 10.0            # half-width of the weak patch in the crust
DT = 4e-3                 # longest timestep, in units of H/U0 = 40 Myr
STEPS, SHOW = 25, 10      # length of the main runs; the step the figures show
STUDY = 5                 # length of the runs that compare meshes

# %%
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import launch, lithosphere as LI, plotting

DRIVER = os.path.join("..", "tools", "gadopt_rift_case.py")
MODEL = dict(nx=NX, ny=NY, crust_km=CRUST_KM, seed_km=SEED_KM, dt_max=DT)
RATE_CM_YR = 0.25         # each wall moves outwards at this speed
YEAR = 86400 * 365.25

# %% [markdown]
# ## 1. What the lithosphere is made of
#
# Three layers, 100 km in all: 17.5 km of upper crust with the creep strength of
# wet quartzite (Gleason & Tullis, 1995), 17.5 km of lower crust (wet anorthite,
# Rybacki et al., 2006) and mantle lithosphere (dry olivine, Hirth & Kohlstedt,
# 2003). `geodynkit.lithosphere` holds their flow laws, derived there
# from the laboratory constants, and the friction, cohesion and weakening that go
# with them, after Naliboff & Buiter (2015).
#
# The base of the column is held at the temperature of the mantle adiabat,
# 1340 °C, and the surface heat flow follows from that. Before running anything,
# look at the **strength envelope**: how much differential stress each depth can
# carry when the column is stretched at the rate of the model. (Squeezed, the same
# column is stronger where it breaks. T13 comes to that.)

# %%
column = LI.scaled_column(CRUST_KM)
heat_flow = LI.heat_flow_for_base_temperature(1613.0, column)
rate = 2 * RATE_CM_YR * 1e-2 / YEAR / 200e3              # 5 mm/yr over 200 km
env = LI.strength_envelope(np.linspace(0.0, 100.0, 1001), strain_rate=rate,
                           column=column, mode="extension", surface_heat_flow=heat_flow)
z, creeps = env["depth_km"], env["ductile_MPa"] < env["brittle_MPa"]

print(f"surface heat flow {1e3 * heat_flow:.1f} mW/m2, Moho at "
      f"{np.interp(CRUST_KM, z, env['temperature']) - 273.15:.0f} °C, mean strain rate {rate:.1e} 1/s\n")
print(f"{'':>20} {'depth (km)':>13} {'breaks down to':>15} {'strength at its base':>21}")
top, flow_starts, base_strength = 0.0, {}, {}
for layer in column:
    here = (z >= top) & (z < top + layer.thickness_km - 1e-9)
    flow_starts[layer.name] = z[here & creeps][0] if (here & creeps).any() else np.nan
    base_strength[layer.name] = env["strength_MPa"][here][-1]
    print(f"{layer.name:>20} {top:6.1f}-{top + layer.thickness_km:5.1f} "
          f"{flow_starts[layer.name]:12.1f} km {base_strength[layer.name]:17.0f} MPa")
    top += layer.thickness_km

assert flow_starts["upper crust"] < CRUST_KM / 2          # quartzite flows at its base
assert CRUST_KM / 2 < flow_starts["lower crust"] < CRUST_KM

# %%
fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.7), sharey=True)
ax[0].plot(env["temperature"] - 273.15, z, "k-")
ax[0].set(xlabel="temperature (°C)", ylabel="depth (km)", xlim=(0, 1400))
ax[1].plot(env["brittle_MPa"], z, "C3--", lw=1, label="breaking")
ax[1].plot(env["ductile_MPa"], z, "C0--", lw=1, label="creep")
ax[1].plot(env["strength_MPa"], z, "k-", lw=2, label="the weaker of the two")
ax[1].set(xlabel="differential stress (MPa)", xlim=(0, 1200))
ax[1].legend(frameon=False, loc="lower right")
for a in ax:
    a.set_ylim(100, 0)
    a.grid(alpha=0.3)
    for depth in (CRUST_KM / 2, CRUST_KM):
        a.axhline(depth, color="0.6", lw=0.8)
plotting.letter(ax, ["geotherm", "strength"])
plotting.finish(fig)

# %% [markdown]
# Near the surface strength rises with depth, because friction does. It stops
# rising where creep becomes the easier way to deform, and from there it falls
# steeply with temperature. That crossing is a **brittle–ductile transition**, and
# this column has three of them, one in each layer. Between the strong parts lie
# two weaker ones, at the base of the upper crust and at the base of the lower
# crust, and the hotter the crust, the weaker they are. T12 makes an experiment of
# that. [`course/explore.ipynb`](../course/explore.ipynb) has this figure with sliders.
#
# ## 2. One timestep
#
# The driver `tools/gadopt_rift_case.py` does four things in each step.
#
# **It finds the flow.** The walls move outwards at 2.5 mm/yr each. The
# viscosity is the smaller of the creep viscosity and the plastic viscosity
# $\sigma_y / 2\dot\varepsilon_{II}$ of T09. Both depend on the flow, so the
# solution is iterated; section 5 looks at how.
#
# **It moves the layers.** Two **level sets** mark the base of the upper crust and
# the Moho. Each holds the volume fraction $\psi$ of the rock above its interface:
# 1 above, 0 below, and a smooth step over one cell in between. Moving $\psi$
# with the flow moves the interface, and a *reinitialisation* after every step
# restores the shape of the step.
#
# **It adds up the plastic strain** where rock yields, and carries it along:
#
# $$\frac{\partial \varepsilon_p}{\partial t} + \mathbf{u}\cdot\nabla\varepsilon_p
#   = \dot\varepsilon_{II}\,\big[\text{yielding}\big]$$
#
# Without the second term a fault would stay where it formed while the rock that
# broke moved away from it.
#
# **It weakens the rock.** Friction and cohesion fall linearly to a quarter of
# their values as $\varepsilon_p$ goes from 0.5 to 1.5. This is the arrow that
# closes the loop, and the only one of the four that can be left out without
# breaking the model, which makes for a good control experiment.
#
# To give the rift a place to start, a patch 20 km wide in the middle of the
# crust begins with a random plastic strain between 0.5 and 1.5. The random field
# varies over 5 km and is the same on every mesh.
#
# ## 3. Is it the loop that makes the rift?
#
# Run the model as described, and again with weakening switched off
# (`weakest=1`: rock keeps all of its strength). The other six runs belong to
# sections 4 and 5 and go along at the same time.

# %%
runs = launch.launch_all(DRIVER, {
    "weakening": dict(steps=STEPS, keep=[1, STUDY, SHOW]),
    "no weakening": dict(steps=STEPS, weakest=1, keep=[SHOW]),
    "3e21, 32 cells": dict(steps=STUDY, nx=32, ny=16),
    "3e21, 96 cells": dict(steps=STUDY, nx=96, ny=48),
    "1e21, 32 cells": dict(steps=STUDY, nx=32, ny=16, damper=1e21),
    "1e21, 64 cells": dict(steps=STUDY, damper=1e21),
    "1e21, 96 cells": dict(steps=STUDY, nx=96, ny=48, damper=1e21),
    "plain iteration": dict(steps=SHOW, memory=0, max_iters=100),
}, **MODEL)
rift, control = runs["weakening"], runs["no weakening"]
assert all(r.result["failure"] is None for r in runs.values())

print(f"{'time (Myr)':>11} {'width that takes up half of the stretching (km)':>50}")
print(f"{'':>11} {'with weakening':>25} {'without':>24}")
for a, b in list(zip(rift.steps, control.steps))[:SHOW:3]:
    print(f"{a['time_myr']:11.2f} {a['half_width_km']:25.1f} {b['half_width_km']:24.1f}")

assert all(s["half_width_km"] > 99.0 for s in control.steps)
assert all(s["half_width_km"] < 30.0 for s in rift.steps[:SHOW])
assert rift.steps[SHOW - 1]["half_width_km"] < rift.steps[0]["half_width_km"] - 2.0

# %% [markdown]
# The number in the table sums up a rift in one length. Take the horizontal
# velocity along the surface, collect the fastest-stretching pieces first, and
# ask how many kilometres it takes until they account for half of the stretching.
# Even stretching needs half of the 200 km.
#
# **Without weakening the lithosphere stretches evenly, from the first step to the
# last.** The patch in the middle carries the same random strain as before, but
# strain that has no consequence is no seed. With weakening, half of the
# stretching goes into a zone some 25 km wide from the start, and the zone narrows
# as it works.

# %%
states = [(control.states[SHOW], f"a  no weakening, {control.steps[SHOW - 1]['time_myr']:.1f} Myr"),
          (rift.states[1], f"b  weakening, {rift.steps[0]['time_myr']:.2f} Myr"),
          (rift.states[SHOW], f"c  weakening, {rift.steps[SHOW - 1]['time_myr']:.1f} Myr")]


def interfaces(fig, i):
    """Draw the base of the upper crust and the Moho on panel i."""
    s = states[i][0]
    for key in ("upper_km", "moho_km"):
        fig.plot(x=s["x_km"], y=s[key], pen="0.8p,white")


fig = plotting.field_stack(
    [np.log10(s["strain_rate"]) for s, _ in states],
    rift.fields["x_km"], rift.fields["depth_km"], stamps=[t for _, t in states],
    kind="strain_rate", series=[-16.5, -14, 0.05], each=interfaces,
    label="log@-10@- strain rate", unit="1/s", width_cm=15.0)
fig.show()


def lower_crust(s, x_km):
    """Thickness of the lower crust at x, in km."""
    return np.interp(x_km, s["x_km"], s["moho_km"] - s["upper_km"])


for (s, stamp) in states:
    print(f"{stamp[3:]:>22}: lower crust {lower_crust(s, 100.0):4.1f} km thick on the axis, "
          f"{lower_crust(s, 20.0):4.1f} km at x = 20 km")
assert lower_crust(rift.states[SHOW], 100.0) < 0.8 * lower_crust(rift.states[SHOW], 20.0)
assert abs(lower_crust(control.states[SHOW], 100.0) - lower_crust(control.states[SHOW], 20.0)) < 0.1

# %% [markdown]
# White lines are the base of the upper crust and the Moho. In (a) every part of
# the box deforms at the same rate and the layers thin evenly. In (c) two shear
# zones dip towards each other through the crust, cross in the lower crust and go
# on through the mantle as two broad bands. Where they cross, the lower crust is
# being pulled into a neck.

# %%
s = rift.states[SHOW]
fig = plotting.field_panel(
    np.log10(s["viscosity"]), s["x_km"], s["depth_km"], kind="viscosity",
    label="log@-10@- viscosity", unit="Pa s", vx=s["vx"], vz=s["vz"], every=20,
    width_cm=15.0)
fig.show()

# %% [markdown]
# The viscosity shows the loop from the inside. Rock in the shear zones is one to
# two orders of magnitude weaker than the blocks on either side, which hardly
# deform and are carried along. The arrows are the velocity. The blocks move apart
# and down, and rock comes in through the top to replace what leaves, a point
# section 6 returns to.
#
# ## 4. The model or the mesh?
#
# A plastic material that weakens has no reason to stop localising. In the
# equations a shear zone would shrink to a line, and on a mesh it shrinks until it
# is one cell wide. Refine the mesh and the rift gets narrower, for no reason that
# has anything to do with rock.
#
# The remedy is a viscosity in parallel with the plastic element, a **damper**
# (Duretz et al., 2019). A zone of width $w$ across which the velocity changes by
# $\Delta V$ then carries an extra stress $\eta_d \Delta V / w$. The narrower the
# zone, the more it resists, until that makes up for the strength
# $\Delta\sigma$ it has lost by weakening:
#
# $$w \approx \frac{\eta_d\,\Delta V}{\Delta\sigma}$$
#
# With $\Delta V$ = 2.5 mm/yr and $\Delta\sigma$ = 25 MPa, about what rock loses
# three kilometres down, that gives a length to compare with the cells:

# %%
dV, dsigma = RATE_CM_YR * 1e-2 / YEAR, 25e6
print("cells of " + ", ".join(f"{200 / n:.1f} km ({n} across)" for n in (32, 64, 96)))
for damper in (1e21, 3e21):
    print(f"damper {damper:.0e} Pa s: shear zones about "
          f"{damper * dV / dsigma / 1e3:.0f} km wide")

study = {(d, n): runs.get(f"{d}, {n} cells", rift) for d in ("1e21", "3e21") for n in (32, 64, 96)}


def state(run):
    """The fields after STUDY steps, wherever that run keeps them."""
    return run.states.get(STUDY, run.fields)


def stretching(s):
    """Rate of stretching along the surface, relative to the mean."""
    x, v = s["x_km"], s["vx"][0]
    return x, np.gradient(v, x) / ((v[-1] - v[0]) / (x[-1] - x[0]))


print(f"\nafter {rift.steps[STUDY - 1]['time_myr']:.1f} Myr")
print(f"{'damper':>8} {'cells':>6} {'half of the stretching in':>26} {'fastest stretching / mean':>26}")
width = {}
for (d, n), r in study.items():
    width[d, n] = r.steps[STUDY - 1]["half_width_km"]
    print(f"{d:>8} {n:6d} {width[d, n]:23.1f} km {stretching(state(r))[1].max():26.1f}")

assert abs(width["3e21", 96] / width["3e21", 64] - 1.0) < 0.03
assert width["1e21", 96] < 0.97 * width["1e21", 64] < 0.97 * width["1e21", 32]
assert width["3e21", 96] > 1.4 * width["1e21", 96]

# %%
fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.5), sharey=True)
for a, d in zip(ax, ("1e21", "3e21")):
    for n, colour in zip((32, 64, 96), ("0.7", "C0", "k")):
        a.plot(*stretching(state(study[d, n])), color=colour, lw=1.4, label=f"{n} cells across")
    a.set(xlabel="distance (km)", xlim=(50, 150))
    a.grid(alpha=0.3)
ax[0].set_ylabel("stretching rate / mean")
ax[1].legend(frameon=False, loc="upper center")
plotting.letter(ax, [r"damper $10^{21}$ Pa s", r"damper $3\times10^{21}$ Pa s"])
plotting.finish(fig)

# %% [markdown]
# With the larger damper the rift is the same on 64 and on 96 cells, to within a
# few percent, and even 32 cells come close. The zones it asks for are 10 km wide,
# three cells of the mesh with 64. With the smaller damper the rift narrows every
# time the mesh is refined, because zones of 3 km fit into none of these meshes and
# the cells decide in their place.
#
# So the damper is part of the model, and it goes together with the mesh. The
# cookbook this set-up comes from uses $10^{21}$ Pa s, which needs cells of a
# kilometre or less. For cells of 3 km the driver's default is
# $3\times10^{21}$ Pa s. The price is a rift that is wider by 60 % than the smaller
# damper makes it on the finest mesh here. That price can be stated and measured,
# which cannot be said of a result that belongs to the mesh.
#
# ## 5. How the flow is found
#
# The viscosity has to be known to find the flow, and the flow to know the
# viscosity. The simplest way out is to guess one, compute the other, and repeat:
# the **Picard iteration** of T09. Its last step there was Newton's method, which
# this rheology does not suit. The yield stress depends on the pressure of the
# solution itself, the case in which Newton failed in T09, and here weakened and
# unweakened rock lie side by side as well.
#
# The driver stays with Picard and makes better use of what it has already
# computed. Successive solutions approach the answer along much the same
# direction, so a weighted mean of the last few is closer to it than the latest
# one. **Anderson acceleration** (Anderson, 1965; Walker & Ni, 2011) picks the
# weights that would cancel the remaining change if the problem were linear.
# Pollock et al. (2023) use it for a viscoplastic fluid. The weights add up to
# one, so the mean of several incompressible flows is incompressible too.
#
# Each iteration costs one linear solve. The iteration ends when one more of them
# changes the velocity by less than one part in ten thousand and the pressure by less
# than one part in a thousand.

# %%
plain = runs["plain iteration"]
fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.5), sharey=True)
for a, step in zip(ax, (0, SHOW - 1)):
    for r, colour, name in ((plain, "0.6", "plain"), (rift, "C0", "accelerated")):
        res = r.steps[step]["residuals"]
        a.semilogy(range(1, len(res) + 1), res, "o-", ms=3, lw=1, color=colour, label=name)
    a.axhline(1e-4, color="k", ls=":", lw=1)
    a.set_xlabel("iteration")
    a.grid(alpha=0.3)
ax[0].set_ylabel("change from one solve to the next")
ax[0].legend(frameon=False)
plotting.letter(ax, ["first step", f"step {SHOW}"])
plotting.finish(fig)

count = {name: [s["iterations"] for s in r.steps[:SHOW]]
         for name, r in (("plain", plain), ("accelerated", rift))}
for name, n in count.items():
    print(f"{name:>12}: {n[0]:3d} iterations in the first step, "
          f"{np.mean(n[1:]):4.1f} on average in the next {SHOW - 1}, {sum(n):3d} in all")
last = plain.steps[SHOW - 1]["residuals"]
shrink = (last[-1] / last[-11]) ** 0.1
print(f"\nplain iteration, step {SHOW}: each change is {shrink:.2f} of the one before, so the "
      f"changes still to come\nadd up to {shrink / (1 - shrink):.0f} times the last one")
assert sum(count["accelerated"]) < 0.5 * sum(count["plain"])
assert all(s["converged"] for s in rift.steps)
assert 4 < shrink / (1 - shrink) < 60

# %% [markdown]
# The plain iteration closes in on the answer at a steady rate, a straight line on
# these axes. The accelerated one does no better at first: far from the solution the
# problem is not linear at all, and weights that assume it is are of little use. After
# five iterations it pulls ahead. Over ten steps it needs less than half the number of
# solves, which is where most of the computing time goes. Later steps start from the
# flow of the step before, so they begin closer and take fewer.
#
# A change below the tolerance does not mean an error below the tolerance. The
# printed line adds up what the plain iteration still had ahead of it when it
# stopped. That is another reason to prefer the method that gets there faster:
# its last change says more about what is left.
#
# None of this helps if the iteration has nothing to settle on. The pressure of a
# solution has ripples one cell long wherever the viscosity jumps. Friction turns
# them into ripples of the yield stress, which are ripples of the viscosity, and the
# next pressure is rippled again. In a warm plate like this one they die out. In a
# cold, strong one they never do, and the flow goes on changing by one part in a
# thousand for as long as one cares to iterate. The driver therefore gives friction
# the pressure averaged over 3 km. What presses the two sides of a shear zone together
# is the pressure of the zone, and that is not a matter of one cell.
#
# ## 6. How long the model may run
#
# Two checks belong to every step, and the driver makes them. The flow has to
# have converged. And the level sets have to stay between 0 and 1, because they
# are volume fractions: at $\psi = 1.3$ the blend of the layers' densities is a
# rock that does not exist. A run whose level sets stray by more than 0.05 is
# stopped.

# %%
accelerated = [r for name, r in runs.items() if name != "plain iteration"]
print(f"steps whose flow did not converge: "
      f"{sum(r.result['steps_not_converged'] for r in accelerated)} of "
      f"{sum(len(r.steps) for r in accelerated)}, and "
      f"{plain.result['steps_not_converged']} of {len(plain.steps)} with the plain "
      "iteration, which gives up after 100")
assert sum(r.result["steps_not_converged"] for r in accelerated) == 0
print(f"furthest a level set strayed outside [0, 1]: "
      f"{max(s['ls_excursion'] for r in runs.values() for s in r.steps):.4f}")

end = rift.fields
out = 100.0 * (np.trapezoid(end["vx"][:, -1] - end["vx"][:, 0], end["depth_km"]) / 100.0)
inflow = np.trapezoid(end["vz"][0], end["x_km"])
print(f"\nrock leaving through the sides {out:.1f}, entering through the top {inflow:.1f} "
      "(km times the speed of a wall)")
assert abs(inflow / out - 1.0) < 0.01

# %% [markdown]
# The last line is the set-up's weak point. The base is closed and the top is a
# level that rock may cross, so everything that leaves through the sides has to be
# replaced from above, as if every basin were filled the moment it opened. The
# walls move apart at 5 mm/yr over a box twice as wide as it is deep, so rock comes
# in at 2.5 mm/yr all along the top: 2.5 km in a million years. That rock has
# never been strained. It is laid over the rift, and it is strong.

# %%
t = np.array([s["time_myr"] for s in rift.steps])
w = np.array([s["half_width_km"] for s in rift.steps])
fig, a = plt.subplots(figsize=(4.9, 2.7))
a.plot(t, w, "C0-", lw=1.6, label="with weakening")
a.plot(t, [s["half_width_km"] for s in control.steps], "0.6", lw=1.6, label="without")
a.set(xlabel="time (Myr)", ylabel="width that takes up\nhalf of the stretching (km)", ylim=(0, 110),
      xlim=(0, t[-1]))
a.grid(alpha=0.3)
a.legend(frameon=False, loc="center left")
above = a.secondary_xaxis("top", functions=(lambda v: 10 * RATE_CM_YR * v, lambda v: v / (10 * RATE_CM_YR)))
above.set_xlabel("rock laid on top (km)")
plotting.finish(fig)

k = int(np.argmin(w))
print(f"narrowest {w[k]:.0f} km after {t[k]:.1f} Myr; {w[-1]:.0f} km after {t[-1]:.1f} Myr, "
      f"with {10 * RATE_CM_YR * t[-1]:.0f} km of new rock on top")
assert 1.0 < t[k] < 2.2 and w[-1] > 1.5 * w[k]

# %% [markdown]
# For a million and a half years the zone narrows, as it should. Then the new rock
# makes itself felt. It has buried the weakened crust under a strong lid of 4 km,
# and later 10 km, and the stretching at the surface spreads out again. Nothing
# in the numerics complains: the flow converges, the level sets behave, mass is
# conserved. **The model goes on working long after it has stopped describing a
# rift.** How long a run means something has to be worked out from its boundary
# conditions, and here the answer is about two million years.
#
# ## Extend this
#
# * Change `CRUST_KM` to 30 and to 50, look at the strength envelope first, and
#   predict which rift will be narrower. Then run both.
# * Set `SEED_KM` to 3 and to 25. When does the patch stop being a place for a
#   rift to start and become a weak province?
# * Run the model without a patch, with noise all through the crust
#   (`seed_mode="random"`). Does a rift still form, and does another random field
#   (`rng=1`) put it somewhere else?
# * Give rock a memory that saturates later or weakens less: `weakest=0.5`. Is
#   half of the weakening enough for a rift?
# * Take a cold plate (`moho_c=450`) and push it (`mode="shortening"`), for one step,
#   with `pressure_scale_km=0` and with the default of 3. Plot the residuals of both,
#   and the pressure along a line through the plate.
#
# **Next:** T11 takes the level top away and lets the surface move. The rift gets
# a basin, the rock gets a weight, and the lithosphere has something to float on.
#
# ## References
#
# Anderson, D. G. (1965). Iterative procedures for nonlinear integral equations.
# *Journal of the ACM*, 12(4), 547–560. https://doi.org/10.1145/321296.321305
#
# Duretz, T., de Borst, R., & Le Pourhiet, L. (2019). Finite thickness of shear
# bands in frictional viscoplasticity and implications for lithosphere dynamics.
# *Geochemistry, Geophysics, Geosystems*, 20(11), 5598–5616.
# https://doi.org/10.1029/2019GC008531
#
# Gleason, G. C., & Tullis, J. (1995). A flow law for dislocation creep of quartz
# aggregates determined with the molten salt cell. *Tectonophysics*, 247(1–4),
# 1–23. https://doi.org/10.1016/0040-1951(95)00011-B
#
# Hirth, G., & Kohlstedt, D. (2003). Rheology of the upper mantle and the mantle
# wedge: A view from the experimentalists. In J. Eiler (Ed.), *Inside the
# Subduction Factory* (Geophysical Monograph 138, pp. 83–105). American
# Geophysical Union. https://doi.org/10.1029/138GM06
#
# Naliboff, J., & Buiter, S. J. H. (2015). Rift reactivation and migration during
# multiphase extension. *Earth and Planetary Science Letters*, 421, 58–67.
# https://doi.org/10.1016/j.epsl.2015.03.050
#
# Pollock, S., Rebholz, L. G., & Vargun, D. (2023). Anderson acceleration for a
# regularized Bingham model. *Numerical Methods for Partial Differential
# Equations*, 39(5), 3874–3896. https://doi.org/10.1002/num.23028
#
# Rybacki, E., Gottschalk, M., Wirth, R., & Dresen, G. (2006). Influence of water
# fugacity and activation volume on the flow properties of fine-grained anorthite
# aggregates. *Journal of Geophysical Research*, 111, B03203.
# https://doi.org/10.1029/2005JB003663
#
# Walker, H. F., & Ni, P. (2011). Anderson acceleration for fixed-point
# iterations. *SIAM Journal on Numerical Analysis*, 49(4), 1715–1735.
# https://doi.org/10.1137/10078356X
