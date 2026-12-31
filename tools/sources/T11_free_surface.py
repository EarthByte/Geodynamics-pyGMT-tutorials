# %% [markdown]
# # T11 — A surface that moves, and something to float on
#
# **Part 3, the lithosphere.**
#
# T10 stretched a lithosphere whose top was a level that rock could cross. That
# spared us the weight of the rock, and it cost us the topography: every basin was
# filled as it opened, with rock that then buried the rift.
#
# Here the surface moves with the rock beneath it. A rift gets a basin and
# flanks. Two new boundaries come with that, one at the top and one at the bottom,
# and each has a quiet way of being wrong. So before looking at any mountains the
# notebook runs a case with a known answer for each: a column at rest, and a
# box whose mean height follows from its mass balance alone.
#
# ## Learning objectives
#
# 1. Explain why a free surface brings the weight of the rock into a model that
#    did without it, and scale that weight correctly.
# 2. Test a model at rest before testing it in motion, and say what the pressure
#    in it has to be.
# 3. Recognise a time step taken once per iteration instead of once per step.
# 4. Tell a lithosphere that floats from one that stands on a floor.
# 5. Separate the part of a rift's topography that is isostatic from the part held
#    up by strength.
#
# ## Prerequisites and runtime
#
# * T10.
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 3 minutes** on two cores, for six model runs.

# %%
# === USER CONFIGURATION ===
NX, NY = 64, 32           # cells across and down a box of 200 km by 100 km
CRUST_KM = 35.0
DT = 4e-3                 # longest timestep, in units of H/U0 = 40 Myr
STEPS, SHOW = 25, 10      # length of the runs; an earlier step to compare

# %%
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import launch, lithosphere as LI, plotting

DRIVER = os.path.join("..", "tools", "gadopt_rift_case.py")
MODEL = dict(nx=NX, ny=NY, crust_km=CRUST_KM, seed_km=10.0, dt_max=DT)
column = LI.scaled_column(CRUST_KM)
RHO_TOP, RHO_MANTLE = column[0].density, column[2].density
G, H, U0, MU0 = 9.81, 100e3, 0.25e-2 / (86400 * 365.25), 1e22    # the driver's scales

# %% [markdown]
# ## 1. A free surface needs rock to have a weight
#
# G-ADOPT adds one unknown to velocity and pressure, the height $\eta$ of the
# surface, and two statements about it (Kramer et al., 2012). The surface moves with
# the rock,
#
# $$\frac{\partial \eta}{\partial t} = \mathbf{u}\cdot\mathbf{n},$$
#
# and what stands above the reference level presses down on what is below:
#
# $$\sigma_{nn} = \rho g \eta .$$
#
# Height, velocity and pressure are solved for together. A surface that is moved
# after the flow has been found, and then found again, is stable only for
# timesteps far shorter than anyone wants to use.
#
# The second statement contains $\rho g$. T10 had no gravity in it anywhere. The
# walls drove the flow, and the densities of the three layers did nothing. A
# surface with no weight behind it would have no reason to stop rising or sinking,
# so the free surface brings the body force with it.
#
# The model is non-dimensional, with lengths scaled by the depth $H$ of the box,
# velocities by the speed $U_0$ of its walls and viscosities by $\mu_0$. A body force
# $\rho g$ then becomes $\rho$ times
#
# $$\mathrm{B} = \frac{g H^2}{\mu_0 U_0} .$$

# %%
B, stress_unit = G * H**2 / (MU0 * U0), MU0 * U0 / H
print(f"B = {B:.3f} per kg/m3, so mantle rock has a weight of {B * RHO_MANTLE:.0f} in model units")
print(f"unit of stress mu0 U0 / H          {stress_unit / 1e6:5.1f} MPa")
print(f"weight of a kilometre of topography {RHO_TOP * G * 1e3 / 1e6:4.1f} MPa")
assert RHO_TOP * G * 1e3 > 3 * stress_unit

# %% [markdown]
# A few hundred metres of relief weigh as much as the stress that drives the
# whole experiment. The surface is no detail to be added to a rift model at the
# end.
#
# All the models of this notebook run now; the sections below take them one by
# one.

# %%
runs = launch.launch_all(DRIVER, {
    "at rest": dict(nx=16, mode="static", seed_mode="random", seed_amp=0.0,
                    free_surface=True, dt_max=1e-6, steps=1),
    "a step per iteration": dict(nx=48, ny=24, steps=4, free_surface=True,
                                 memory=0, fs_bug="time-level"),
    "a step per timestep": dict(nx=48, ny=24, steps=4, free_surface=True, memory=0),
    "level top": dict(steps=STEPS, keep=[SHOW]),
    "rigid floor": dict(steps=STEPS, free_surface=True, keep=[SHOW]),
    "floating": dict(steps=STEPS, free_surface=True, base="open", keep=[SHOW]),
}, **MODEL)
assert all(r.result["failure"] is None for r in runs.values())


def mean(profile, x):
    """Average of a profile along x."""
    return np.trapezoid(profile, x) / (x[-1] - x[0])


# %% [markdown]
# ## 2. The model at rest
#
# Rock breaks under a stress that depends on the **total** pressure,
# $\sigma_y = C\cos\phi + P\sin\phi$, and no single part of the model holds that
# number. With gravity switched on, the driver writes the body force as
# $(\rho - \rho_{\text{ref}})\,g$, so the solver returns the pressure in excess of
# a reference column of density $\rho_{\text{ref}}$ = 3300 kg/m³, and the weight of
# that reference column has to be added back:
#
# $$P = p + \rho_{\text{ref}}\, g z .$$
#
# T10 had no body force. There the solver's pressure knew nothing of weight at
# all, and the driver added the weight of the *layered* column. It is an easy
# mistake to leave that in place when gravity arrives.
#
# With the walls still and nothing out of balance, there is no doubt about the
# answer. The pressure at any depth is the weight of the rock above it.

# %%
rest = runs["at rest"].fields
z = rest["depth_km"]
weight = LI.lithostatic_pressure(z, column)
total = rest["total_pressure"].mean(axis=1)            # what the yield stress is worked out from
solver = total - RHO_MANTLE * G * z * 1e3              # what the Stokes solve returned

right, wrong = solver + RHO_MANTLE * G * z * 1e3, solver + weight
at_moho = np.argmin(np.abs(z - CRUST_KM))
print(f"largest departure from the weight above, reference column added back: "
      f"{np.abs(right - weight).max() / 1e6:6.1f} MPa")
print(f"                                          layered column added instead: "
      f"{np.abs(wrong - weight).max() / 1e6:6.1f} MPa")
print(f"yield stress at the Moho: {(20e6 * np.cos(np.pi / 6) + 0.5 * right[at_moho]) / 1e6:.0f} MPa "
      f"and {(20e6 * np.cos(np.pi / 6) + 0.5 * wrong[at_moho]) / 1e6:.0f} MPa")
assert np.abs(right - weight).max() < 0.01 * weight[-1]
assert np.abs(wrong - weight).max() > 1.5e8

# %%
fig, a = plt.subplots(figsize=(5.4, 4.2))
a.plot((right - weight) / 1e6, z, "k-", lw=2, label="reference column added back")
a.plot((wrong - weight) / 1e6, z, "C3--", lw=1.5, label="layered column added")
a.axhline(CRUST_KM, color="0.6", lw=0.8)
a.set(xlabel="pressure minus weight of the rock above (MPa)", ylabel="depth (km)",
      ylim=(100, 0), xlim=(-200, 60))
a.grid(alpha=0.3)
a.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.46, 0.02))
plotting.finish(fig)

# %% [markdown]
# The wrong sum counts one thing twice. Crust is lighter than the reference, the
# solver's pressure already says so, and the layered column says it again. The
# yield stress at the Moho comes out a sixth too low. A rift model with that error
# runs, converges and makes a rift. Nothing about the picture gives it away, and a
# model at rest gives it away at once.
#
# ## 3. One step, one timestep
#
# T10 found the flow of each timestep by solving the linear equations again and
# again. Now one of those equations is
#
# $$\frac{\eta - \eta_{\text{old}}}{\Delta t} = \mathbf{u}\cdot\mathbf{n},$$
#
# and G-ADOPT ends every solve by copying the new solution into the old one. That
# is right when a timestep is one solve. When it takes forty, the surface moves on
# by forty timesteps.
#
# The driver therefore puts $\eta_{\text{old}}$ back to the start of the step
# before each solve. The option `fs_bug="time-level"` leaves that out. Both runs
# use the plain iteration, to keep the counting simple.

# %%
off, good = runs["a step per iteration"], runs["a step per timestep"]
drop = 100.0 * DT                                      # km that one timestep sinks the surface
for name, r in (("a step per timestep", good), ("a step per iteration", off)):
    solves = 1 + sum(s["iterations"] for s in r.steps)  # one solve starts the iteration off
    sunk = -mean(r.fields["topography_km"], r.fields["x_km"])
    print(f"{name:>21}: {len(r.steps)} timesteps, {solves:3d} solves; the surface has sunk "
          f"{sunk:5.1f} km = {sunk / drop:5.1f} x {drop:.1f} km")
    moves = len(r.steps) if r is good else solves
    assert abs(sunk / (moves * drop) - 1.0) < 0.01

# %% [markdown]
# In this box the surface sinks by 0.4 km in a timestep (the next section shows
# why), so the depth of the hole counts how many times the surface was moved. In
# one run that is the number of timesteps, in the other the number of solves. When
# something that is integrated in time comes out wrong by a large factor, count
# how often the line that integrates it was called.
#
# ## 4. A floor, or something to float on
#
# Now the rift itself, with two different bases. In T10 the base was **rigid**:
# rock could slide along it and not cross it. The alternative is an **open** base,
# across which mantle comes and goes freely against a constant pressure, the weight
# of the column the model starts from. That is what floating means. A column that
# gets lighter rises, and mantle flows in beneath it until it weighs what it did.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for a, name in zip(ax, ("rigid floor", "floating")):
    r = runs[name]
    for s, colour, when in ((r.states[SHOW], "0.6", SHOW), (r.fields, "k", STEPS)):
        a.plot(s["x_km"], s["topography_km"], color=colour, lw=1.6,
               label=f"after {r.steps[when - 1]['time_myr']:.1f} Myr")
    a.axhline(0, color="k", lw=0.6)
    a.set(xlabel="distance (km)", xlim=(0, 200))
    a.grid(alpha=0.3)
    a.legend(fontsize=8, frameon=False, loc="lower left")
ax[0].set_ylabel("surface height (km)")
plotting.letter(ax, ["rigid floor", "floating"])
plotting.finish(fig)

t_end = runs["rigid floor"].steps[-1]["time"]
print(f"{'':>12} {'mean':>8} {'lowest':>8} {'highest':>8}   surface height after "
      f"{runs['floating'].steps[-1]['time_myr']:.1f} Myr, km")
heights = {}
for name in ("rigid floor", "floating"):
    topo, x = runs[name].fields["topography_km"], runs[name].fields["x_km"]
    heights[name] = mean(topo, x)
    print(f"{name:>12} {heights[name]:8.2f} {topo.min():8.2f} {topo.max():8.2f}")
print(f"what the mass balance of the closed box requires: {-100.0 * t_end:.2f} km")
assert abs(heights["rigid floor"] + 100.0 * t_end) < 0.02
assert -0.8 < heights["floating"] < -0.3

# %% [markdown]
# On the rigid floor the whole surface sinks by ten kilometres in four million
# years. No strength, density or viscosity enters into that number. The walls have
# taken a tenth of the rock out of a box whose base is closed, so its top has to
# come down by a tenth of its depth, and the last line of the table is the same
# arithmetic. Real rifts subside by a few kilometres in total. A rigid floor is no
# base for a lithosphere.
#
# The floating lithosphere loses the same rock through its walls, and mantle comes
# in from below to replace it. Its surface sinks by half a kilometre on average.
# In the middle a basin has formed, five kilometres deep, between flanks that
# stand *above* the original surface.
#
# ## 5. What is isostatic, and what is not
#
# Half a kilometre on average: is that right? Let every column of the model float on
# its own (**Airy isostasy**). One that weighs less than the column the model started
# from rises, and mantle follows from below, until the two weigh the same:
#
# $$\eta_{\text{Airy}}(x) = \eta(x) + \frac{1}{\rho_m}
#   \left[\int \big(\rho_0(z) - \rho(x, z)\big)\,dz - \rho_{\text{top}}\,\eta(x)\right]$$
#
# In the brackets is what the column lacks. The integral adds up the box, and the last
# term is the rock that stands above its top, or is missing below it.

# %%
afloat = runs["floating"].fields
x, topo = afloat["x_km"], afloat["topography_km"]
start = np.trapezoid(rest["density"].mean(axis=1), z)
lacks = start - np.trapezoid(afloat["density"], afloat["depth_km"], axis=0) - afloat["density"][0] * topo
airy = topo + lacks / RHO_MANTLE

axis, flank = np.argmin(topo), np.argmax(topo)
print(f"{'':>24} {'model':>7} {'Airy':>7}")
print(f"{'mean of the box':>24} {mean(topo, x):7.2f} {mean(airy, x):7.2f} km")
print(f"{f'basin, x = {x[axis]:.0f} km':>24} {topo[axis]:7.2f} {airy[axis]:7.2f} km")
print(f"{f'flank, x = {x[flank]:.0f} km':>24} {topo[flank]:7.2f} {airy[flank]:7.2f} km")
assert abs(mean(topo, x) / mean(airy, x) - 1.0) < 0.1
assert topo[axis] < 2.5 * airy[axis] < 0.0 and topo[flank] > 1.0 > 0.0 > airy[flank]

# %%
fig, a = plt.subplots(figsize=(8.5, 3.9))
a.plot(x, topo, "k-", lw=2, label="the model")
a.plot(x, airy, "C0-", lw=1.6, label="each column floating on its own (Airy)")
a.fill_between(x, airy, topo, where=topo > airy, color="C1", alpha=0.35, lw=0,
               label="held up by strength")
a.fill_between(x, airy, topo, where=topo < airy, color="C2", alpha=0.35, lw=0,
               label="held down by strength")
a.set(xlabel="distance (km)", ylabel="surface height (km)", xlim=(0, 200))
a.grid(alpha=0.3)
a.legend(fontsize=8, frameon=False, loc="lower left")
plotting.finish(fig)

# %% [markdown]
# On average the model floats where Archimedes says it should. Column by column it
# does nothing of the kind. The crust under the basin has lost a third of its thickness,
# and for that it would sink by a kilometre and a half. It is five kilometres down. The
# flanks have been thinned too and should have sunk a little, and they stand more than a
# kilometre and a half high.
#
# The difference is stress. The lithosphere is a plate with strength, and the
# stretching pulls its middle down along the two shear zones, deeper than its
# weight alone would take it. That takes a load off the plate, and the plate springs
# back, flanks included. Weissel & Karner (1989) explained the raised shoulders of
# the Rhine graben and other rifts in this way, and Braun & Beaumont (1989) found
# them in finite-element models of a stretched lithosphere. A rift with high
# shoulders is evidence that the plate it cuts through is still strong.
#
# ## 6. The rift gets its basin
#
# T10 ended with a rift that spread out again under the rock that filled it. Lay
# the three set-ups side by side:

# %%
fig, a = plt.subplots(figsize=(7.5, 3.9))
for name, colour in (("level top", "0.6"), ("rigid floor", "C0"), ("floating", "k")):
    a.plot([s["time_myr"] for s in runs[name].steps],
           [s["half_width_km"] for s in runs[name].steps], color=colour, lw=1.7, label=name)
a.set(xlabel="time (Myr)", ylabel="width that takes up\nhalf of the stretching (km)",
      xlim=(0, None), ylim=(0, 70))
a.grid(alpha=0.3)
a.legend(fontsize=8, frameon=False, loc="upper left")
plotting.finish(fig)

final = {name: runs[name].steps[-1]["half_width_km"] for name in ("level top", "rigid floor", "floating")}
print(", ".join(f"{name}: {w:.0f} km" for name, w in final.items()), "after 4 Myr")
assert final["floating"] < runs["floating"].steps[0]["half_width_km"]
assert final["floating"] < 0.6 * min(final["level top"], final["rigid floor"])

# %%
pair = [(runs["level top"].fields, "a  level top, 4 Myr"), (afloat, "b  floating, 4 Myr")]


def interfaces(fig, i):
    """Draw the base of the upper crust and the Moho on panel i."""
    s = pair[i][0]
    for key in ("upper_km", "moho_km"):
        fig.plot(x=s["x_km"], y=s[key], pen="0.8p,white")


fig = plotting.field_stack(
    [np.log10(s["strain_rate"]) for s, _ in pair], x, afloat["depth_km"],
    stamps=[t for _, t in pair], kind="strain_rate", series=[-16.5, -14, 0.05],
    each=interfaces, label="log@-10@- strain rate", unit="1/s", width_cm=15.0)
fig.show()

# %% [markdown]
# On the floating base nothing buries the rift, the plate on either side of it
# hardly deforms, and the rift stays narrow. The Moho rises to meet it. In the
# model of T10 the same shear zones are fading under ten kilometres of rock that
# was never there.
#
# One simplification remains and should be known. The mesh does not move. $\eta$
# is a number attached to the top of a box that stays level, and the rock between
# that level and the floor of the basin is still in the model. Its weight is taken
# back by the load, which is negative there. Its friction vanishes, because the
# pressure in it is below zero and the driver counts only compression. It does keep
# its cohesion. For basins of a few kilometres in a box a hundred deep that is a
# small error. For a basin of tens of kilometres it would not be.
#
# ## Extend this
#
# * Run the floating model with `crust_km=30`, whose crust and mantle are coupled
#   more tightly. Are the flanks higher or lower, and why?
# * Switch strain weakening off (`weakest=1`). Without a localised rift, how far
#   is the topography from Airy's?
# * Let the temperature evolve (`thermal=True`). Hot mantle rises under the rift
#   and weakens it. Over four million years, does that show in its width?
# * McKenzie (1978) predicts how far a basin subsides when the lithosphere is
#   thinned by a given factor. Read the thinning of the crust under the axis off the
#   density field and compare. Which of his assumptions does this model not share?
#
# **Next:** T12 uses this set-up in a wider box and asks when a lithosphere makes
# one rift and when it makes many.
#
# ## References
#
# Braun, J., & Beaumont, C. (1989). A physical explanation of the relation between
# flank uplifts and the breakup unconformity at rifted continental margins.
# *Geology*, 17(8), 760–764.
# https://doi.org/10.1130/0091-7613(1989)017%3C0760:APEOTR%3E2.3.CO;2
#
# Kramer, S. C., Wilson, C. R., & Davies, D. R. (2012). An implicit free surface
# algorithm for geodynamical simulations. *Physics of the Earth and Planetary
# Interiors*, 194–195, 25–37. https://doi.org/10.1016/j.pepi.2012.01.001
#
# McKenzie, D. (1978). Some remarks on the development of sedimentary basins.
# *Earth and Planetary Science Letters*, 40(1), 25–32.
# https://doi.org/10.1016/0012-821X(78)90071-7
#
# Weissel, J. K., & Karner, G. D. (1989). Flexural uplift of rift flanks due to
# mechanical unloading of the lithosphere during extension. *Journal of
# Geophysical Research*, 94(B10), 13919–13950.
# https://doi.org/10.1029/JB094iB10p13919
