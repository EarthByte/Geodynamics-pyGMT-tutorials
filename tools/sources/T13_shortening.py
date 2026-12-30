# %% [markdown]
# # T13 — Push instead of pull: why mountains are harder to make than rifts
#
# **Part 3, the lithosphere.**
#
# Turn the walls of T11's model round and it builds a mountain belt. One minus sign
# in the boundary conditions is all it takes. The rock is the same, the weak patch
# is the same, the floating base is the same.
#
# What the sign changes is worth a notebook. Pushed rock is three times as strong
# as pulled rock. A rift gets easier to pull from the first kilometre on, while a
# mountain belt gets harder to push. And the force it takes says which lithosphere
# can be made into mountains at all.
#
# ## Learning objectives
#
# 1. Work out the strength of rock that breaks from nothing but the weight above
#    it, for pulling and for pushing.
# 2. Hold a model up against that result before trusting it with anything else.
# 3. Predict how the force on a plate changes as the plate thins or thickens.
# 4. Explain why a rift takes over all of the deformation and a mountain belt does
#    not.
# 5. Compare the force a model needs with the force that plates can supply.
#
# ## Prerequisites and runtime
#
# * T11 and T12.
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 6 minutes** on two cores, for four model runs.

# %%
# === USER CONFIGURATION ===
CRUST_KM = 35.0           # T10's column: half upper, half lower crust
NX, NY = 128, 32          # cells across and down a box of 400 km by 100 km
DT = 5e-3                 # longest timestep, in units of H/U0 = 40 Myr
STEPS = 40                # 8 Myr, in which the walls move by 40 km

# %%
import os
import sys
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import launch, lithosphere as LI, plotting

DRIVER = os.path.join("..", "tools", "gadopt_orogen_case.py")
YEAR = 86400 * 365.25
RATE = 0.5e-2 / YEAR / 400e3          # mean strain rate: 5 mm/yr across 400 km
DAMPER = 3e21                         # Pa s, the regularisation of T10
WAYS = {"pulled": ("extension", -1), "pushed": ("shortening", 1)}
COLOUR = {"pulled": "C0", "pushed": "C3"}

# %% [markdown]
# ## 1. The same rock, three times as strong
#
# Rock breaks when the difference between the stresses on it exceeds
#
# $$\Delta\sigma = 2\,(C\cos\phi + P\sin\phi),$$
#
# where $P$ is the mean of the two. It is tempting to read $P$ as the weight of the
# rock above, and the vertical stress is indeed that weight, $W$, whatever happens
# sideways, because the surface is free. But the horizontal stress is not. Pull, and
# it drops below $W$ until the rock breaks. Push, and it rises above $W$. The mean
# moves with it, by half the difference:
#
# $$P = W \mp \tfrac12\Delta\sigma .$$
#
# Pulling takes the pressure off the fault that is about to form, and pushing adds
# to it. Put the second line into the first and solve for the stress:
#
# $$\Delta\sigma = \frac{2\,(C\cos\phi + W\sin\phi)}{1 \pm \sin\phi}\qquad
#   \begin{cases}+ & \text{pulled}\\ - & \text{pushed}\end{cases}$$
#
# With 30° of friction the two denominators are 1.5 and 0.5. **The same rock is three
# times as strong pushed as it is pulled**, as Sibson (1974) worked out for faults.
# Rock that creeps does not care: its strength depends on temperature and speed.
#
# All of this is known before any model runs, which makes it a good test for one.
# Two of the four models below have no weak patch and no weakening, so that the
# plate deforms evenly, and their first step can be compared with the formula depth
# by depth.

# %%
MODEL = dict(base="open", width_km=400, ny=NY, crust_km=CRUST_KM, dt_max=DT, steps=STEPS)
even = dict(nx=NX // 2, seed_mode="random", seed_amp=0, weakest=1, keep=[1])
patch = dict(nx=NX, seed_mode="centre", seed_km=10)
runs = launch.launch_all(DRIVER, {
    "rift": dict(mode="extension", **patch),
    "mountain belt": dict(mode="shortening", **patch),
    "evenly pulled": dict(mode="extension", **even),
    "evenly pushed": dict(mode="shortening", **even),
}, **MODEL)
assert all(r.result["failure"] is None for r in runs.values())

z = np.linspace(0.0, 100.0, 2001)
column = LI.scaled_column(CRUST_KM)
geotherm = LI.geotherm(z, column,
                       surface_heat_flow=LI.heat_flow_for_base_temperature(1613.0, column))


def strength(way, layers=column, T=geotherm, zone_km=400.0, plastic_strain=0.0):
    """The strength envelope of a column that is pulled or pushed."""
    return LI.strength_envelope(z, strain_rate=RATE * 400.0 / zone_km, column=layers,
                                temperature=T, plastic_strain=plastic_strain,
                                damper=DAMPER, mode=WAYS[way][0])


def force(envelope):
    """The area under it: force per metre along strike, TN/m."""
    return np.trapezoid(envelope["strength_MPa"], z) * 1e6 * 1e3 / 1e12


# %%
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.8), sharey=True)
print(f"{'':>8} {'stress at 10 km (MPa)':>24} {'force (TN/m)':>22}")
print(f"{'':>8} {'formula':>13} {'model':>10} {'formula':>13} {'model':>8}")
at_10, total = {}, {}
for way, colour in COLOUR.items():
    first = runs[f"evenly {way}"].states[1]
    depth = first["depth_km"]
    stress = (4.0 * first["viscosity"] * first["strain_rate"]).mean(axis=1) / 1e6
    extra = (first["total_pressure"].mean(axis=1) - LI.lithostatic_pressure(depth, column)) / 1e6
    env, sign = strength(way), WAYS[way][1]
    ax[0].plot(env["strength_MPa"], z, colour, lw=1.6, label=way)
    ax[0].plot(stress[2::4], depth[2::4], "o", color=colour, ms=4, mfc="white")
    ax[1].plot(sign * env["strength_MPa"] / 2, z, colour, lw=1.6)
    ax[1].plot(extra[2::4], depth[2::4], "o", color=colour, ms=4, mfc="white")
    at_10[way] = np.interp(10, z, env["strength_MPa"]), np.interp(10, depth, stress)
    total[way] = force(env), abs(runs[f"evenly {way}"].steps[0]["force_tn_m"])
    print(f"{way:>8} {at_10[way][0]:13.0f} {at_10[way][1]:10.0f} "
          f"{total[way][0]:13.1f} {total[way][1]:8.1f}")
for a in ax:
    a.set_ylim(100, 0)
    a.grid(alpha=0.3)
    for interface in (CRUST_KM / 2, CRUST_KM):
        a.axhline(interface, color="0.6", lw=0.8)
ax[0].set(xlabel="stress (MPa)", ylabel="depth (km)", xlim=(0, None))
ax[1].set(xlabel="pressure minus weight of the rock above (MPa)")
ax[0].legend(fontsize=8, frameon=False, loc="lower right")
plotting.letter(ax, ["strength", "pressure"])
plotting.finish(fig)

for formula, model in at_10.values():
    assert abs(model / formula - 1.0) < 0.03
assert 2.8 < at_10["pushed"][1] / at_10["pulled"][1] < 3.1
assert all(abs(model / formula - 1.0) < 0.10 for formula, model in total.values())

# %% [markdown]
# Lines are the formula, circles the model. They part only at the corners. The model
# blends one layer into the next over a cell, and the pressure that presses on its
# faults is an average over 3 km (T10, section 5). In (b) the pressure leaves the
# weight of the rock by exactly half of the stress in (a), down where the pull is on
# and up where the push is. Schmalholz et al. (2014) work out
# what this means for a whole mountain belt.
#
# Added up over depth, the plate as a whole is a little more than twice as strong
# pushed as pulled. It is not three times, because part of it creeps.
#
# ## 2. A plate that thickens, a plate that thins
#
# The two even models went on for eight million years. Nothing weakens in them and
# nothing localises, so one might expect the force to stay as it is. But pulling
# thins the plate, and pushing thickens it. More cold rock stands in the way then,
# and it is stronger too, because it lies deeper. For the layers that break, twice
# the thickness means four times the force.
#
# This can be worked out from the envelope as well. Stretch or squeeze the column
# evenly, carry the temperatures along with the rock, and take the area again.

# %%
def deformed(way, myr):
    """The column and its temperature after `myr` of even deformation, without conduction."""
    thicker = np.exp(WAYS[way][1] * RATE * myr * 1e6 * YEAR)
    layers = tuple(replace(layer, thickness_km=layer.thickness_km * thicker) for layer in column)
    return layers, np.interp(z / thicker, z, geotherm)


time = np.array([s["time_myr"] for s in runs["rift"].steps])
pull = {name: np.array([abs(s["force_tn_m"]) for s in r.steps]) for name, r in runs.items()}
print(f"force after {time[-1]:.0f} Myr, compared with the start")
for way in WAYS:
    estimate = force(strength(way, *deformed(way, time[-1]))) / force(strength(way))
    model = pull[f"evenly {way}"][-1] / pull[f"evenly {way}"][0]
    print(f"  {way}: {100 * (estimate - 1):+5.0f} % from the thickness alone, "
          f"{100 * (model - 1):+5.0f} % in the model")
    assert 0.0 < (model - 1.0) / (estimate - 1.0) <= 1.0        # conduction gives some of it back
    assert abs(model - estimate) < 0.05

# %% [markdown]
# The model gives nearly the same numbers, a little closer to zero. That is
# conduction at work. Pushing carries cold rock down, where it warms up again and
# loses some of its strength, and pulling brings warm rock up, where it cools.
#
# So geometry alone makes a stretched plate easier to stretch and a squeezed plate
# harder to squeeze. Now for the other thing that changes the force.
#
# ## 3. A rift runs away, a mountain belt does not
#
# The other two models have T11's weak patch in the middle and rock that weakens as
# it strains.

# %%
panels = [(runs["rift"].fields, "a  pulled, 8 Myr"), (runs["mountain belt"].fields, "b  pushed, 8 Myr")]


def interfaces(fig, i):
    """Draw the base of the upper crust and the Moho on panel i."""
    s = panels[i][0]
    for key in ("upper_km", "moho_km"):
        fig.plot(x=s["x_km"], y=s[key], pen="0.8p,white")


x, depth = panels[0][0]["x_km"], panels[0][0]["depth_km"]
fig = plotting.field_stack(
    [np.log10(s["strain_rate"]) for s, _ in panels], x, depth,
    stamps=[t for _, t in panels], kind="strain_rate", series=[-16.5, -14.3, 0.05],
    each=interfaces, label="log@-10@- strain rate", unit="1/s", width_cm=16.0)
fig.show()

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
for name, way in (("rift", "pulled"), ("mountain belt", "pushed")):
    ax[0].plot(time, pull[name], COLOUR[way], lw=1.8, label=name)
    ax[0].plot(time, pull[f"evenly {way}"], COLOUR[way], lw=1.4, ls="--", label=f"evenly {way}")
    ax[1].plot(time, [s["half_width_km"] for s in runs[name].steps], COLOUR[way], lw=1.8)
ax[0].set(xlabel="time (Myr)", ylabel="force (TN/m)", xlim=(0, time[-1]), ylim=(0, 82))
ax[1].set(xlabel="time (Myr)", ylabel="width that takes up half\nof the deformation (km)",
          xlim=(0, time[-1]), ylim=(0, 40))
ax[0].legend(fontsize=8, frameon=False, ncols=2, loc="upper left")
for a in ax:
    a.grid(alpha=0.3)
plotting.letter(ax)
plotting.finish(fig)


def share(name, whole_depth):
    """Part of the deformation (%) that the 100 km in the middle take up."""
    f = runs[name].fields
    v = np.trapezoid(f["vx"], f["depth_km"], axis=0) if whole_depth else f["vx"][0]
    left, right = np.interp([150.0, 250.0], f["x_km"], v)
    return 100.0 * (right - left) / (v[-1] - v[0])


print(f"{'':>14} {'force (TN/m)':>18} {'':>8} {'taken up by the middle 100 km':>32}")
print(f"{'':>14} {'first step':>10} {'8 Myr':>7} {'change':>8} {'at the surface':>18} {'whole depth':>13}")
for name, r in runs.items():
    print(f"{name:>14} {pull[name][0]:10.1f} {pull[name][-1]:7.1f} "
          f"{100 * (pull[name][-1] / pull[name][0] - 1):+6.0f} % "
          f"{share(name, False):16.0f} % {share(name, True):11.0f} %")
assert pull["rift"][-1] < 0.6 * pull["rift"][0]
assert pull["mountain belt"][-1] > 1.05 * pull["mountain belt"][0]
assert share("rift", True) > 80 and share("mountain belt", True) < 45

# %% [markdown]
# Both plates break in the middle, along shear zones that dip towards each other. In
# both of them the broken rock weakens to a quarter of its strength. From there they
# go separate ways.
#
# In the rift, weakening and thinning pull in the same direction. The plate is weaker
# there and thinner there, both make the next kilometre cheaper, and after eight
# million years the force has fallen to little more than half. The rift takes over
# everything: at the surface, the plate outside the middle hundred kilometres has
# stopped deforming.
#
# In the mountain belt the two are opposed. The rock weakens and there is more and
# more of it, with a growing weight of mountains on top. The force is lower than
# in the evenly pushed plate, so the patch does make a difference, but it goes *up*,
# through all of the 40 km that the walls move. The belt takes most of the
# shortening at the surface and only a third of it over the whole depth. The rest of
# the plate goes on being shortened.
#
# That is a general rule. **Deformation stays where it is as long as the force it
# needs keeps falling, and looks for another place when the force rises.** Buck (1991)
# used it to tell narrow rifts from wide ones, and Molnar & Lyon-Caen (1988) to
# explain plateaux: a mountain range grows higher until going higher costs more than
# going wider, and then it goes wider. It is one reason why continents come apart
# along lines and come together over regions.
#
# ## 4. What the belt looks like

# %%
fig, ax = plt.subplots(2, 1, figsize=(8.5, 5.4), sharex=True)
for name, way in (("rift", "pulled"), ("mountain belt", "pushed")):
    f = runs[name].fields
    ax[0].plot(f["x_km"], f["topography_km"], COLOUR[way], lw=1.7, label=name)
    ax[1].plot(f["x_km"], f["moho_km"], COLOUR[way], lw=1.7)
ax[0].axhline(0.0, color="k", lw=0.6)
ax[1].axhline(CRUST_KM, color="k", lw=0.6)
ax[0].set(ylabel="surface (km)", xlim=(0, 400))
ax[1].set(xlabel="distance (km)", ylabel="depth of the Moho (km)", ylim=(56, 18))
ax[0].legend(fontsize=8, frameon=False, loc="lower left")
for a in ax:
    a.grid(alpha=0.3)
plotting.letter(ax)
plotting.finish(fig)

belt, rift = runs["mountain belt"].fields, runs["rift"].fields
crest = belt["topography_km"].max()
root = belt["moho_km"].max() - CRUST_KM
print(f"mountain belt: crest {crest:.1f} km, deepest trough {belt['topography_km'].min():.1f} km, "
      f"root {root:.0f} km below the old Moho")
print(f"         rift: basin {rift['topography_km'].min():.1f} km, shoulders {rift['topography_km'].max():.1f} km, "
      f"Moho {CRUST_KM - rift['moho_km'].min():.0f} km above the old one")
trough = np.argmin(belt["topography_km"])
print(f"crust under that trough: {belt['moho_km'][trough] + belt['topography_km'][trough]:.0f} km thick")
assert crest > 3.0 and root > 2.5 * crest
assert belt["moho_km"][trough] + belt["topography_km"][trough] > CRUST_KM + 2.0

# %% [markdown]
# The belt has a crest, and under it a root three times as deep. That is what a crust
# does that floats: most of the new thickness goes down. Beside the crest lie two
# troughs, and they are odd: the crust under them has got thicker, and the surface
# is kilometres lower than it was. The plate is bent there by the load in its middle,
# and beyond the troughs it rises in two broad swells. T17 takes that apart.
#
# ## 5. Who can pay for this?
#
# The walls of a model push as hard as it takes. Plates cannot. The largest load they
# carry today is Tibet, and the force between that plateau and the lowlands around it
# is about 7 TN/m (Schmalholz et al., 2014). The belt of this notebook needs eight
# times as much.
#
# T12 found that the temperature of the Moho decides about the style of a rift. It
# decides about the price as well. Work it out for 35 km of crust at different Moho
# temperatures, once for a plate that is shortened evenly and once for a belt 20 km
# wide whose rock has weakened as far as it can.

# %%
AVAILABLE = 7.0                                     # TN/m, what holds up Tibet
moho_c = np.arange(450, 901, 25)
price = {}
for way in WAYS:
    for name, zone, strain in (("evenly", 400.0, 0.0), ("in one zone", 20.0, 1.5)):
        price[way, name] = np.array([
            force(strength(way, T=LI.plate_geotherm(z, t + 273.15, column)[0],
                           zone_km=zone, plastic_strain=strain)) for t in moho_c])

fig, a = plt.subplots(figsize=(7.8, 4.4))
for (way, name), f in price.items():
    a.semilogy(moho_c, f, COLOUR[way], ls="--" if name == "evenly" else "-", lw=1.7,
               label=f"{way} {name}")
a.axhline(AVAILABLE, color="k", lw=1.2, ls=":")
a.text(455, AVAILABLE * 0.9, "around Tibet", fontsize=9, va="top")
a.set(xlabel="temperature at the Moho (°C)", ylabel="force (TN/m)", xlim=(450, 900), ylim=(2, 130))
a.set_yticks([2, 5, 10, 20, 50, 100], labels=["2", "5", "10", "20", "50", "100"])
a.grid(alpha=0.3, which="both")
a.legend(fontsize=8, frameon=False, loc="upper right")
plotting.finish(fig)

print(f"{'Moho':>8} {'pushed evenly':>15} {'pushed in one zone':>20}   (TN/m)")
for t in (450, 550, 650, 750, 850):
    i = int(np.where(moho_c == t)[0][0])
    print(f"{t:5d} °C {price['pushed', 'evenly'][i]:15.1f} {price['pushed', 'in one zone'][i]:20.1f}")
enough = np.interp(-AVAILABLE, -price["pushed", "in one zone"], moho_c)
print(f"\n{AVAILABLE:.0f} TN/m shortens a plate whose Moho is hotter than about {enough:.0f} °C")
assert 700 < enough < 820
assert price["pushed", "in one zone"][0] > 4 * AVAILABLE

# %% [markdown]
# A craton, with its Moho near 450 °C, is out of reach by a factor of four even if it
# has a ready-made weak zone, and by a factor of fourteen if it has none. That is why
# cratons are old. What plates can shorten is hot lithosphere. Hyndman (2019) puts the
# Moho of the regions behind subduction zones at 800 to 850 °C, against about 450 °C
# in stable continents, and argues that most mountain belts are made out of the
# former. When two continents collide, one of them usually brings such a region with
# it, because a subduction zone is what closed the ocean between them.
#
# So the last word goes to temperature again. T18 builds mountains on lithosphere
# from cold to hot and looks at what comes out.
#
# ## Extend this
#
# * Hold the temperatures where they are in the two even models (`no_thermal=True`).
#   Does the plate still get harder to push as it thickens? What brings the extra
#   strength, the rock or the cold it carries down?
# * Let the belt run for 80 steps. Its force passes through a maximum. Compare the
#   fields before and after: what has taken the place of strong mantle?
# * Halve the friction of every layer in the formula
#   (`replace(layer, friction_deg=15.0)`). How much stronger is pushed rock than pulled
#   rock then, and where does the curve of section 5 meet the line?
# * Repeat section 3 with a hot plate (`moho_c=750`), whose forces are ones that plates
#   can supply. Is the rift still one rift, and the belt one belt?
#
# **Next:** Part 4 leaves the lithosphere for the mantle under it. Mountains come back
# in Part 5.
#
# ## References
#
# Buck, W. R. (1991). Modes of continental lithospheric extension. *Journal of
# Geophysical Research*, 96(B12), 20161–20178. https://doi.org/10.1029/91JB01485
#
# Hyndman, R. D. (2019). Mountain building orogeny in precollision hot backarcs: North
# American Cordillera, India-Tibet, and Grenville Province. *Journal of Geophysical
# Research: Solid Earth*, 124(2), 2057–2079. https://doi.org/10.1029/2018JB016697
#
# Molnar, P., & Lyon-Caen, H. (1988). Some simple physical aspects of the support,
# structure, and evolution of mountain belts. In *Processes in Continental Lithospheric
# Deformation* (Geological Society of America Special Paper 218, pp. 179–208).
# https://doi.org/10.1130/SPE218-p179
#
# Schmalholz, S. M., Medvedev, S., Lechmann, S. M., & Podladchikov, Y. (2014).
# Relationship between tectonic overpressure, deviatoric stress, driving force,
# isostasy and gravitational potential energy. *Geophysical Journal International*,
# 197(2), 680–696. https://doi.org/10.1093/gji/ggu040
#
# Sibson, R. H. (1974). Frictional constraints on thrust, wrench and normal faults.
# *Nature*, 249, 542–544. https://doi.org/10.1038/249542a0
