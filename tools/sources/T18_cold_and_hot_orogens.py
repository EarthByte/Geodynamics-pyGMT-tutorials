# %% [markdown]
# # T18 — Cold and hot mountains: what the temperature of a plate makes of them
#
# **Part 5, mountain belts.**
#
# T13 pushed a plate until it was a mountain belt, and T17 took the belt apart. This
# notebook builds four belts and changes one number between them, the temperature at
# the Moho, from the 450 °C of an old continent to the 850 °C of the country behind a
# subduction zone. The crust is the same, and the walls move at the same speed for the
# same time.
#
# Two things about each plate can be worked out from its strength envelope before any
# model runs: the force that shortens it (T13) and the stiffness with which it bends
# (T17). The models have to agree with both. Put next to each other, the two numbers
# also say which plates fold when they are pushed and which ones pile up, and that can
# be compared with collision models that others have run, and with what gravity says
# about the plates of Canada and India.
#
# ## Learning objectives
#
# 1. Turn a temperature at the Moho into a geotherm, a force and a stiffness.
# 2. Test both predictions on four models.
# 3. Read the stiffness of a plate off the shape of its surface.
# 4. Say when a plate that is pushed will fold and when it will thicken.
# 5. Compare the elastic thickness of models with that of continents, and explain the
#    difference.
#
# ## Prerequisites and runtime
#
# * T13 (the force) and T17 (the bent plate).
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 8 minutes** on two cores, for four model runs.

# %%
# === USER CONFIGURATION ===
MOHO_C = (450, 550, 700, 850)     # four temperatures at the Moho, °C
CRUST_KM = 35.0
NX, NY = 128, 32                  # cells across and down a box of 400 km by 100 km
DT = 5e-3                         # longest timestep, in units of H/U0 = 40 Myr
STEPS = 40                        # 8 Myr, in which the walls move by 40 km

# %%
import os
import sys
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import flexure as FL, launch, lithosphere as LI, plotting

DRIVER = os.path.join("..", "tools", "gadopt_orogen_case.py")
COLUMN = LI.scaled_column(CRUST_KM)
YEAR = 86400 * 365.25
RATE = 0.5e-2 / YEAR / 400e3          # mean strain rate: 5 mm/yr across 400 km
DAMPER = 3e21                         # Pa s, the regularisation of T10
AVAILABLE = 7.0                       # TN/m, what holds up Tibet (T13)
COLOUR = dict(zip(MOHO_C, ("C0", "C2", "C1", "C3")))
COLDEST, HOTTEST = min(MOHO_C), max(MOHO_C)

# %% [markdown]
# ## 1. One number for the heat of a plate
#
# Give a plate the temperature at its Moho and the rest follows. The heat production of
# the crust fixes how much heat flows at the surface and how much of it comes up through
# the Moho. The mantle brings that much up along a straight geotherm, and where the
# geotherm meets the adiabat, there the plate ends. A hot Moho, then, says nothing about
# hot mantle. It belongs to a thin plate on the same mantle as everywhere.
#
# The strength envelope of a plate that is pushed gives the rest: its area is the force
# that shortens the plate, and the layers that break before they flow are the sheets
# that bend. A stack of sheets is as stiff as one sheet of thickness
# $(h_1^3 + h_2^3 + h_3^3)^{1/3}$ (T17, section 7).

# %%
z = np.linspace(0.0, 100.0, 2001)


def predict(moho_c, faster=1.0):
    """What a strength envelope says about a pushed plate, from its temperature at the Moho."""
    T, info = LI.plate_geotherm(z, moho_c + 273.15, COLUMN)
    env = LI.strength_envelope(z, strain_rate=RATE * faster, column=COLUMN, temperature=T,
                               mode="shortening", damper=DAMPER / faster)
    layers = LI.breaking_layers(env, COLUMN)
    return SimpleNamespace(
        T=T, plate_km=info["lithosphere_km"], heat_flow=1e3 * info["surface_heat_flow"],
        strength=env["strength_MPa"], layers=layers, elastic_km=FL.stack(layers),
        force=np.trapezoid(env["strength_MPa"], z) * 1e9 / 1e12)              # TN/m


plates = {t: predict(t) for t in MOHO_C}
print(f"{'Moho':>6} {'heat flow':>12} {'plate':>8} {'force':>11} {'in the mantle':>14}   "
      f"{'layers that break':>18} {'as stiff as':>12}")
for t, p in plates.items():
    below = z >= CRUST_KM
    mantle = np.trapezoid(p.strength[below], z[below]) / np.trapezoid(p.strength, z)
    print(f"{t:3d} °C {p.heat_flow:6.0f} mW/m2 {p.plate_km:5.0f} km {p.force:6.1f} TN/m "
          f"{100 * mantle:12.0f} %   {'  '.join(f'{h:3.0f}' for h in p.layers):>15} km "
          f"{p.elastic_km:9.0f} km")
assert plates[850].force < 0.1 * plates[450].force
assert plates[850].elastic_km < 0.45 * plates[450].elastic_km

fig, ax = plt.subplots(1, 2, figsize=(6.7, 3.5), sharey=True)
for t, p in plates.items():
    ax[0].plot(p.T - 273.15, z, COLOUR[t], lw=1.8, label=f"{t} °C")
    ax[1].plot(p.strength, z, COLOUR[t], lw=1.8)
for a in ax:
    a.axhline(CRUST_KM, color="0.4", lw=0.8, ls="--")
    a.axhline(CRUST_KM / 2, color="0.7", lw=0.8)
    a.grid(alpha=0.3)
ax[0].set(xlabel="temperature (°C)", ylabel="depth (km)", xlim=(0, 1400), ylim=(100, 0))
ax[1].set(xlabel="strength when pushed (MPa)", xlim=(0, None))
ax[0].legend(frameon=False, loc="lower left", title="Moho at")
plotting.letter(ax)
plotting.finish(fig)

# %% [markdown]
# The dashed line is the Moho, the grey one the base of the upper crust. Between 450 and
# 850 °C the plate loses fifteen sixteenths of its strength, and loses it from below. In
# the coldest plate the mantle is the strongest part. At 550 °C its strong layer is down
# to six kilometres, at 700 °C it is gone, and at 850 °C the lower crust has gone the
# same way and only the upper nine kilometres are left.
#
# The stiffness falls as well, but by much less, from 24 km to 9. Keep the two apart. The
# force is the sum of all that is strong. The stiffness goes with the cube of the
# thickness, so the thickest sheet decides and the thin ones hardly count.
#
# ## 2. Four belts
#
# The box is that of T13, and so is the weak patch in the middle that says where the
# belt is to form.

# %%
runs = launch.launch_all(DRIVER, {
    f"Moho {t}": dict(moho_c=t) for t in MOHO_C
}, mode="shortening", base="open", width_km=400, crust_km=CRUST_KM, nx=NX, ny=NY,
   dt_max=DT, steps=STEPS, max_iters=80, seed_mode="centre", seed_km=10)
runs = {t: runs[f"Moho {t}"] for t in MOHO_C}
assert all(r.result["failure"] is None for r in runs.values())
assert all(r.result["steps_not_converged"] == 0 for r in runs.values())

# %%
def interfaces(fig, i):
    """Draw the base of the upper crust and the Moho on panel i."""
    f = runs[MOHO_C[i]].fields
    for key in ("upper_km", "moho_km"):
        fig.plot(x=f["x_km"], y=f[key], pen="0.8p,white")


x, depth = runs[COLDEST].fields["x_km"], runs[COLDEST].fields["depth_km"]
fig = plotting.field_stack(
    [np.log10(r.fields["strain_rate"]) for r in runs.values()], x, depth,
    stamps=[f"{letter}  Moho at {t} °C" for letter, t in zip("abcd", MOHO_C)],
    kind="strain_rate", series=[-16.5, -14.3, 0.05], each=interfaces,
    label="log@-10@- strain rate", unit="1/s", width_cm=16.0)
fig.show()

# %% [markdown]
# The white lines are the base of the upper crust and the Moho after eight million years.
# In all four plates the crust has broken along shear zones that dip towards the middle.
# What the rest of the plate does is different every time. The coldest one bends: its
# Moho is a wave as wide as the box, and the mantle under the two swells is shortened
# hardest where the bend squeezes it. In the hottest one the mantle flows evenly from
# one wall to the other, takes no notice of the belt, and the Moho sags only under
# the belt itself.
#
# ## 3. How hard they are to push

# %%
fig, a = plt.subplots(figsize=(4.9, 2.8))
print(f"{'Moho':>6} {'estimate':>9} {'first step':>11} {f"after {runs[COLDEST].steps[-1]['time_myr']:.0f} Myr":>12}   (TN/m)")
for t, r in runs.items():
    time = np.array([s["time_myr"] for s in r.steps])
    push = np.array([s["force_tn_m"] for s in r.steps])
    a.semilogy(time, push, COLOUR[t], lw=1.8, label=f"{t} °C")
    a.plot(0, plates[t].force, "o", color=COLOUR[t], ms=6, mfc="white", clip_on=False, zorder=5)
    print(f"{t:3d} °C {plates[t].force:9.1f} {push[0]:11.1f} {push[-1]:12.1f}")
    assert 0.65 < push[0] / plates[t].force < 1.02 and push[-1] > 1.05 * push[0]
a.axhline(AVAILABLE, color="k", lw=1.2, ls=":")
a.text(0.99 * time[-1], AVAILABLE * 1.04, "around Tibet", ha="right", va="bottom")
a.set(xlabel="time (Myr)", ylabel="force (TN/m)", xlim=(0, round(time[-1])), ylim=(3, 200))
a.set_yticks([5, 10, 20, 50, 100, 200], labels=["5", "10", "20", "50", "100", "200"])
a.grid(alpha=0.3)
a.legend(frameon=False, ncols=4, loc="upper center", title="Moho at")
plotting.finish(fig)
assert runs[850].steps[-1]["force_tn_m"] < AVAILABLE < runs[700].steps[0]["force_tn_m"]

# %% [markdown]
# The open circles are the estimates of section 1. The cold plates start within ten
# percent of them. The hot ones start lower, because the models have a weak patch and the
# estimate has none: a plate whose strength is all in its crust loses more to a patch of
# weak crust.
#
# Every one of the four gets harder to push as it thickens, as T13 found for its own. And
# only the hottest stays below what plates can do. The other three are mountains that a
# model can build and plates cannot, unless something weaker than a random patch is there
# to start with. It is the hot regions behind subduction zones that are made into
# mountain belts (Hyndman, 2019).
#
# ## 4. How stiff they are
#
# T17 fitted a bent plate to the surface of one belt. The load is the thickening of the
# crust, the push is what the model recorded, and two numbers are looked for, the
# rigidity of the plate and the part of the thickening that would stand on top of it.

# %%
fig, ax = plt.subplots(2, 2, figsize=(6.7, 3.9), sharex=True, sharey=True)
bent, swell = {}, {}
print(f"{'':>6} {'elastic thickness (km)':^24}   {'the bent plate':^20}   {'the swells stand at (km)':^26}")
print(f"{'Moho':>6} {'model':>12} {'envelope':>11}   {'misfit':>9} {'explained':>10}   "
      f"{'model':>12} {'plate':>13}")
for a, (t, r) in zip(ax.flat, runs.items()):
    f = r.fields
    h, N = f["topography_km"], r.steps[-1]["force_tn_m"] * 1e12
    p = bent[t] = FL.fit_plate(f["x_km"], h, FL.thickening(f, COLUMN), push=N)
    a.plot(f["x_km"], h, "k-", lw=2, label="the model")
    a.plot(f["x_km"], p.surface_km, color=COLOUR[t], lw=1.7, label="bent plate")
    a.grid(alpha=0.3)

    # Beyond its trough the surface of a line load goes as exp(-ax) cos(bx + c), with
    # b^2 = sqrt(rho g / 4 D) + N / 4 D. The first swell is half a wave from the load.
    b = np.sqrt(np.sqrt(3300 * 9.81 / (4 * p.D)) + N / (4 * p.D))
    trough = np.argmin(np.where(f["x_km"] < 200, h, np.inf))
    swell[t] = 200.0 - f["x_km"][np.argmax(h[:trough])], np.pi / b / 1e3
    print(f"{t:3d} °C {p.elastic_km:12.0f} {plates[t].elastic_km:11.0f}   {p.misfit_km:6.2f} km "
          f"{100 * p.explained:8.0f} %   {swell[t][0]:12.0f} {swell[t][1]:13.0f}")
    assert p.explained > 0.75 and abs(p.elastic_km - plates[t].elastic_km) < 4.5
    assert abs(swell[t][0] / swell[t][1] - 1) < 0.25
for a in ax[1]:
    a.set(xlabel="distance (km)", xlim=(0, 400))
for a in ax[:, 0]:
    a.set(ylabel="height (km)", ylim=(-6, 7))
ax[0, 0].legend(frameon=False, loc="upper center")
plotting.letter(ax, [f"Moho at {t} °C" for t in MOHO_C])
plotting.finish(fig)

# %% [markdown]
# One equation covers all four surfaces. The elastic thickness goes from 25 km in the
# coldest plate to 5 km in the hottest, and what the envelope promised is right to within
# four kilometres each time.
#
# The stiffness can be read off the surface with a ruler. The colder the plate, the
# farther the swells stand from the range, from 150 km down to 50. The last column gives
# the distance that the theory of a line load on a plate asks for, with the push
# included, and the models keep to it. In front of a real mountain belt the swell is the
# outer edge of the foreland basin. That is why stiff plates have wide and shallow
# basins, like the Ganges, and weak ones narrow and deep basins, like that of the
# Apennines (Watts, 1992).
#
# ## 5. Fold or thicken?
#
# Look at panel (a) again. The highest ground of the coldest model is not its mountain
# belt. It is on the swells, 150 km away, and the belt stands at the bottom of a valley
# between them. This plate is on the point of folding.
#
# An elastic plate folds without any load when it is pushed harder than
#
# $$N_c = 2\sqrt{D\,\rho_m g} ,$$
#
# and short of that, a push $N$ makes waves of the width in which it would fold
# $1/(1 - N/N_c)$ times as deep as the load alone does. A plate that is being shortened is
# pushed with all of its strength. So the envelope can answer the question of this
# section by itself: is the strength of a plate more than its stiffness can bear?

# %%
moho = np.arange(400, 901, 12.5)
fig, a = plt.subplots(figsize=(4.9, 2.9))
a.axvspan(500, 650, color="0.9", zorder=0)
a.text(575, 0.06, "models of Toussaint et al.\nthat fold", ha="center")
ratio = {}
for faster, ls, name in ((1, "-", "5 mm/yr across 400 km"), (10, "--", "ten times as fast")):
    ratio[faster] = np.array([(q := predict(t, faster)).force * 1e12
                              / FL.critical_push(FL.rigidity(q.elastic_km)) for t in moho])
    a.plot(moho, ratio[faster], "k", ls=ls, lw=1.6, label=f"from the envelope, {name}")
for t, r in runs.items():
    measured = r.steps[-1]["force_tn_m"] * 1e12 / FL.critical_push(bent[t].D)
    a.plot(t, measured, "o", color=COLOUR[t], ms=8, label="the four models" if t == COLDEST else None)
    print(f"Moho at {t} °C: pushed with {100 * measured:3.0f} % of what folds the plate; "
          f"waves are {1 / (1 - measured):4.1f} times as deep as without a push")
a.axhline(1.0, color="0.5", lw=0.8)
a.set(xlabel="temperature at the Moho (°C)", ylabel="strength / push that folds",
      xlim=(400, 900), ylim=(0, 1.35))
a.grid(alpha=0.3)
a.legend(frameon=False, loc="upper right")
plotting.finish(fig)

near = moho[ratio[1] > 0.85]
print(f"\nfrom the envelope, within 15 % of folding: Moho between {near.min():.0f} and {near.max():.0f} °C")
assert ratio[1][moho == 700][0] < 0.5 and 0.9 < ratio[1].max() < 1.05
assert 480 < moho[ratio[1].argmax()] < 530

# %% [markdown]
# Up to a Moho temperature of some 560 °C a plate is about as strong as it takes to fold
# it. Then the mantle drops out and takes the strength along, and what is left is still
# rather stiff for its strength: such a plate shortens long before it can fold. **Cold
# plates fold and hot plates thicken**, and the change comes within a hundred degrees.
# (The four models scatter about the curve. $N_c$ goes with the elastic thickness to the
# power of 1.5, so three kilometres more or less in section 4 show here.)
#
# Toussaint et al. (2004) let models of whole continents collide and sorted the results
# by the same two things, the temperature at the Moho and the speed. Theirs fold when the
# Moho is at 500 to 650 °C and thicken above that. They were made to converge much faster
# than the ones here, at centimetres a year, and the dashed curve shows what speed does:
# rock that creeps is stronger then, and the change moves to hotter plates. Below 550 °C
# and above some 5 cm/yr their plates find a third way, and one slides under the other.
# This box has no such option. It has no old plate boundary to slide on, and its walls
# are only 400 km apart.
#
# ## 6. The plates of Canada and India
#
# What is known about real plates? Their stiffness shows in the gravity field, which
# tells how the roots of the topography are spread out, and their temperature in the heat
# that flows out of them. In western Canada both have been measured. The Moho of the
# Cordillera is at 800–850 °C and that of the shield next to it at about 450 °C (Hyndman,
# 2019), and the elastic thickness goes from 20–40 km on the one side to 100 km and more
# on the other (Flück et al., 2003).

# %%
curve = np.array([predict(t).elastic_km for t in moho])
sheets = np.array([predict(t).layers.sum() for t in moho])
fig, a = plt.subplots(figsize=(4.9, 2.9))
for (t0, t1), (e0, e1), name, where in (((800, 850), (20, 40), "Cordillera", 47),
                                        ((430, 470), (100, 140), "Canadian Shield", 150)):
    a.fill_between([t0, t1], e0, e1, color="C4", alpha=0.35, lw=0)
    a.text(0.5 * (t0 + t1), where, name, ha="center")
a.semilogy(moho, sheets, "0.55", lw=1.4, ls="--", label="all strong layers in one piece")
a.plot(moho, curve, "k-", lw=1.6, label="strong layers that slide on each other")
for t in MOHO_C:
    a.plot(t, bent[t].elastic_km, "o", color=COLOUR[t], ms=8,
           label="the four models" if t == COLDEST else None)
a.set(xlabel="temperature at the Moho (°C)", ylabel="elastic thickness (km)",
      xlim=(390, 910), ylim=(4, 240))
a.set_yticks([5, 10, 20, 50, 100, 200], labels=["5", "10", "20", "50", "100", "200"])
a.grid(alpha=0.3, which="both")
a.legend(frameon=False, loc="lower left")
plotting.finish(fig)

print(f"from cold to hot the elastic thickness falls by a factor of "
      f"{bent[COLDEST].elastic_km / bent[HOTTEST].elastic_km:.1f} in the models and of {120 / 30:.0f} in Canada")
print(f"in one piece, the strong layers of the coldest plate would make {plates[COLDEST].layers.sum():.0f} km")

# %% [markdown]
# The trend is the same, by the same factor of four or five. The numbers are not. Every
# plate of this notebook is about four times thinner than its counterpart in Canada.
#
# There are three reasons, and each says something about elastic thickness. The
# lithosphere of the shield reaches down to 200–250 km (Hyndman, 2019), and that of the
# coldest plate here to 126, with the same temperature at the Moho. The mantle under the
# shield is cold and strong to a greater depth. Then, the layers of a quiet continent may
# be welded to each other and bend as one. In these models the weak base of each layer
# lets the next one slide, which costs up to half of the thickness (dashed line against
# full line). And a plate that is being shortened has spent its strength already. All
# that is strong in it is about to break, and little is left to resist a bend. Burov &
# Diament (1995) worked this out for real belts and found that a large one takes 30 to
# 80 % off the elastic thickness of the plate that it bends.
#
# India shows it on the way into the Himalaya. In the foreland its elastic thickness is
# 40 to 100 km, and under the plateau of Tibet, where the crust is thick and hot, it is
# below 20 (Jordan & Watts, 2005).
#
# ## What this leaves out
#
# * **A plate that goes under.** Real cold plates do not fold for long. They slide under
#   their neighbour along the boundary that brought them together.
# * **The weight of cold rock.** Density depends on the rock alone here. The thickened
#   mantle of a cold plate would be heavy enough to sink, and at Moho temperatures above
#   800 °C Toussaint et al. (2004) see the mantle lithosphere drip off.
# * **Melt.** The lower crust of the hottest plate is above its solidus from the start.
#   T19 lets it melt.
#
# ## Extend this
#
# * Pull the coldest plate instead of pushing it (`mode="extension"`). Work out its elastic
#   thickness first; `predict` needs one word changed. Is it stiffer or softer than the
#   pushed one, and does the fit to its surface agree?
# * Give the coldest plate twice the room (`width_km=800`, `nx=256`, and walls twice as
#   fast, `rate_cm_yr=0.5`, for 80 steps). Do the swells stay where they are? Does another
#   trough appear beyond them, and are the waves as wide as $2\pi\,(D/\rho_m g)^{1/4}$ says?
# * Make the crust 45 km thick and draw the curve of section 5 again. For which plates is
#   the strength more than what folds them? Run one of those and measure its ratio as in
#   section 5. Is the plate stiffer than its envelope said?
#
# **Next:** T19 starts from a plateau that is thick and hot already, and lets its crust
# melt.
#
# ## References
#
# Burov, E. B., & Diament, M. (1995). The effective elastic thickness (Te) of continental
# lithosphere: What does it really mean? *Journal of Geophysical Research*, 100(B3),
# 3905–3927. https://doi.org/10.1029/94JB02770
#
# Flück, P., Hyndman, R. D., & Lowe, C. (2003). Effective elastic thickness Te of the
# lithosphere in western Canada. *Journal of Geophysical Research*, 108(B9), 2430.
# https://doi.org/10.1029/2002JB002201
#
# Hyndman, R. D. (2019). Mountain building orogeny in precollision hot backarcs: North
# American Cordillera, India-Tibet, and Grenville Province. *Journal of Geophysical
# Research: Solid Earth*, 124(2), 2057–2079. https://doi.org/10.1029/2018JB016697
#
# Jordan, T. A., & Watts, A. B. (2005). Gravity anomalies, flexure and the elastic
# thickness structure of the India–Eurasia collisional system. *Earth and Planetary
# Science Letters*, 236(3–4), 732–750. https://doi.org/10.1016/j.epsl.2005.05.036
#
# Toussaint, G., Burov, E., & Jolivet, L. (2004). Continental plate collision: Unstable
# vs. stable slab dynamics. *Geology*, 32(1), 33–36. https://doi.org/10.1130/G19883.1
#
# Watts, A. B. (1992). The effective elastic thickness of the lithosphere and the evolution
# of foreland basins. *Basin Research*, 4(3–4), 169–178.
# https://doi.org/10.1111/j.1365-2117.1992.tb00043.x
