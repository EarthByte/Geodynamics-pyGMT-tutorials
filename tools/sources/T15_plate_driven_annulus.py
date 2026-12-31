# %% [markdown]
# # T15 — Plates that drive a mantle: 250 million years in one slice
#
# **Part 4, the mantle.**
#
# The mantle of T14 kept the pattern that it was given, for longer than the Earth is
# old. The pattern of the real one is given by its plates. They cool at the surface, sink
# at the trenches, and by now some of them have reached the core. Where they went down is
# known from plate reconstructions, and how deep they are from seismology.
#
# On the surface of T14 rock slid wherever the flow took it. Here plates lie on it, and they move as
# Müller et al. (2022) have reconstructed them. The model starts 250 million years ago with a mantle
# that has no slabs in it, and what is there today, the plates have put there. Three questions follow. Does
# the model treat a moving plate correctly? How viscous does the mantle have to be for its
# slabs to sink as fast as geology says? And do slabs sink straight down?
#
# ## Learning objectives
#
# 1. Read plate velocities along a great circle with pyGPlates, and choose a circle that
#    leaves little of the motion out.
# 2. Read ridges, trenches and vanished oceans off a diagram of angle against age.
# 3. Convert between centimetres per year and the units of a convection model.
# 4. Test a plate-driven model against the cooling of a half-space.
# 5. Estimate the viscosity of the mantle from the speed of slabs, and say what the
#    estimate rests on.
#
# ## Prerequisites and runtime
#
# * T14 (the annulus).
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container), which carries pyGPlates and the reconstruction.
# * **Runtime: about 5 minutes** on two cores.

# %%
# === USER CONFIGURATION ===
POLE = (30.0, 300.0)                 # pole of the slice: latitude and longitude, °
START = 250                          # age at which the model starts, Ma
VISCOSITY = (1e23, 3e22, 1e22)       # of the whole mantle, Pa s
NCELLS, NLAYERS, REFINE = 256, 48, 4 # cells around and across; thickest layer over thinnest
INTERIOR = 0.53                      # temperature inside at the start: 1600 K, between 273 and 2773 K

# %%
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import pygmt

sys.path.insert(0, "..")
from geodynkit import annulus as AN, launch, plates as PL, plotting

DRIVER = os.path.join("..", "tools", "gadopt_annulus_case.py")
# The container has the reconstruction there. Set GEODYN_PLATE_DIR to use a copy of your own.
PLATE_DIR = os.environ.get("GEODYN_PLATE_DIR", "/opt/plate-model")
DEPTH_KM = PL.MANTLE["depth"] / 1e3
os.makedirs("runs", exist_ok=True)

# %% [markdown]
# ## 1. A slice is worth the motion that it contains
#
# An annulus is a slice through the Earth along a great circle. It has one direction, and of
# a plate it can take the part of the velocity that points along the slice. What a plate
# does across it is lost. `plates.section` reads both parts from the reconstruction, so the loss
# can be measured before anything is modelled.

# %%
model = PL.load(PLATE_DIR)
print("root-mean-square plate velocity since "
      f"{START} Ma (cm/yr)\n{'circle around':>16} {'along':>7} {'across':>7} {'share of the motion':>20}")
share = {}
east = (POLE[1] + 180) % 360 - 180
ours = f"{abs(POLE[0]):g}° {'NS'[POLE[0] < 0]}, {abs(east):g}° {'EW'[east < 0]}"
for name, pole in (("the North Pole", (90.0, 0.0)), (ours, POLE)):
    look = PL.section(model, np.arange(0, START + 1, 10), np.arange(0.0, 360.0, 5.0), pole)
    along, across = (look.along ** 2).mean(), (look.across ** 2).mean()
    share[name] = along / (along + across)
    print(f"{name:>16} {np.sqrt(along):7.1f} {np.sqrt(across):7.1f} {100 * share[name]:19.0f}%")
assert share[ours] > 0.8 > 0.5 > share["the North Pole"]

# %% [markdown]
# The share is that of the squared velocity. The equator is the obvious slice, and it holds less
# than half of the motion: India and the Pacific have spent much of the time going north. A
# circle around a point in the western Atlantic holds 85 %. It follows the way of the Pacific
# plate and of its predecessors, and that of Africa and Arabia towards Eurasia.
#
# ## 2. A history read along a circle
#
# Now the slice in full, every two million years and every degree. The angle starts in
# southern Africa and grows towards Arabia.

# %%
cut = PL.section(model, np.arange(0, START + 1, 2), np.arange(0.0, 360.0, 1.0), POLE)
edge = PL.boundaries(cut, least=1.0)

fig = pygmt.Figure()
with pygmt.config(FONT_ANNOT_PRIMARY="8p", FONT_LABEL="9p", MAP_FRAME_TYPE="plain", MAP_FRAME_PEN="1p",
                  MAP_TICK_LENGTH_PRIMARY="3p"):
    pygmt.makecpt(cmap="SCM/vik", series=[-12, 12, 0.5], background=True)
    fig.coast(region=[0, 360, -75, 75], projection="Q180/16c", land="gray85", resolution="c",
              area_thresh=10000, frame=["WSne", "xa60f30", "ya30f15"])
    for line in PL.outlines(model, 0.0):
        fig.plot(data=line, pen="0.5p,gray30")
    fig.plot(x=cut.lon, y=cut.lat, fill=cut.along[0], cmap=True, style="c0.16c")
    ticks = [t for t in range(0, 360, 30) if 10 < cut.lon[t] < 350]
    fig.text(x=cut.lon[ticks], y=cut.lat[ticks], text=[f"{t}°" for t in ticks], font="8p,Helvetica-Bold",
             offset="0c/0.35c", fill="white@30", clearance="0.03c/0.03c")
    fig.text(position="TL", text="a", font="11p,Helvetica-Bold", offset="0.15c/-0.15c", fill="white@25")
    fig.shift_origin(yshift="-9.2c")
    fig.grdimage(plotting.to_grid(cut.along, cut.theta_deg, cut.age), region=[0, 360, 0, START],
                 projection="X16c/-8c", cmap=True,
                 frame=["WSne", "xa30f10+langle along the slice (°)", "ya50f10+lage (Ma)"])
    for here, colour in ((edge.rate < 0, "black"), (edge.rate > 0, "white")):
        fig.plot(x=edge.theta_deg[here], y=edge.age[here], style="c0.07c", fill=colour, pen="0.1p,black")
    if POLE == (30.0, 300.0):                          # the names belong to this slice
        fig.text(x=[190, 150, 250, 85, 338, 301], y=[20, 120, 135, 60, 60, 66],
                 text=["Pacific", "Izanagi", "Phoenix", "Eurasia", "Africa", "S. Am."],
                 font="8p,Helvetica-Bold", fill="white@35", clearance="0.05c/0.05c")
    fig.text(position="TL", text="b", font="11p,Helvetica-Bold", offset="0.15c/-0.15c", fill="white@25")
    with pygmt.config(**plotting.bar_fonts(9)):
        fig.colorbar(position="JBC+w9c/0.3c+h+o0c/1.1c+e", frame="xa4f2+lvelocity along the slice (cm/yr)")
fig.show()

# %% [markdown]
# (a) The slice on today's plates, coloured by the velocity along it: red towards larger angles,
# blue towards smaller ones. (b) The same velocity back to 250 Ma. Black dots are trenches,
# white dots ridges.
#
# A diagram like this is quickly read. Where red lies to the left of blue, plates meet, and
# where blue lies to the left of red, they part. A boundary that leans moves with time.
#
# * The trench near 120° has been there all the time, off northeastern Asia. First the
#   Izanagi plate went down in it, for 200 million years and at up to 20 cm/yr. The ridge
#   between Izanagi and the Pacific plate came closer and closer, and at 55 Ma it was gone
#   down the trench as well. A whole ocean plate has vanished. Seton et al. (2015) connect
#   this event with the change in plate motions around the world at that time.
# * The trench near 285° is that of the southern Andes and the Antarctic Peninsula. It
#   swallowed the Phoenix plate.
# * Between 40° and 55° Africa and Arabia close the Tethys, an ocean that is the Zagros
#   mountains now.
# * The ridge that appears near 305° at 125 Ma is the South Atlantic opening.
#
# ## 3. From centimetres a year to the model
#
# The model has no units. Its velocities are multiples of $\kappa/L$ and its times of
# $L^2/\kappa$, with the depth of the mantle $L = 2890$ km and $\kappa = 10^{-6}$ m²/s. The
# viscosity comes in through the Rayleigh number (`plates.MANTLE` has the other properties).
#
# One thing has to be taken out of the velocities first. Averaged around the circle they are
# not zero, and as the base slips freely, that average would spin the whole mantle. On the
# sphere it cannot, because the plates on the other side of the slice hold it back. So the
# average is subtracted, at every age. Plates meet and part as fast as before.

# %%
spin = cut.along.mean(axis=1)
drive = cut.along - spin[:, None]
order = np.argsort(-cut.age)                       # the model runs forwards
np.savez("runs/plates.npz", theta_deg=cut.theta_deg, time=PL.model_time(START - cut.age[order]),
         velocity=PL.model_velocity(drive[order]))

print(f"  1 cm/yr is {PL.model_velocity(1.0):.0f}, {START} Myr are {PL.model_time(START):.2e}")
print(f"  the plates' common motion along the slice: up to {np.abs(spin).max():.1f} cm/yr, "
      f"{np.degrees(np.trapezoid(spin, cut.age) * 10 / 6371):+.0f}° in all")
print("\nviscosity (Pa s)   Rayleigh number")
for eta in VISCOSITY:
    print(f"{eta:16.0e}   {PL.rayleigh(eta):15.2e}")

# %% [markdown]
# ## 4. A plate with a known answer
#
# Before the model gets the plates of the Earth, it gets four that are easier: two ridges and two
# trenches, a quarter of the circle apart, and 5 cm/yr everywhere. A plate that leaves a
# ridge at velocity $v$ is $t = x/v$ old at a distance $x$. It cools from above like a
# half-space (T01), and its heat flow is
#
# $$q = \frac{T_i}{\sqrt{\pi\,t}}$$
#
# in the units of the model, with $T_i$ the temperature underneath. In the model a velocity
# cannot jump from one side of a ridge to the other. It changes over a few degrees, and new
# plate forms over that width. The law stays exact if the age is taken as
# $t = \int_0^x u\,dx'\,/\,u^2$, which is $x/v$ again where the velocity $u$ is constant.
#
# For the test the whole mantle starts as hot as its base, so that $T_i = 1$ everywhere, and
# it has no buoyancy ($Ra = 0$). In 250 million years every plate is renewed.

# %%
angle = np.arange(0.0, 360.0, 0.5)
wave = np.sin(2.0 * np.radians(angle))             # positive after the ridges at 0° and 180°
u = PL.model_velocity(5.0) * np.tanh(wave / np.sin(np.radians(4.0)))
np.savez("runs/four_plates.npz", theta_deg=angle, time=0.0, velocity=u)
four = launch.launch_all(DRIVER, {"four plates, 128": dict(ncells=128, nlayers=32),
                                  "four plates, 256": dict(ncells=NCELLS, nlayers=NLAYERS)},
                         plates="runs/four_plates.npz", ra=0, refine=REFINE, time=PL.model_time(START),
                         start="mixed", interior=1.0, layer=0.03, amplitude=0)

x = np.radians(angle) * AN.RMAX
carried = np.concatenate([[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * np.diff(x))])
plate = (angle % 1 == 0) & (angle >= 1) & (angle <= 84)
age = carried[plate] / u[plate] ** 2
fig, a = plt.subplots(figsize=(4.9, 2.7))
for r, mark in zip(four.values(), ("C1o", "ko")):
    q = r.fields["heat_flow_top"][angle[plate].astype(int)]
    ratio = q * np.sqrt(np.pi * age)
    a.plot(age / PL.model_time(1.0), q, mark, ms=3.5, label=f"{r.result['ncells']} by {r.result['nlayers']} cells")
    print(f"{r.result['ncells']:4d} cells around, heat flow over that of the half-space: " + ", ".join(
        f"{np.interp(PL.model_time(m), age, ratio):.3f} at {m} Myr" for m in (10, 30, 100, 180)))
old = np.linspace(4.0, 190.0, 200)
a.plot(old, 1.0 / np.sqrt(np.pi * PL.model_time(old)), "C3", lw=1.5, label="cooling half-space")
a.set(xlabel="age of the plate (Myr)", ylabel="heat flow at the surface", xlim=(0, 190), ylim=(0, None))
a.legend(frameon=False)
a.grid(alpha=0.3)
plotting.finish(fig)
assert np.all(np.abs(ratio[age > PL.model_time(10.0)] - 1) < 0.06)

# %% [markdown]
# The heat flow follows the law to within a few percent, and the two meshes agree. The old
# plate gives off a little less than the law says, because the half-space moves as one,
# whereas in the mantle the rock below a plate lags behind it.
#
# ## 5. The mantle that the plates make
#
# Now the plates of section 2, from 250 Ma to today. The mantle starts at 1600 K, with a cold
# layer at the surface and a hot one at the base. Three models differ in viscosity. A fourth has
# no buoyancy at all, so that its rock goes only where the plates push it.

# %%
TIMES = np.arange(10, START, 10)                   # Myr after the start
cases = {f"{eta:.0e} Pa s".replace("e+", "e"): dict(ra=PL.rayleigh(eta)) for eta in VISCOSITY}
cases["no buoyancy"] = dict(ra=0)
runs = launch.launch_all(DRIVER, {f"plates, {name}": case for name, case in cases.items()},
                         plates="runs/plates.npz", ncells=NCELLS, nlayers=NLAYERS, refine=REFINE,
                         time=PL.model_time(START), keep_at=[float(PL.model_time(t)) for t in TIMES],
                         start="mixed", interior=INTERIOR, layer=0.03, amplitude=0)
runs = {name: runs[f"plates, {name}"] for name in cases}


def state(run, myr):
    """The fields of a run, `myr` after the start."""
    return run.fields if myr == START else run.states[run.kept[int(np.flatnonzero(TIMES == myr)[0])]]


first = runs["1e23 Pa s"]
theta, radius = first.fields["theta_deg"], first.fields["radius"]
SHOWN = (50, 90, 130, 170, 210, 250)
fig = plotting.annulus_panels([state(first, t)["temperature"] for t in SHOWN], theta, radius,
                              stamps=[[letter, f"{START - t} Ma" if t < START else "today"]
                                      for letter, t in zip("abcdef", SHOWN)],
                              columns=3, width_cm=5.0, series=[0, 1, 0.02], angles="a90f30")
fig.show()

# %% [markdown]
# The model with a viscosity of $10^{23}$ Pa s, seen from above the pole of the slice, with
# southern Africa at the right. Blue is cold. The slab at the upper left is that of
# northeastern Asia, the one at the bottom right that of the southern Andes. Each grows from its
# trench and goes on sinking after the plate behind it has changed. Hot rock leaves the base in
# between, away from the slabs.
#
# ## 6. How fast does a slab sink?
#
# The first slab goes down into a mantle without any, so its tip is easy to follow: it is the
# deepest rock that is clearly colder than the inside.

# %%
depth = (AN.RMAX - radius) * DEPTH_KM


def tip(fields):
    """Depth (km) of the deepest rock that is 250 K colder than the inside was."""
    return depth[(fields["temperature"] < INTERIOR - 0.1).any(axis=1)].max()


def power(name, up, down):
    """The name of a run with the power of ten raised, 3e22 as 3 × 10²², by the marks for up and down again."""
    digit, _, rest = name.partition("e")
    exponent, _, unit = rest.partition(" ")
    return f"{digit} × 10{up}{exponent}{down} {unit}".removeprefix("1 × ") if digit.isdigit() else name


when = np.append(TIMES, START)
tips = {name: np.array([tip(state(r, t)) for t in when]) for name, r in runs.items()}
speed = {}
fig, a = plt.subplots(figsize=(4.9, 2.8))
for (name, d), colour in zip(tips.items(), ("k", "C0", "C1", "0.6")):
    a.plot(when, d, "o-", color=colour, ms=3.5, lw=1.3, label=power(name, "$^{", "}$"))
    deep = (d > 660) & (d < 2500)
    speed[name] = np.polyfit(when[deep], d[deep], 1)[0] / 10.0
t = np.array([0.0, 300.0])
a.fill_between(t, 9.0 * t, 15.0 * t, color="C2", alpha=0.18, lw=0, label="1.2 ± 0.3 cm/yr")
a.set(xlabel="time since the start (Myr)", ylabel="depth of the slab's tip (km)", xlim=(0, START), ylim=(2890, 0))
a.legend(frameon=False, loc="upper right")
a.grid(alpha=0.3)
plotting.finish(fig)
print("speed of the tip between 660 and 2500 km")
for name, v in speed.items():
    print(f"  {name:<12} {v:4.1f} cm/yr")
assert speed["1e22 Pa s"] > speed["3e22 Pa s"] > speed["1e23 Pa s"] > speed["no buoyancy"]

# %% [markdown]
# Geology has a number for this. Divide the depth at which a slab is seen today by the time
# since it went down, and for the lower mantle you get 1.2 ± 0.3 cm/yr (van der Meer et al.,
# 2010) or 1.3 ± 0.3 cm/yr (Butterworth et al., 2014). The model gets there with a viscosity
# near $10^{23}$ Pa s. At $3 \times 10^{22}$ its slab falls more than twice as fast, and at
# $10^{22}$ five times.
#
# Is that the viscosity of the mantle, then? Look at the model without buoyancy first. Its
# slab weighs nothing and sinks as fast as the one at $10^{23}$. The plates push it down. Two
# of them meet at the trench, and what they carry there has to go somewhere. At $10^{23}$ Pa s
# the weight of a slab adds little to that, and at a higher viscosity it would add nothing. So
# **the speed of the slabs gives a lower limit.** This mantle cannot be much less viscous than
# $10^{23}$ Pa s. How much more viscous it is, the speed does not tell.
#
# Nor does the number carry over to the Earth as it is. Čížková et al. (2012) found 3 to
# 4 × $10^{22}$ Pa s for the lower mantle from the same speed. In a slice, slabs go on for ever
# in the third direction and rock cannot flow around them, so the plates push harder than
# on a sphere. And the slabs are too heavy at depth, where rock expands less with
# temperature than the constant value in `plates.MANTLE` says.
#
# ## 7. Do slabs sink straight down?
#
# If they did, a map of the slabs would be a map of old trenches, and the depth of a slab
# would give its age. Van der Meer et al. (2010) used this to find the longitude at which
# continents once were. The model can check it, because it knows both the slabs and the trenches.
#
# Lay the angle out as a straight line. A trench that was active $t$ million years ago gets a
# dot at the depth that rock reaches in that time with the speed of section 6. If the slabs
# sank straight down, they would lie on these dots.

# %%
trench = edge.rate < -2.0


def dots(fig, i):
    """Trenches at the depth that a slab from there would have reached straight down."""
    v = speed[list(runs)[i]]
    fig.plot(x=edge.theta_deg[trench], y=10.0 * v * edge.age[trench], style="c0.05c", fill="black")


fig = plotting.field_stack(
    [r.fields["temperature"][::-1] for r in runs.values()], theta, depth[::-1],
    stamps=[f"{letter}  {power(name, '@+', '@+')}" for letter, name in zip("abcd", runs)], kind="temperature",
    series=[0, 1, 0.02], each=dots, width_cm=16.0, height_cm=3.0, xlabel="angle along the slice (°)",
    stamp_colour="black")
fig.show()

slabs = {"northeastern Asia": ((85, 140), (110, 140), -1), "southern Andes": ((285, 320), (280, 290), 1)}
print("1e23 Pa s: distance of the slab from the trench that it came from, towards the overriding plate (km)")
print(f"{'depth (km)':>12} {'went down (Ma)':>15} " + " ".join(f"{name:>18}" for name in slabs))
now, v, landward = first.fields["temperature"][:, :-1], speed["1e23 Pa s"], {}
for d in (600, 1000, 1400, 1800, 2200):
    k, went = int(np.argmin(np.abs(depth - d))), d / (10.0 * v)
    line = f"{d:12d} {went:15.0f} "
    for name, ((lo, hi), (near, far), side) in slabs.items():
        coldest = lo + int(np.argmin(now[k, lo:hi]))
        there = trench & (np.abs(edge.age - went) <= 4) & (edge.theta_deg > near) & (edge.theta_deg < far)
        landward[name, d] = side * np.radians(coldest - edge.theta_deg[there].mean()) * radius[k] * DEPTH_KM
        line += f"{landward[name, d]:18.0f} "
    print(line)
assert all(km > 300 for km in landward.values())

# %% [markdown]
# Most dots have cold rock nearby, but not on them. The two great slabs of (a) lie 500 to
# 2000 km away from their trenches, under the plate that overrides them. Under Asia the
# distance grows with depth. The plate that goes down is faster than the one above, and it
# drags along what lies between them.
#
# The depths are off as well. The dots assume one speed, and slabs slow down when they come
# near the base, where they spread out and pile up.
#
# Peng & Liu (2022) come to the same conclusion with global models: their slabs drift sideways
# by up to 6000 km on the way down. A slab in the deep mantle is a witness of a trench, but
# not of its longitude.
#
# ## What this leaves out
#
# * **The third dimension.** 15 % of the motion crosses the slice, more at some times than
#   at others, and the way around a slab is closed.
# * **A viscosity that varies.** Upper mantle, slabs and plates differ from the lower mantle by
#   orders of magnitude. Here the plates are stiff only because their velocity is given.
# * **Trenches with one plate going down.** The model takes the cold rock of both.
# * **The time before 250 Ma.** The first slabs meet a mantle that has none.
#
# None of this is a change of method. Global models with these ingredients (Bower et al., 2013, for
# one) read the same kind of reconstruction, and G-ADOPT drives a three-dimensional shell with
# it as well. They are compared with what seismologists see.
#
# ## Extend this
#
# * Take the equator, `POLE = (90, 0)`. The angle is then the longitude. Which trenches do
#   you meet, and are there slabs under them today? (The windows in `slabs`, in section 7,
#   belong to the old slice.)
# * Rock deep in the mantle expands about half as much with temperature as assumed here. Which
#   viscosity gives the slabs the same speed then? (No new model is needed.)
# * Leave the spin in (`velocity=PL.model_velocity(cut.along[order])`). How far do the slabs move,
#   and which way?
# * Start at 400 Ma (`START = 400`, every five million years is enough). Is the mantle of today a
#   different one?
#
# **Next:** Part 5 leaves the mantle and goes back to its lid: T16 thickens a crust and waits.
#
# ## References
#
# Bower, D. J., Gurnis, M., & Seton, M. (2013). Lower mantle structure from
# paleogeographically constrained dynamic Earth models. *Geochemistry, Geophysics,
# Geosystems*, 14(1), 44–63. https://doi.org/10.1029/2012GC004267
#
# Butterworth, N. P., Talsma, A. S., Müller, R. D., Seton, M., Bunge, H.-P., Schuberth, B. S. A.,
# Shephard, G. E., & Heine, C. (2014). Geological, tomographic, kinematic and geodynamic
# constraints on the dynamics of sinking slabs. *Journal of Geodynamics*, 73, 1–13.
# https://doi.org/10.1016/j.jog.2013.10.006
#
# Čížková, H., van den Berg, A. P., Spakman, W., & Matyska, C. (2012). The viscosity of
# Earth's lower mantle inferred from sinking speed of subducted lithosphere. *Physics of the
# Earth and Planetary Interiors*, 200–201, 56–62. https://doi.org/10.1016/j.pepi.2012.02.010
#
# Müller, R. D., Flament, N., Cannon, J., Tetley, M. G., Williams, S. E., Cao, X., Bodur, Ö. F.,
# Zahirovic, S., & Merdith, A. (2022). A tectonic-rules-based mantle reference frame since 1
# billion years ago – implications for supercontinent cycles and plate–mantle system
# evolution. *Solid Earth*, 13(7), 1127–1159. https://doi.org/10.5194/se-13-1127-2022
#
# Peng, D., & Liu, L. (2022). Quantifying slab sinking rates using global geodynamic models
# with data-assimilation. *Earth-Science Reviews*, 230, 104039.
# https://doi.org/10.1016/j.earscirev.2022.104039
#
# Seton, M., Flament, N., Whittaker, J., Müller, R. D., Gurnis, M., & Bower, D. J. (2015). Ridge
# subduction sparked reorganization of the Pacific plate-mantle system 60–50 million years
# ago. *Geophysical Research Letters*, 42(6), 1732–1740. https://doi.org/10.1002/2015GL063057
#
# van der Meer, D. G., Spakman, W., van Hinsbergen, D. J. J., Amaru, M. L., & Torsvik, T. H.
# (2010). Towards absolute plate motions constrained by lower-mantle slab remnants. *Nature
# Geoscience*, 3(1), 36–40. https://doi.org/10.1038/ngeo708
