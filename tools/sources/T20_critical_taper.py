# %% [markdown]
# # T20 — Sand in front of a bulldozer: the slope that a mountain front chooses
#
# **Part 5, mountain belts.**
#
# T13 and T18 squeezed whole plates. Many mountain fronts are made with less effort. Where a
# plate sinks, the sediment on it is scraped off and piles up, like snow in front of a plough.
# What grows is a wedge: thick at the back, thin at the front, with a surface that slopes gently
# towards the front. Off the coast of Cascadia the slope is between 1 and 6.5 degrees
# (Watt & Brothers, 2020). Why not 20, and why not none?
#
# Davis et al. (1983) found the answer in the friction of sand. It has two numbers in it, one for
# the sand and one for the base that it slides on, and nothing else: no temperature, no
# viscosity, no speed and no size. A box on a table can therefore stand for a mountain front, and
# geologists have shovelled sand in such boxes for more than a century. This notebook has
# a box of its own. It is a small finite-element code, fast enough to build a dozen
# wedges in a few minutes, and what they do can be tested against an exact solution.
#
# ## Learning objectives
#
# 1. Derive the slope of a wedge from the forces on a slice of it, and say why its size is not in
#    the answer.
# 2. Explain what "critical" means: a wedge that is flatter breaks, one that is steeper rides along.
# 3. Say how a flow solver can deal with sand, and how to check that it does.
# 4. Predict how a wedge widens with time, and what erosion changes and what it does not.
# 5. Read off a mountain front how much weaker its fault is than its rock.
#
# ## Prerequisites and runtime
#
# * T04 (Stokes flow) and T09 (rock that breaks).
# * Runs in
#   [the conda environment](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-conda-environment): NumPy, SciPy and pyGMT.
# * **Runtime: about 3 minutes** on two cores. The experiments share the cores among them, so
#   more cores are faster.

# %%
# === USER CONFIGURATION ===
FRICTION = 30.0                 # friction angle of the sand, in degrees
BASES = (5, 10, 15, 20, 25)     # ... and of the sheet under it, one experiment for each
SHOWN = 10                      # the one of them that section 4 follows
UNTIL = 20.0                    # how far the sheet is pulled, in thicknesses of the layer
CELLS = 4, 8                    # to a thickness: along the box, and over the layer
RAINY, RAIN = 15, 0.1           # the one that section 6 puts in the rain, and what the rain takes off: this
                                # fraction of the height for each thickness that the sheet moves

# %%
import sys

import matplotlib.pyplot as plt
import numpy as np
import pygmt
import xarray as xr
from scipy.optimize import brentq

sys.path.insert(0, "..")
from geodynkit import launch, plotting, sandbox

tan = lambda degrees: np.tan(np.radians(degrees))  # noqa: E731
SLOPE = {base: sandbox.critical_slope(FRICTION, base) for base in BASES}
COLOUR = dict(zip(BASES, plotting.LINES))

# %% [markdown]
# ## 1. The forces on a slice
#
# Cut the wedge into upright slices. Each is pushed from behind with a force $F$ and pushes the
# next one, and what gets lost on the way is friction on the base. That is the weight of the
# slice times the friction coefficient $\mu_b$. With $h$ for the height, and forces in units of
# density times gravity,
#
# $$\frac{dF}{dx} = -\mu_b\,h .$$
#
# How large can $F$ be? Sand breaks when the horizontal stress is $K$ times the weight above,
# with $K = (1 + \sin\varphi)/(1 - \sin\varphi)$ (Rankine, 1857). For a friction angle
# $\varphi$ of 30° that is 3. The weight above grows with depth, so a slice can pass on no more than
# $F = \tfrac12 K h^2$. Let every slice of a wedge be at that limit. Then $dF/dx = K h\,dh/dx$, and
#
# $$-\frac{dh}{dx} = \tan\alpha = \frac{\mu_b}{K} .$$
#
# The height has dropped out. The slope is the same everywhere, for a heap of sand as for a
# mountain belt.
#
# This is not quite exact, because friction on the base tilts the stress in the sand. Dahlen (1984)
# solved the problem in full, for a base that may dip towards the back by an angle $\beta$.
# `sandbox.critical_slope` is that solution.

# %%
K = (1 + np.sin(np.radians(FRICTION))) / (1 - np.sin(np.radians(FRICTION)))
print("friction angle of the base " + "".join(f"{base:8d}" for base in BASES))
print("slope, slice by slice      " + "".join(f"{np.degrees(np.arctan(tan(base) / K)):8.2f}" for base in BASES))
print("slope, exact               " + "".join(f"{SLOPE[base]:8.2f}" for base in BASES))
published = sandbox.critical_slope(31, 14)
print(f"friction angles of 31 and 14 degrees: {published:.1f}. Buiter et al. (2016) give 4.8")
assert abs(published - 4.8) < 0.1

fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5), width_ratios=(1.25, 1))
a.fill([0, 10, 0], [0, 0, 3.4], color="#ecd19c", ec="k", lw=1)
a.fill([4, 5.4, 5.4, 4], [0, 0, 3.4 * 0.46, 3.4 * 0.6], color="#aa7042", ec="k", lw=1)
a.plot([0, 0], [0, 4.2], "k", lw=4)
a.plot([-0.4, 11.6], [0, 0], "k", lw=1.5)
arrow = dict(arrowstyle="-|>", lw=1.8, color="k")
a.annotate("", (4.0, 0.95), (2.3, 0.95), arrowprops=arrow)
a.annotate("", (5.4, 0.45), (6.7, 0.45), arrowprops=arrow)
a.annotate("", (3.6, -0.42), (5.8, -0.42), arrowprops=arrow)
a.annotate("", (8.0, -0.95), (11.0, -0.95), arrowprops=dict(arrow, color="0.45"))
for x, y, word in ((2.15, 1.2, "$F$"), (6.0, 0.7, "$F + dF$"), (3.3, -0.5, "$\\mu_b h$"), (8.5, 0.12, "$\\alpha$"),
                   (0.3, 3.75, "wall"), (4.45, 0.9, "$h$")):
    a.text(x, y, word, fontsize=11, ha="right" if word == "$\\mu_b h$" else "left")
a.text(7.8, -1.05, "pull", fontsize=11, ha="right", color="0.45")
a.set(xlim=(-0.6, 11.8), ylim=(-1.4, 4.4), aspect="equal")
a.axis("off")
base = np.linspace(0, FRICTION - 0.5, 200)
for dip, style in ((0, "-"), (3, "--"), (6, ":")):
    b.plot(base, [sandbox.critical_slope(FRICTION, value, dip) for value in base], "k" + style, label=f"{dip}°")
b.axhline(0, color="0.7", lw=0.8)
b.set(xlabel="friction angle of the base (degrees)", ylabel="slope of the surface (degrees)", xlim=(0, 30), ylim=(-7, 16))
b.legend(title="dip of the base", fontsize=9, frameon=False)
plotting.letter([a, b])
plotting.finish(fig)

# %% [markdown]
# On a rough base wedges are steep, on a slippery one they are flat. If the base dips, it does part of
# the work, because the sand gets thicker towards the back even under a level surface. Where the slope
# comes out negative, that alone is more than enough.
#
# What if a wedge does not have this slope? If it is flatter, the sand at the back cannot pass
# on the push that the rest needs. It breaks, and gets thicker, and so the slope grows. If it is
# steeper, all slices can pass on what they have to, and the wedge rides along undisturbed. The slope
# in between is called critical, and the angle between surface and base the **critical taper**.
# [`course/explore.ipynb`](../course/explore.ipynb) has it with sliders.
#
# ## 2. A flow solver for sand
#
# To a flow solver, sand is a fluid with a strange viscosity. Where it deforms, the
# stress is as large as its strength, which is the pressure times $\sin\varphi$, and the viscosity is
# that stress over twice the strain rate. Where it does not deform, the viscosity is just large.
# Nobody knows beforehand which is where, so the equations are solved in sweeps, and each sweep takes
# the viscosity from the solution of the last.
#
# T09 left this to G-ADOPT. Here one can look inside: `geodynkit/sandbox.py` is a finite-element code
# of some three hundred lines. Its cells stand in columns that follow the surface of the sand. The wall
# stands still and the sheet under the sand is pulled towards it, as in many real sandboxes.
#
# The first test is one with a known answer. Between smooth walls and on a smooth sheet, sand is
# squeezed evenly, and it has to push back with $\tfrac12 K h^2$.

# %%
for friction in (20, 30, 40):
    box = sandbox.Sandbox(length=4, cells=(16, 8), friction=friction, base=0, damper=0).settle(60, tol=0)
    exact = (1 + np.sin(np.radians(friction))) / (1 - np.sin(np.radians(friction)))
    print(f"friction angle {friction}: K = {2 * box.push:.5f}, exact {exact:.5f}; "
          f"the sheet carries {box.on_base.sum():.6f}, the sand weighs {box.area.sum():.6f}")
    assert abs(2 * box.push / exact - 1) < 1e-4 and abs(box.on_base.sum() - box.area.sum()) < 1e-6

# %% [markdown]
# ## 3. Wedges piled up by hand
#
# The second test is the theory itself. `sandbox.rides` piles up a wedge with a given slope, pushes
# it, and looks at how much of the push arrives near the toe. The wedge does not move for this. One
# flow field is enough to tell whether it is about to ride along or to break.

# %%
near = np.array([0.85, 0.93, 0.98, 1.02, 1.07, 1.15])      # slopes to try, as a fraction of the critical one
with launch.workers() as pool:                             # several at a time, one on each core
    tries = {base: pool.map(sandbox.rides, near * SLOPE[base], [FRICTION] * 6, [base] * 6) for base in BASES}
    arrives = {base: np.array(list(found)) for base, found in tries.items()}

fig, a = plt.subplots(figsize=(6.4, 3.6))
by_hand = {}
print(f"{'base':>5} {'half of the push arrives at':>28} {'theory':>7}")
for base in BASES:
    a.plot(near, arrives[base], "o-", color=COLOUR[base], ms=5, label=f"{base}°")
    k = int(np.argmax(arrives[base] > 0.5))
    share = (0.5 - arrives[base][k - 1]) / (arrives[base][k] - arrives[base][k - 1])
    by_hand[base] = SLOPE[base] * (near[k - 1] + share * (near[k] - near[k - 1]))
    print(f"{base:4d}° {by_hand[base]:27.2f}° {SLOPE[base]:6.2f}°")
    assert arrives[base][2] < 0.5 < arrives[base][3], "it breaks at 0.98 of the critical slope and rides at 1.02"
a.axvline(1, color="k", lw=0.8)
a.set(xlabel="slope of the wedge / critical slope", ylabel="share of the push that arrives at the toe", ylim=(-0.03, 1.03))
a.legend(title="base", fontsize=9, frameon=False, loc="upper left")
plotting.finish(fig)

# %% [markdown]
# Five sheets, and on each of them a wedge with 0.98 of Dahlen's slope breaks and one with 1.02 of it rides
# along.
#
# ## 4. A wedge that builds itself
#
# Now for flat sand. The sheet is pulled under the wall by twenty times the thickness of the layer. If
# the layer is four kilometres thick, that is 80 km of shortening. All six experiments of the rest of the
# notebook start here, one for each sheet and one in the rain, and as many run at a time as
# there are cores.
#
# Nothing in the model tells the sand what slope to have.

# %%
def options(base, slope):
    """A box that the wedge will not fill: a triangle with this slope and all the sand that came, and a margin."""
    length = float(np.ceil(1.2 * np.sqrt(2 * UNTIL / tan(slope)) + 5))
    return dict(friction=FRICTION, base=base, length=length, cells=(int(length * CELLS[0]), CELLS[1]))


stages = UNTIL * np.array([1 / 8, 1 / 4, 1 / 2, 1])
with launch.workers() as pool:
    dry = {base: pool.submit(sandbox.experiment, UNTIL, stages=stages, **options(base, SLOPE[base])) for base in BASES}
    wet = pool.submit(sandbox.experiment, 2 * UNTIL, stages=[2 * UNTIL], rain=RAIN, **options(RAINY, SLOPE[RAINY]))
    dry, wet = {base: run.result() for base, run in dry.items()}, wet.result()

for base, run in dry.items():
    last = run.stages[-1]
    relief = np.trapezoid(last.height - 1, last.x)
    assert abs(relief - UNTIL) < 1e-6, "all the sand that came in is in the wedge"

# %%
LIGHT, DARK, BLUE = (236, 209, 156), (170, 112, 66), (78, 108, 132)
LAYERS = [LIGHT, DARK, LIGHT, DARK, BLUE, DARK, LIGHT, DARK]                    # from the base up
FAILING = [tuple(int(0.45 * c) for c in colour) for colour in LAYERS]           # the same, in the shade


def picture(fig, stage, length, top, cm=0.57):
    """The sand at one stage, drawn to scale: its layers, darkened where it is failing at that moment."""
    x, y = np.arange(0, length + 0.01, 0.02), np.arange(0, top + 0.01, 0.02)
    shown = stage.layers(x, y) + (stage.strain_rate(x, y) > 0.3)
    pygmt.makecpt(cmap=",".join("/".join(map(str, colour)) for colour in LAYERS + FAILING), series=[0, 2, 0.125])
    fig.basemap(region=[0, length, 0, top], projection=f"X{length * cm}c/{top * cm}c", frame=["WSne", "xa5f1", "ya1"])
    fig.grdimage(xr.DataArray(shown, coords={"y": y, "x": x}, dims=("y", "x")), cmap=True, nan_transparent=True)
    fig.plot(x=stage.x, y=stage.height, pen="0.7p,black")


fig = pygmt.Figure()
for i, stage in enumerate(dry[SHOWN].stages):
    if i:
        fig.shift_origin(yshift="-2.45c")
    picture(fig, stage, length=30, top=2.75)
    fig.text(x=30, y=2.75, text=f"{'abcd'[i]}  after {stage.time:g}", justify="RT", offset="-0.2c/-0.1c",
             font="10p,Helvetica-Bold")
fig.text(x=15, y=0, text="distance from the wall, in thicknesses of the layer", justify="CT", offset="0c/-0.75c",
         no_clip=True, font="10p")
fig.show()

# %% [markdown]
# The layers were laid down flat, and the colours are there to follow them. Where the sand is dark it is
# breaking at that moment, along bands that are faults in all but name. They rise from the sheet to the
# surface, most of them towards the front. Some come in pairs with a common foot, and the block
# between the two pops up (c). New bands form at the front, and now and then one moves farther back,
# where the wedge has become too flat. What they leave behind is a train of arches, each two to three
# times as wide as the layer was thick.
#
# Next to the wall the surface dips. The wall is as rough as the sheet, and holds the sand down.
#
# ## 5. Five sheets
#
# To give a slope to something so uneven, `sandbox.triangle` looks for the triangle that has the
# area of the relief and its centre at the same place.
#
# How fast does a wedge widen? Sand comes in at a steady rate. The area of a triangle
# with a fixed slope is $\tfrac12 L^2\tan\alpha$, so its length has to go with the square root of
# time, $L = \sqrt{2t/\tan\alpha}$.

# %%
fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.5, 3.5), width_ratios=(1.35, 1, 1))
print(f"{'base':>5} {'theory':>7} {'by hand':>8} {'built itself':>13} {'steeper by':>11} {'length grows as time to the':>28}")
for base, run in dry.items():
    late = run.time > UNTIL / 2
    slope, spread = run.slope[late].mean(), run.slope[late].std()
    grown = run.time > UNTIL / 4
    power = np.polyfit(np.log(run.time[grown]), np.log(run.length[grown]), 1)[0]
    print(f"{base:4d}° {SLOPE[base]:6.2f}° {by_hand[base]:7.2f}° {slope:12.2f}° {100 * (slope / SLOPE[base] - 1):+9.0f} % {power:27.2f}")
    assert 0.95 < slope / SLOPE[base] < 1.15 and abs(power - 0.5) < 0.1
    last = run.stages[-1]
    a.plot(last.x, last.height - 1, color=COLOUR[base], lw=1.4)
    reach = np.sqrt(2 * UNTIL / tan(SLOPE[base]))
    a.plot([0, reach], [reach * tan(SLOPE[base]), 0], color=COLOUR[base], lw=0.8, ls="--")
    b.plot(base, by_hand[base], "s", color="w", mec="k", ms=8)
    b.errorbar(base, slope, spread, fmt="o", color=COLOUR[base], ms=5, capsize=3)
    c.loglog(run.time, run.length, color=COLOUR[base], lw=1.6, label=f"{base}°")
    c.loglog(run.time, np.sqrt(2 * run.time / tan(SLOPE[base])), color=COLOUR[base], lw=0.8, ls="--")
angle = np.linspace(0, FRICTION - 1, 100)
b.plot(angle, [sandbox.critical_slope(FRICTION, value) for value in angle], "k", lw=0.8)
a.set(xlabel="distance from the wall", ylabel="height above the plain", xlim=(0, 40), ylim=(0, 3.4))
b.set(xlabel="friction angle of the base (degrees)", ylabel="slope (degrees)", xlim=(0, 29), ylim=(0, 16))
c.set(xlabel="time", ylabel="length", xlim=(0.5, UNTIL), ylim=(2, 60))
c.set_xticks([1, 3, 10], labels=["1", "3", "10"])
c.set_yticks([3, 10, 30], labels=["3", "10", "30"])
c.minorticks_off()
c.legend(title="base", fontsize=8, frameon=False, loc="upper left", ncols=2)
plotting.letter([a, b, c])
plotting.finish(fig)

# %% [markdown]
# Wedges on rough sheets are short and high, those on slippery ones long and flat. **Each has found its
# slope by itself**, and it is the critical one (b), plus three to seven percent. The wedge of the theory is
# smooth and fails everywhere at once. These have bumps and fail in one place after another, and for
# that they need a little more slope.
#
# All of the lengths come to follow the square root of time (c, dashed). A mountain front that is fed at a
# steady rate moves forward more and more slowly, even though the plates do not slow down.
#
# Ruh et al. (2012) built wedges on the same five bases with a much larger model, and Buiter et al.
# (2016) had several codes build the same one. Their slopes agree with the theory as well.
#
# ## 6. A wedge in the rain
#
# Real mountains lose height to rivers and ice. Let the rain take off a fixed share $k$ of the height above
# the plain for each unit of time. Then the area $A$ of the relief has a simple budget,
#
# $$\frac{dA}{dt} = 1 - kA, \qquad A = \frac{1 - e^{-kt}}{k},$$
#
# and stops growing when it reaches $1/k$. What happens to the slope is for the model to say.

# %%
relief = np.trapezoid(wet.stages[-1].height - 1, wet.stages[-1].x)
budget = (1 - np.exp(-RAIN * wet.time[-1])) / RAIN
print(f"area of the relief {relief:.2f}, from the budget {budget:.2f}; {wet.eroded:.1f} of {wet.time[-1]:.0f} washed away")
assert abs(relief + wet.eroded - wet.time[-1]) < 1e-6 and abs(relief / budget - 1) < 0.02

fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.4))
for run, colour, label in ((dry[RAINY], "0.45", "dry"), (wet, "#2e86c1", "rain")):
    a.plot(run.time, run.length, color=colour, lw=1.8, label=label)
    b.plot(run.time[10:], run.slope[10:], color=colour, lw=1.4)
t = np.linspace(0, 2 * UNTIL, 200)
a.plot(t, np.sqrt(2 * t / tan(SLOPE[RAINY])), "k--", lw=0.8)
a.plot(t, np.sqrt(2 * (1 - np.exp(-RAIN * t)) / RAIN / tan(SLOPE[RAINY])), "k--", lw=0.8, label="theory")
b.axhline(SLOPE[RAINY], color="k", ls="--", lw=0.8)
a.set(xlabel="time", ylabel="length", xlim=(0, 2 * UNTIL), ylim=(0, 32))
b.set(xlabel="time", ylabel="slope (degrees)", xlim=(0, 2 * UNTIL), ylim=(0, 9))
a.legend(fontsize=9, frameon=False, loc="upper left")
plotting.letter([a, b])
plotting.finish(fig)
steady = wet.time > UNTIL
print(f"in the rain, from time {UNTIL:g} on: length {wet.length[steady].min():.1f} to {wet.length[steady].max():.1f}, "
      f"slope {wet.slope[steady].mean():.2f}° (dry {dry[RAINY].slope[dry[RAINY].time > UNTIL / 2].mean():.2f}°)")
assert np.ptp(wet.length[steady]) < 0.15 * wet.length[-1] and 0.95 < wet.slope[steady].mean() / SLOPE[RAINY] < 1.15

# %%
fig = pygmt.Figure()
for i, (stage, word) in enumerate(((dry[RAINY].stages[-1], "dry"), (wet.stages[-1], "rain"))):
    if i:
        fig.shift_origin(yshift="-2.75c")
    picture(fig, stage, length=24, top=3.1, cm=0.65)
    fig.text(x=24, y=3.1, text=f"{'ab'[i]}  {word}, after {stage.time:g}", justify="RT", offset="-0.2c/-0.1c",
             font="10p,Helvetica-Bold")
fig.text(x=12, y=0, text="distance from the wall, in thicknesses of the layer", justify="CT", offset="0c/-0.75c",
         no_clip=True, font="10p")
fig.show()

# %% [markdown]
# The slope does not care. **The rain decides how large a mountain belt gets, and friction decides how
# steep it is.** Dahlen & Suppe (1988) explained in this way why the mountains of Taiwan, which erode fast,
# are about 90 km wide and no wider.
#
# The wedge in the rain has stopped growing, but it has not come to rest (b). All the sand that comes in
# travels through it and leaves at the top. What the rain takes off near the wall is made up for from
# below, and so the layer that was laid down first, on the sheet, is now at the surface there. In a mountain
# belt it is the same: the rocks that have been deepest and hottest are found at the back, not at the front.
#
# ## 7. What a slope tells about a fault
#
# The argument can be turned round. The slope of a mountain front is easy to measure, the
# friction on the fault below it is not. Take two wedges under the sea whose surface and base are
# known from seismic sections: one off Japan (Nankai; Skarbek & Saffer, 2009) and one off New Zealand
# (the southern Hikurangi margin; Stevens et al., 2024). How slippery must their bases be?
#
# That they are wet does not matter as long as the water is at its normal pressure. It makes the sediment
# lighter, and strength and friction smaller in the same proportion (Davis et al., 1983). What does
# matter is that nobody knows the friction of the sediment either, so here are three guesses.

# %%
MEASURED = {"Nankai": (1.6, 2.5), "southern Hikurangi": (2.2, 3.0)}        # slope and dip, degrees
print(f"{'':>19} {'friction of the wedge':>22} {'friction of the base':>21} {'ratio':>6}")
for place, (slope, dip) in MEASURED.items():
    for friction in (20, 30, 40):
        base = brentq(lambda value: sandbox.critical_slope(friction, value, dip) - slope, 0, friction - 0.01)
        print(f"{place:>19} {tan(friction):22.2f} {tan(base):21.2f} {tan(base) / tan(friction):6.2f}")
        assert 0.25 < tan(base) / tan(friction) < 0.45

# %% [markdown]
# The friction itself cannot be read off a slope. The ratio can, and it hardly depends on the
# guess: these faults are about a third as strong as the rock on top of them. Either the fault is
# made of weaker stuff, such as clay, or the water in it is under so much pressure that it carries a
# part of the load. For Nankai, Skarbek & Saffer (2009) find the second: the
# water in the fault carries about 70 % of the weight above. Suppe (2007) read
# the strength of the faults under Taiwan and the Niger delta off their wedges, and found them weak as well.
#
# ## 8. What was given up
#
# * **Memory.** The bands here are no weaker than the sand next to them, so they come and go. Faults
#   stay weak (T10), last longer and carry whole sheets of rock over each other.
# * **Heat.** Some fifteen kilometres down the base no longer slides but flows, and carries less. The
#   surface above gets flat there (Davis et al., 1983), as at the edge of the plateau of T19.
# * **Isostasy.** The sheet does not bend under the wedge. The plate of T17 does, and the dip that
#   it gets from this is the $\beta$ of section 1.
#
# ## Extend this
#
# * Make the wall smooth (`wall=0`). The sand climbs up at it. How far away does the rest of the wedge notice?
# * Let the sheet dip by 6° (`dip=6`) with a base of 20°. The model measures the slope from the
#   sheet. What does the theory give for this angle?
# * Give the sand a cohesion of 0.05, or a friction angle of 20° or 40°. Which of these make
#   the wedge flatter?
# * Let the sand slide on salt (`base=1`). How long does the box have to be, and how high is the wedge? The
#   Jura and the Zagros slide on salt.
# * Double the rain in the middle of a run: `box = sandbox.Sandbox(length=30, base=15, rain=0.1)`,
#   `box.run(20)`, `box.rain = 0.2`, `box.run(40)`. Then plot `box.history`, whose columns are time, slope,
#   length and push. How does the belt get smaller: does its front retreat, or does it get flatter?
#
# **Next:** T21 asks why so many mountains stand on old rifts.
#
# ## References
#
# Buiter, S. J. H., Schreurs, G., Albertz, M., Gerya, T. V., Kaus, B., Landry, W., Le Pourhiet, L.,
# Mishin, Y., Egholm, D. L., Cooke, M., Maillot, B., Thieulot, C., Crook, T., May, D., Souloumiac, P., &
# Beaumont, C. (2016). Benchmarking numerical models of brittle thrust wedges. *Journal of
# Structural Geology*, 92, 140–177. https://doi.org/10.1016/j.jsg.2016.03.003
#
# Dahlen, F. A. (1984). Noncohesive critical Coulomb wedges: An exact solution. *Journal of
# Geophysical Research*, 89(B12), 10125–10133. https://doi.org/10.1029/JB089iB12p10125
#
# Dahlen, F. A., & Suppe, J. (1988). Mechanics, growth, and erosion of mountain belts. In *Processes in
# Continental Lithospheric Deformation*, Geological Society of America Special Paper 218, 161–178.
# https://doi.org/10.1130/SPE218-p161
#
# Davis, D., Suppe, J., & Dahlen, F. A. (1983). Mechanics of fold-and-thrust belts and accretionary
# wedges. *Journal of Geophysical Research*, 88(B2), 1153–1172. https://doi.org/10.1029/JB088iB02p01153
#
# Rankine, W. J. M. (1857). On the stability of loose earth. *Philosophical Transactions of the Royal
# Society of London*, 147, 9–27. https://doi.org/10.1098/rstl.1857.0003
#
# Ruh, J. B., Kaus, B. J. P., & Burg, J.-P. (2012). Numerical investigation of deformation mechanics in
# fold-and-thrust belts: Influence of rheology of single and multiple décollements. *Tectonics*, 31(3),
# TC3005. https://doi.org/10.1029/2011TC003047
#
# Skarbek, R. M., & Saffer, D. M. (2009). Pore pressure development beneath the décollement at the
# Nankai subduction zone: Implications for plate boundary fault strength and sediment dewatering.
# *Journal of Geophysical Research*, 114(B7), B07401. https://doi.org/10.1029/2008JB006205
#
# Stevens, D. E., McNeill, L. C., Henstock, T. J., Barnes, P. M., Crutchley, G., Bangs, N. L. B.,
# Henrys, S. A., & Van Avendonk, H. J. A. (2024). Structural variation along the southern Hikurangi
# subduction zone, Aotearoa New Zealand, from seismic reflection and retro-deformation analysis.
# *Tectonics*, 43(7), e2023TC008212. https://doi.org/10.1029/2023TC008212
#
# Suppe, J. (2007). Absolute fault and crustal strength from wedge tapers. *Geology*, 35(12),
# 1127–1130. https://doi.org/10.1130/G24053A.1
#
# Watt, J. T., & Brothers, D. S. (2020). Systematic characterization of morphotectonic variability along
# the Cascadia convergent margin: Implications for shallow megathrust behavior and tsunami hazards.
# *Geosphere*, 17(1), 95–117. https://doi.org/10.1130/GES02178.1
