# %% [markdown]
# # T18 — Cold and hot orogens: the same convergence at four Moho temperatures
#
# **Cluster F — Part 5, orogens.** Requires the container.
#
# T17 built one mountain belt, on one lithosphere. This notebook builds four,
# and changes a single number between them: the temperature at the Moho. The
# walls move at the same speed for the same time, the crust is the same crust,
# and the same 32 km of convergence goes into each.
#
# What comes out is not one belt at four sizes. The coldest plate shortens over
# a broad zone and sits on a shallow, flat-bottomed root. The next two break
# along a single shear zone that dips through the crust, one side riding over
# the other. The hottest folds its crust into a narrow, upright keel, pushes it
# into the asthenosphere, and stands half as high. Between 450 and 850 °C the
# root doubles in depth and the mountain above it halves.
#
# The Moho temperature is the axis along which the regime diagrams of
# continental collision are drawn (Toussaint, Burov & Jolivet 2004; Burov & Yamato 2008),
# and it is the first thing to settle about any orogen: T16 showed that it is
# mostly a matter of how long the crust has been thick.
#
# ## Learning objectives
#
# 1. Turn a Moho temperature into a geotherm, a plate thickness and a strength profile, and predict from the profile where a lithosphere will give way.
# 2. Describe a deformed lithosphere with numbers: how wide, how one-sided, how deep, and how much of its topography the plate is holding up.
# 3. Use an invariant as a check: say what the thermal state cannot change, and confirm that it did not.
# 4. Read a model result against published regime boundaries, and say what the comparison is and is not worth.
#
# ## Prerequisites and runtime
#
# * T17 (the floating box and its measures). **Requires the container.**
# * **Measured runtime: about 23 minutes on two cores.** Four model runs,
#   two at a time; with four cores and `JOBS = 4` they run together.

# %%
# === USER CONFIGURATION ===
MOHO_C = (450.0, 550.0, 700.0, 850.0)   # temperature at the Moho, °C
NX, NY = 96, 24
WIDTH_KM = 400.0       # the box of T17
STEPS = 40             # 32 km of convergence at the timestep cap below
DT_MAX = 4e-3
CRUST_KM = 35.0
JOBS = 2               # model runs side by side; each uses one core

# %%
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import plotting, lithosphere as LI

DRIVER = os.path.join("..", "tools", "gadopt_orogen_case.py")
COLUMN = LI.scaled_column(CRUST_KM)
RHO_M = COLUMN[-1].density
COLOURS = ("C0", "C2", "C1", "C3")           # cold to hot


def driver(*args):
    """Run the orogen driver and return its RESULT dict."""
    cmd = [sys.executable, DRIVER, *map(str, args)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    raise RuntimeError(f"no result:\n{p.stderr[-1500:]}")


def finish(fig):
    """Lay the figure out, check that no lettering collides, and show it."""
    fig.tight_layout()
    plotting.check_text(fig)
    plt.show()


# %% [markdown]
# ## 1. One number for the thermal state
#
# Give a lithosphere its Moho temperature and the rest follows. The crust
# conducts with its own heat production, which fixes the heat flow at the
# surface and what is left of it at the Moho; the mantle beneath carries that
# remainder down a straight line until it meets the adiabat, and the depth at
# which it does is the base of the plate. So a hot Moho does not mean a hot
# mantle. It means a *thin plate* over the same mantle — young lithosphere, or
# lithosphere that has lately lost its lower part — and a cold Moho means an
# old, thick one.
#
# `lithosphere.plate_geotherm` does that arithmetic, and
# `lithosphere.strength_envelope` turns the result into the stress each depth
# can support at a strain rate of 10⁻¹⁵ s⁻¹: friction where the rock is cold,
# creep where it is hot, whichever is less.

# %%
depth = np.linspace(0.0, 100.0, 401)
plates = {}
print(f"{'Moho':>8} {'surface heat flow':>18} {'plate':>8} {'strength':>10} "
      f"{'of which mantle':>16}")
for T in MOHO_C:
    Tz, info = LI.plate_geotherm(depth, T + 273.15, COLUMN)
    env = LI.strength_envelope(depth, column=COLUMN, temperature=Tz)
    total = np.trapezoid(env["strength_MPa"], depth) * 1e9 / 1e12      # TN/m
    below = depth >= CRUST_KM
    mantle = np.trapezoid(env["strength_MPa"][below], depth[below]) * 1e9 / 1e12
    plates[T] = dict(T=Tz, env=env, info=info, strength=total, mantle=mantle)
    print(f"{T:>5.0f} °C {1e3 * info['surface_heat_flow']:>12.0f} mW/m2 "
          f"{info['lithosphere_km']:>5.0f} km {total:>5.1f} TN/m {100 * mantle / total:>14.0f}%")

# %%
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
for T, colour in zip(MOHO_C, COLOURS):
    ax[0].plot(plates[T]["T"] - 273.15, depth, colour, lw=1.8, label=f"{T:.0f} °C")
    ax[1].plot(plates[T]["env"]["strength_MPa"], depth, colour, lw=1.8)
for a, letter in zip(ax, "ab"):
    a.axhline(CRUST_KM, color="0.4", lw=0.8, ls="--")
    a.axhline(CRUST_KM / 2, color="0.7", lw=0.8)
    a.text(0.96, 0.93, letter, transform=a.transAxes, ha="right", fontweight="bold")
    a.grid(alpha=0.3)
ax[0].set(xlabel="temperature (°C)", ylabel="depth (km)", xlim=(0, 1400), ylim=(100, 0))
ax[1].set(xlabel="strength (MPa)", xlim=(0, None))
ax[0].legend(fontsize=9, frameon=False, loc="lower left", title="Moho at")
finish(fig)

# %% [markdown]
# **(a)** The four geotherms and **(b)** the stress each lithosphere supports at
# 10⁻¹⁵ s⁻¹. The dashed line is the Moho and the grey line the base of the upper
# crust.
#
# The table and panel (b) are the prediction, and they are made before any
# solver runs. Warming the Moho from 450 to 850 °C takes four-fifths of the
# plate's strength away, and takes it from the bottom up. At 450 °C the mantle
# is the strong layer: it carries nearly two-thirds of the total, it is brittle
# to 50 km, and the plate is thicker than the box. At 550 °C it still carries a
# third. At 700 °C it carries 3%, and at 850 °C nothing: the plate is 58 km
# thick and the Moho has asthenosphere 23 km beneath it. The crust changes far
# less — an upper crust that is strong to about 10 km in every case, over a
# lower crust whose strong top thins as it warms.
#
# So the runs have two questions to answer: what a crust does when it is
# shortened on a strong mantle, and what it does with nothing under it but its
# own lower half.

# %% [markdown]
# ## 2. Four runs
#
# The box is T17's, floor open, 400 km wide, with the same weak patch at its
# centre to say where the belt is to form. Only `--moho-c` changes. The runs
# know nothing of each other, so `JOBS` of them go at once.

# %%
common = ("--nx", NX, "--ny", NY, "--width-km", WIDTH_KM, "--steps", STEPS,
          "--dt-max", DT_MAX, "--crust-km", CRUST_KM, "--base", "open")
with ThreadPoolExecutor(JOBS) as pool:
    started = {T: pool.submit(driver, *common, "--moho-c", T,
                              "--out", f"t18_{T:.0f}.npz") for T in MOHO_C}
runs = {T: job.result() for T, job in started.items()}
data = {T: np.load(f"t18_{T:.0f}.npz") for T in MOHO_C}
x, z = data[MOHO_C[0]]["x_km"], data[MOHO_C[0]]["depth_km"]

for T, r in runs.items():
    note = "" if r["failure"] is None else f"   STOPPED: {r['failure'][:60]}"
    print(f"Moho {T:.0f} °C: {r['steps_completed']}/{r['steps_requested']} steps, "
          f"{r['shortening_percent']:.1f}% shortening, {r['seconds'] / 60:.0f} min{note}")

# %%
letters = "abcd"
fig = plotting.field_stack(
    [data[T]["strain"] for T in MOHO_C], x, z,
    stamps=[f"{letters[i]}  {T:.0f} °C" for i, T in enumerate(MOHO_C)],
    kind="strain_rate", label="plastic strain", series=[0, 2.5, 0.05],
    each=lambda fig, i: fig.grdcontour(
        grid=plotting.to_grid(data[MOHO_C[i]]["density"], x, z),
        levels=[2800, 3100], pen="0.9p,white"),
    width_cm=17.0)
fig.show()

# %% [markdown]
# Accumulated plastic strain after 32 km of convergence, coldest Moho at the
# top. The white lines are the base of the upper crust and the Moho.

# %%
fig, ax = plt.subplots(2, 1, figsize=(8.5, 5.8), sharex=True)
for T, colour in zip(MOHO_C, COLOURS):
    ax[0].plot(x, data[T]["topography_km"], colour, lw=1.6, label=f"{T:.0f} °C")
    ax[1].plot(x, data[T]["moho_km"], colour, lw=1.6)
ax[0].axhline(0.0, color="k", lw=0.6)
ax[1].axhline(CRUST_KM, color="k", lw=0.6, ls=":")
ax[0].set(ylabel="surface (km)")
ax[1].set(xlabel="distance (km)", ylabel="Moho depth (km)")
ax[1].invert_yaxis()
ax[0].legend(fontsize=9, frameon=False, loc="upper right", ncols=2, title="Moho at")
for axis, letter in zip(ax, "ab"):
    axis.text(0.012, 0.9, letter, transform=axis.transAxes, fontweight="bold")
    axis.grid(alpha=0.3)
finish(fig)

# %% [markdown]
# **(a)** The surface and **(b)** the Moho of the four models; the dotted line is
# the Moho they all started with.
#
# **At 450 °C** the upper crust breaks in a narrow zone at the weak patch, but
# beneath it the lower crust and the mantle shorten across a hundred
# kilometres. The Moho goes down by 11 km on a broad, flat-bottomed root, the
# surface stands 5 km high above it, and 130 km to either side the surface
# rises again by 2 km.
#
# **At 550 °C** — T17's plate, to within 11 °C — the lithosphere fails along
# one shear zone that dips through the whole crust. One side overrides the
# other, the root is lopsided, and the basin on one side of the belt is twice
# as deep as the basin on the other.
#
# **At 700 °C** the same kind of zone is steeper and confined to the lower
# crust, and the root below it is narrow, with one wall nearly vertical.
#
# **At 850 °C** the asymmetry is gone again. The crust thickens in an upright
# keel, straight down into the asthenosphere, and the surface above it rises
# less than 3 km, between two moats nearly as deep as the ridge is high.

# %% [markdown]
# ## 3. Four measures
#
# "Narrow", "one-sided" and "deep" are words. Each has a number.
#
# * **Width**, twice. $W_{50}$ of T12 is the fraction of the box that holds
#   half of the plastic strain added; small is localised. The same number is
#   taken for the crust added — the Moho depth plus the surface height, less
#   the 35 km the crust started with. The two need not agree. Plastic strain
#   records rock that yielded, and rock that crept leaves none.
# * **One-sidedness.** Fold the strain added, summed down each column, about the
#   centre of the box and compare the two halves:
#   $\sum |f(x) - f(L - x)| / \sum (f(x) + f(L - x))$. Zero is a mirror image,
#   one is a belt entirely on one side.
# * **Root**: how far the Moho has gone below where it started.
# * **Support**: the height of the summit against the height at which the
#   summit's own column would float (T17, section 7). The difference is what
#   something other than buoyancy is doing there.

# %%
def w50(profile):
    """The fraction of the box that holds half of a non-negative profile along x."""
    share = np.sort(profile / profile.sum())[::-1]
    return float((np.searchsorted(np.cumsum(share), 0.5) + 1) / share.size)


def measures(d):
    strain = np.maximum(d["strain"] - d["strain_initial"], 0.0).sum(axis=0)
    topo, iso = d["topography_km"], d["isostatic_km"]
    crust = np.maximum(d["moho_km"] + topo - CRUST_KM, 0.0)
    near = np.abs(d["x_km"] - 0.5 * WIDTH_KM) <= 50.0
    summit = int(topo.argmax())
    return dict(width_strain=w50(strain), width_crust=w50(crust),
                near=float(np.trapezoid(crust[near], d["x_km"][near])
                           / np.trapezoid(crust, d["x_km"])),
                mirror=float(np.abs(strain - strain[::-1]).sum()
                             / (strain + strain[::-1]).sum()),
                root=float(d["moho_km"].max() - CRUST_KM),
                summit=float(topo[summit]), floats=float(iso[summit]))


table = {T: measures(data[T]) for T in MOHO_C}
print(f"{'Moho':>8} {'W50, strain':>12} {'W50, crust':>11} {'within 50 km':>13} "
      f"{'one-sided':>10} {'root':>6} {'summit':>8} {'floats at':>10}")
for T in MOHO_C:
    m = table[T]
    print(f"{T:>5.0f} °C {m['width_strain']:>12.3f} {m['width_crust']:>11.3f} "
          f"{100 * m['near']:>12.0f}% {m['mirror']:>10.2f} {m['root']:>3.0f} km "
          f"{m['summit']:>5.1f} km {m['floats']:>7.1f} km")

# %%
fig, ax = plt.subplots(1, 4, figsize=(11, 3.3))
panels = ((("width_strain", "plastic strain"), ("width_crust", "crust added"), "$W_{50}$"),
          (("mirror", None), None, "one-sidedness"),
          (("root", None), None, "root (km)"),
          (("summit", "summit"), ("floats", "where it would float"), "height (km)"))
for a, (filled, hollow, label), letter in zip(ax, panels, "abcd"):
    values = [table[T][filled[0]] for T in MOHO_C]
    a.plot(MOHO_C, values, "k-", lw=1.0, zorder=1)
    a.scatter(MOHO_C, values, c=COLOURS, s=45, zorder=2, label=filled[1])
    if hollow:
        values = [table[T][hollow[0]] for T in MOHO_C]
        a.plot(MOHO_C, values, "k--", lw=1.0, zorder=1)
        a.scatter(MOHO_C, values, facecolors="white", edgecolors=COLOURS, s=45,
                  zorder=2, label=hollow[1])
        a.legend(fontsize=9, frameon=False)
    a.set(xlabel="Moho temperature (°C)", ylabel=label, ylim=(0, None))
    a.set_title(letter, loc="left", fontweight="bold", fontsize=10)   # panel letter
    a.grid(alpha=0.3)
finish(fig)

# %% [markdown]
# The measures against Moho temperature: **(a)** width of the deforming zone,
# by plastic strain (filled) and by crust added (open); **(b)** one-sidedness;
# **(c)** depth of the root below the original Moho; **(d)** height of the
# summit (filled) and the height at which its column would float (open).
#
# **The two widths disagree, and the disagreement is a result.** By plastic
# strain the deforming zone narrows steadily, sixfold from the coldest plate to
# the hottest. By where the crust went, the coldest plate is the wide one —
# two-thirds of its new crust lies within 50 km of the centre, against
# four-fifths for the others — and from 550 °C up the width hardly changes.
# Plastic strain goes on narrowing because less and less of the lithosphere
# yields: in the hot plates everything below the upper crust creeps, and creep
# leaves no plastic strain to count. T12 warned about trusting a width measured
# on one field. Here are two fields, and they answer different questions.
#
# **One-sidedness peaks in the middle.** The coldest and the hottest plate
# deform as mirror images about the patch; the two between them pick a side. A
# single dipping shear zone needs a strong layer to move as a block and a weak
# one beneath for it to move on. The cold plate has nothing weak above 50 km,
# and the hot one has no block.
#
# **The root deepens and the mountain shrinks.** The root goes from 11 km at
# 450 °C to 20 km at 700 and 850 °C, while the summit drops from 5–6 km to
# under 3. Panel (d) shows what separates them. At 450 and 550 °C the summit
# stands 3 km above the height at which its own column would float: a narrow
# peak over a broad root, held up by the strength of the plate, as in T17. At
# 700 °C that margin has halved. At 850 °C it is negative. The summit is
# 0.8 km *below* where it would float — nothing holds this belt up, and the
# keel beneath it is being pushed into the asthenosphere faster than buoyancy
# can bring it back.

# %% [markdown]
# ## 4. Verification: what the temperature cannot change
#
# The four belts look nothing alike, and one thing about them has to be
# identical. The walls pushed the same crust into each box, and each box floats.
# Whatever shape the thickening takes, the *mean* height of the surface is set
# by how much crust was added and by two densities (T17, section 6) — the
# temperature of the plate is not in that sum.

# %%
strain = runs[MOHO_C[0]]["shortening_percent"] / 100
by_hand = sum(strain * layer.thickness_km * (1 - layer.density / RHO_M)
              for layer in COLUMN[:-1])
print(f"mean surface height by hand: {by_hand:+.3f} km\n")
print(f"{'Moho':>8} {'mean surface':>13} {'mean floating height':>21} {'highest':>9}")
for T in MOHO_C:
    r = runs[T]
    print(f"{T:>5.0f} °C {r['topography_mean_km']:>+10.3f} km {r['isostatic_mean_km']:>+18.3f} km "
          f"{r['topography_km'][1]:>+6.1f} km")
means = np.array([runs[T]["topography_mean_km"] for T in MOHO_C])
peaks = np.array([runs[T]["topography_km"][1] for T in MOHO_C])
print(f"\nspread of the mean:    {100 * np.ptp(means) / means.mean():.0f}% of its value")
print(f"spread of the highest: {100 * np.ptp(peaks) / peaks.mean():.0f}%")

# %% [markdown]
# The mean height of the surface is the same in the four models to within 3%,
# while the summit varies by 65%; and the floating height agrees with the
# estimate by hand to the same 3%, for the reasons T17's section 7 gives. The
# thermal state decided where the crust went — how wide, how deep, on which
# side — and had no say in how much of it stands above the reference level.
#
# That is what makes it a check and not an observation. Had one mean been out
# of line, the run would have lost or gained crust, or its base would not have
# been floating, however reasonable its pictures looked.

# %% [markdown]
# ## 5. Against the published regimes
#
# Toussaint, Burov & Jolivet (2004) ran lithosphere-scale collision models
# across Moho temperature and convergence rate and found four ways for
# convergence to be taken up: stable subduction of one plate under the other,
# shortening by pure-shear thickening, shortening by large-scale folding, and
# gravitational instability of the mantle lithosphere. Subduction needed a Moho
# below about 550 °C *and* convergence faster than 4–5 cm/yr. Folding was
# favoured between 500 and 650 °C, pure-shear thickening above 650 °C, and
# instability took over above 800 °C. Burov & Yamato (2008) extend the same
# experiments.
#
# This box converges at half a centimetre a year, a tenth of the rate
# subduction needed, so on that map none of the four runs should subduct. None
# does: nothing here goes down as a slab. Beyond that the comparison has to be
# made with care in both directions.
#
# **Where the two agree.** Shortening is taken up by thickening in every run;
# the coldest plate shortens in bulk, mantle and all, and the hottest thickens
# its crust in place, symmetrically, in a structure that points straight down.
#
# **What this box cannot show.** Folding is a train of waves, and a 400 km box
# holds one and a half wavelengths of anything a plate does at that scale. The
# rises 130 km either side of the cold belt may be the start of a fold train or
# the forebulges of T17; this model cannot tell them apart. Gravitational
# instability needs a root that is denser than what lies beneath it, and here
# density depends on material alone — the keel of the 850 °C run goes down
# because it is pushed, not because it is heavy.
#
# **What is the box's own.** The two middle runs take up their shortening on a
# single dipping shear zone, where the published diagram has folding. That may
# be the plate, or it may be a box too short to fold with a weak patch to break
# at. A wider box and a noisier seed would say (see "Extend this").
#
# A regime diagram is drawn from models far larger than this one and run far
# longer. What a small box can do is show, in half an hour, that the axis the
# diagram is drawn along is the right one: change the Moho temperature and
# nothing else, and the same convergence builds a different mountain.

# %% [markdown]
# ## What this model leaves out
#
# * **A slab.** Convergence here is symmetric at the walls and nothing is
#   subducted; the published regime "stable subduction" has no counterpart in
#   this box, however cold the plate.
# * **Thermal buoyancy.** Density depends on material, not temperature. A cold
#   thickened root is no heavier than the mantle beside it, so nothing drips
#   for the reason drips happen; where the mantle sinks here, it is pushed.
# * **Melt.** The hottest lithosphere has a lower crust above its solidus from
#   the first step, and the model does not know. T19 does.
# * **Erosion, and time.** 32 km of convergence in 6.4 Myr is the first act of
#   an orogeny. The regime diagrams are drawn after hundreds of kilometres.
#
# ## Extend this
#
# * Add 600 and 650 to `MOHO_C`. Is the change from one style to the next a step or a slope, and in which of the measures does it show first?
# * Run the coldest and the hottest plate at four times the rate (`"--rate-cm-yr", 1.0` in `common`; the same forty steps then cover 1.6 Myr). Which one changes its style?
# * Seed with noise instead of a weak patch (`"--seed-mode", "random"`). The patch says *where*; does it also decide *how*?
# * Section 4 says the mean cannot change. Find something else that cannot, state it before you look, and check it.
# * For the hottest plate, put the solidus of T16 on panel (a) of section 1. How much of the crust is above it before any shortening?
#
# ## References
#
# * Burov, E. & Yamato, P. (2008). Continental plate collision, P–T–t–z conditions and unstable vs. stable plate dynamics: insights from thermo-mechanical modelling. *Lithos* 103, 178–204. https://doi.org/10.1016/j.lithos.2007.09.014
# * Toussaint, G., Burov, E. & Jolivet, L. (2004). Continental plate collision: unstable vs. stable slab dynamics. *Geology* 32, 33–36. https://doi.org/10.1130/G19883.1
#
# **Next:** T19 starts from an orogen that is already thick and hot, and lets
# its crust melt.
