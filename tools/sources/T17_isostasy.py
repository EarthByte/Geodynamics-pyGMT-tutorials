# %% [markdown]
# # T17 — Mountains have roots: isostasy as a boundary condition
#
# **Cluster F — Part 5, orogens.** Requires the container.
#
# T13 drove the walls of the rift model together and built a mountain that stood
# 17 km above the troughs beside it, where a real one manages five. The rheology
# was not at fault, and neither was the missing erosion. The floor was. The base
# of that box cannot move, so thickened crust has nowhere to go but up, and every
# kilometre of thickening appears at the surface.
#
# Real crust floats. Thicken it and most of the new thickness goes *down*, into a
# root that displaces mantle; only the fraction $1 - \rho_c/\rho_m$, less than a
# fifth, is left standing. That is Airy's isostasy (1855), and this notebook puts
# it into the model as a boundary condition — one that turns out to be nothing
# more than a choice of reference state and the *removal* of a constraint.
#
# Two boundaries now carry the physics, the surface and the base, so each is
# tested alone against an answer known in advance before a mountain is built on
# them. One of those tests fails at the default time step, for a reason that can
# be written down in a line.
#
# ## Learning objectives
#
# 1. Say what a stress-free boundary means once buoyancy is written against a reference column, and why that is Airy isostasy.
# 2. Measure the density a free surface loads the flow with, from a relaxation time.
# 3. Derive the stability limit of a time step that treats the surface implicitly and the interfaces beneath it explicitly, and watch it hold.
# 4. Separate the part of a mountain's height that floats from the part the strength of the plate carries.
#
# ## Prerequisites and runtime
#
# * T11 (the free surface), T13 (shortening). **Requires the container.**
# * **Measured runtime: about 14 minutes on two cores.** Two benchmarks and two model
#   runs.

# %%
# === USER CONFIGURATION ===
NX, NY = 96, 24
WIDTH_KM = 400.0       # the box is 100 km deep; section 7 says why it is this wide
STEPS = 40             # 32 km of convergence at the timestep cap below, as in T13
DT_MAX = 4e-3
CRUST_KM = 35.0
THETAS = (1.0, 0.8)    # free-surface time weighting tried in section 4
JOBS = 2               # model runs side by side in section 5; each uses one core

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
RHO_C, RHO_M = COLUMN[0].density, COLUMN[-1].density


def driver(*args, check=True):
    """Run the orogen driver. Returns its RESULT dict, or its last error line."""
    cmd = [sys.executable, DRIVER, *map(str, args)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    if check:
        raise RuntimeError(f"no result:\n{p.stderr[-1500:]}")
    return p.stderr.strip().splitlines()[-1]


def finish(fig):
    """Lay the figure out, check that no lettering collides, and show it."""
    fig.tight_layout()
    plotting.check_text(fig)
    plt.show()


# %% [markdown]
# ## 1. What a floating crust keeps
#
# Add a thickness $\Delta h$ of crust to a column that floats on the mantle. The
# column sinks until the mantle it has displaced weighs what was added, and what
# remains above the old surface is
#
# $$\eta = \left(1 - \frac{\rho_c}{\rho_m}\right)\Delta h$$
#
# with the rest, $(\rho_c/\rho_m)\,\Delta h$, below the old Moho as a root. For a
# crust of several layers the same holds layer by layer, and the contributions
# add.

# %%
print(f"{'layer':>20} {'density':>8} {'left standing':>14}")
for layer in COLUMN[:-1]:
    print(f"{layer.name:>20} {layer.density:>8.0f} {1 - layer.density / RHO_M:>14.4f}")
print(f"{COLUMN[-1].name:>20} {RHO_M:>8.0f} {0.0:>14.4f}")

thickening = 0.16
standing = sum(thickening * layer.thickness_km * (1 - layer.density / RHO_M)
               for layer in COLUMN[:-1])
print(f"\nT13 shortened a 100 km column by 16% and found all 16 km at the top.")
print(f"Its {CRUST_KM:.0f} km of crust, thickened by 16% and floating, would "
      f"stand {standing:.2f} km higher.")

# %% [markdown]
# ## 2. Isostasy as a reference state
#
# The Stokes equations do not see density, only density *differences*: the body
# force is written $(\rho - \rho_{\text{ref}})\,g$, and the pressure the solver
# returns is the pressure in excess of the weight of the reference column. With a
# rigid floor the choice of $\rho_{\text{ref}}$ is cosmetic, because the floor
# supplies whatever reaction is needed. T11 to T13 used a single number, the
# mantle's 3300 kg m$^{-3}$.
#
# Take the floor away and the choice becomes the physics. A boundary with no
# condition on it is stress-free, and stress-free in the *excess* pressure means
# that the pressure at the bottom of the box is always the weight of the
# reference column. Choose the reference to be the layered column the model
# starts from, and that sentence is Airy's: every column of the deformed model
# weighs what the undeformed one did, and mantle crossing the base makes up the
# difference.
#
# In the driver that is three changes, and one of them is a deletion:
#
# ```python
# rho_ref = material_field(ls_ref, densities)   # from level sets that are never advected
# approximation = BoussinesqApproximation(0, mu=mu, g=1.0, RaB=B, delta_rho=rho - rho_ref)
# del bcs[boundary.bottom]                      # was {"uy": 0}
# ```
#
# The reference profile is built from copies of the initial level sets that stay
# where they are, so it starts out equal to the density field and the model
# begins at rest. The yield criterion still needs the total pressure, and takes
# the weight of the same reference column for the part the solver leaves out.
#
# The surface load follows the same bookkeeping. G-ADOPT assembles it from the
# free surface's own density contrast plus the interior buoyancy at the
# boundary, so the driver passes $\rho_{\text{ref}}$ for the first and the two
# sum to the density of the rock that is actually at the surface (T11,
# section 1). The next section measures that sum.

# %% [markdown]
# ## 3. Benchmark one: what does the surface weigh?
#
# Put a cosine of topography on a box of uniform viscosity $\mu$ and let it go.
# With free-slip walls and base, wavenumber $k$ and depth $D$, it decays as
# $e^{-t/\tau}$ with
#
# $$\tau = \frac{2 k \mu}{\rho g}\;
#   \frac{Dk + \sinh Dk\,\cosh Dk}{\sinh^2 Dk}$$
#
# (Kramer et al. 2012). Everything in that expression is set by the experiment
# except $\rho$, the density of the load. So the measured decay time is a
# measurement of the density the free surface is really pressing on the flow
# with — whatever was intended. The interior is 2700 kg m$^{-3}$ and buoyancy is
# written against 3300, as in the drivers.

# %%
relax = driver("--benchmark", "relaxation", "--fs-theta", 0.5)
print(f"decay time: {relax['tau_over_analytic']:.4f} of the analytic "
      f"{relax['tau_analytic_kyr']:.0f} kyr")
print(f"load density: {relax['load_density']:.1f} kg/m3, "
      f"for rock of {relax['rho']:.0f}")

# %%
t = np.array(relax["time_kyr"])
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.semilogy(t, np.exp(-t / relax["tau_analytic_kyr"]) * relax["amplitude_m"][0],
            "k-", lw=1.2, label="analytic, load density 2700 kg m$^{-3}$")
ax.semilogy(t, np.exp(-t / relax["tau_analytic_kyr"] * 2100.0 / 2700.0)
            * relax["amplitude_m"][0], color="0.6", lw=1.2, ls="--",
            label="analytic, 2100 kg m$^{-3}$")
ax.semilogy(t, relax["amplitude_m"], "o", color="C3", ms=4, label="model")
ax.set(xlabel="time (kyr)", ylabel="amplitude of the cosine (m)")
ax.legend(fontsize=9, frameon=False)
ax.grid(alpha=0.3)
finish(fig)

# %% [markdown]
# The model sits on the line for 2700. The dashed line is what the same model
# gives if the free surface is handed the rock density itself rather than the
# reference density — 2700 + (2700 − 3300) = 2100 kg m$^{-3}$, a restoring force
# 22% too small and a decay time 29% too long. Nothing about such a run looks
# wrong; it just relaxes at the wrong rate. A decay time is cheap, and it is the
# only one of these checks that tests the load through the flow it drives rather
# than through the code that assembles it.

# %% [markdown]
# ## 4. Benchmark two: a slab on a floating column
#
# Now the base. Leave the walls where they are, seed nothing, and start with the
# surface 2 km above its reference level everywhere — a slab of upper crust laid
# on a column that was in balance. Nothing has to deform: the column can sink as
# a whole, mantle leaving through the open base, and it should stop when
# $1 - \rho_c/\rho_m$ of the slab is still above the old surface. No viscosity
# enters, so the answer is a ratio of two densities.
#
# It is also a test of the time stepping, and a sharper one than it looks. The
# surface height is advanced implicitly, inside the Stokes solve, weighted
# $\theta$ towards the new time level; the interfaces below are advected
# explicitly, after it. For a column moving as a whole, the solve balances the
# weighted surface load against the root *as it was*:
#
# $$\rho_c\,[\theta\,\eta^{n+1} + (1-\theta)\,\eta^{n}]
#   = (\rho_m - \rho_c)\,(\eta^0 - \eta^{n})$$
#
# With $a = (\rho_m - \rho_c)/\rho_c$ that is a recurrence,
#
# $$\eta^{n+1} = \frac{a\,\eta^0 - (a + 1 - \theta)\,\eta^{n}}{\theta}$$
#
# whose fixed point is the Airy value and whose error is multiplied each step by
# $-(a + 1 - \theta)/\theta$. It converges only if
#
# $$\theta > \frac{1 + a}{2} = \frac{\rho_m}{2\rho_c}$$

# %%
a = (RHO_M - RHO_C) / RHO_C
print(f"a = {a:.4f};  stable for theta > {0.5 * (1 + a):.3f}")
for theta in (0.5, *sorted(THETAS)):
    print(f"  theta = {theta:.1f}: error multiplied by {-(a + 1 - theta) / theta:+.3f} per step")

# %% [markdown]
# G-ADOPT's default is $\theta = 0.5$, the Crank–Nicolson weighting, which is the
# more accurate choice for a surface over a rigid floor and is on the wrong side
# of that limit here: the column overshoots by 44% more each step and the run is
# gone in four. The driver refuses it rather than let it start.

# %%
print(driver("--benchmark", "slab-drop", "--fs-theta", 0.5, check=False))

# %%
drops = {theta: driver("--benchmark", "slab-drop", "--fs-theta", theta)
         for theta in THETAS}
for theta, r in drops.items():
    print(f"theta = {theta}: {r['measured_ratio']:.4f} of the slab left standing "
          f"after {r['steps']} steps; Airy says {r['expected_ratio']:.4f}")


# %%
def recurrence(theta, n):
    eta = [1.0]
    for _ in range(n):
        eta.append((a - (a + 1 - theta) * eta[-1]) / theta)
    return np.array(eta)


fig, ax = plt.subplots(figsize=(6.5, 3.6))
for theta, colour in zip(THETAS, ("C3", "C0")):
    r = drops[theta]
    n = np.arange(len(r["ratio_by_step"]))
    ax.plot(n, recurrence(theta, n.size - 1), "-", color=colour, lw=1.0)
    ax.plot(n, r["ratio_by_step"], "o", color=colour, ms=4,
            label=rf"model, $\theta$ = {theta}")
ax.axhline(1 - RHO_C / RHO_M, color="k", lw=0.8, ls=":")
ax.set(xlabel="step", ylabel="surface height / slab thickness")
ax.legend(fontsize=9, frameon=False)
ax.grid(alpha=0.3)
finish(fig)

# %% [markdown]
# The lines are the recurrence and the points are the model; the dotted line is
# Airy. With $\theta = 1$ the first step sinks the *whole* slab, because the
# solve sees a root of zero and nothing to hold the load up; the second gives
# back the fraction $a$ of it; and the alternation dies at a rate of $a$ per
# step. The smaller $\theta$ follows its own, slower recurrence to the same
# place.
#
# Two things are worth carrying away. The physics was never in doubt — a
# floating column has an equilibrium and the model finds it — but **whether a
# scheme can reach an equilibrium is a property of the scheme**, and here it
# depends on a density ratio. And the first-step overshoot is the price of the
# explicit interfaces: in a driven model the surface responds to each step's
# *new* thickening as if it had no root yet. Over forty steps of steady
# shortening that lag is a few percent of the topography, and section 7 measures
# it.

# %% [markdown]
# ## 5. The same shortening on both floors
#
# T13's shortening experiment in a box twice as wide, once on a rigid floor and
# once on the open one. The walls move at the same speed for the same 6.4 Myr, so
# the same 32 km of convergence goes into each. Everything else is identical. The
# two runs know nothing of each other, so they are started together, one process
# each.

# %%
common = ("--nx", NX, "--ny", NY, "--width-km", WIDTH_KM, "--steps", STEPS,
          "--dt-max", DT_MAX, "--crust-km", CRUST_KM)
floors = {"rigid": ("--base", "rigid", "--fs-theta", 0.5),
          "open": ("--base", "open")}
with ThreadPoolExecutor(JOBS) as pool:        # each run is a process of its own
    started = {k: pool.submit(driver, *common, *args, "--out", f"t17_{k}.npz")
               for k, args in floors.items()}
runs = {k: job.result() for k, job in started.items()}
data = {k: np.load(f"t17_{k}.npz") for k in runs}

print(f"{'floor':>6} {'steps':>7} {'topography (km)':>20} {'mean':>7} "
      f"{'Moho (km)':>15} {'W50':>7} {'peak':>6}")
for k, r in runs.items():
    lo, hi = r["topography_km"]
    print(f"{k:>6} {r['steps_completed']:>4}/{r['steps_requested']} "
          f"{lo:>+9.1f} to {hi:>+6.1f} {r['topography_mean_km']:>+7.2f} "
          f"{r['moho_km'][0]:>7.1f} to {r['moho_km'][1]:>4.1f} "
          f"{r['w50']:>7} {r['strain_max_final']:>6.2f}")

# %%
fig, ax = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True)
for k, colour in (("rigid", "0.55"), ("open", "C3")):
    d = data[k]
    ax[0].plot(d["x_km"], d["topography_km"], color=colour, lw=1.8,
               label=f"{k} floor")
    ax[1].plot(d["x_km"], d["moho_km"], color=colour, lw=1.8)
ax[0].axhline(0.0, color="k", lw=0.6)
ax[1].axhline(CRUST_KM, color="k", lw=0.6, ls=":")
ax[0].set(ylabel="surface (km)")
ax[1].set(xlabel="distance (km)", ylabel="Moho depth (km)")
ax[1].invert_yaxis()
ax[0].legend(fontsize=9, frameon=False, loc="upper right")
for axis, letter in zip(ax, "ab"):
    axis.text(0.012, 0.9, letter, transform=axis.transAxes, fontweight="bold")
    axis.grid(alpha=0.3)
finish(fig)

# %% [markdown]
# **(a)** the surface and **(b)** the Moho after 32 km of convergence; the dotted
# line is the Moho the model started with.
#
# On the rigid floor the whole surface has gone up, the mountain with it, and
# the Moho has come up too: the mesh is fixed, so the floor acts as a conveyor
# and crust leaves through the top of the box. On the open floor the surface
# stays near where it began, a belt 6 km high stands over a root three times as
# deep, and on either side of the belt the surface has gone *down*.

# %%
for k in ("rigid", "open"):
    d = data[k]
    fig = plotting.field_panel(
        d["strain"], d["x_km"], d["depth_km"], kind="strain_rate",
        label=f"plastic strain, {k} floor", vx=d["vx"], vz=d["vz"], every=40,
        width_cm=17.0,
    )
    fig.grdcontour(grid=plotting.to_grid(d["density"], d["x_km"], d["depth_km"]),
                   levels=[2800, 3100], pen="0.9p,white")
    fig.show()

# %% [markdown]
# Accumulated plastic strain with the flow field, on the rigid floor (upper
# panel) and the open one (lower). The white lines are the two interfaces: the
# base of the upper crust and the Moho.

# %% [markdown]
# ## 6. Where the rock goes
#
# The walls push the same area of rock into both boxes. The mesh is fixed, so
# what comes in through the sides has to leave through the top or the bottom,
# and the two floors differ in nothing but which.

# %%
pushed_in = runs["open"]["shortening_percent"] / 100 * WIDTH_KM * 100.0
print(f"pushed in through the walls: {pushed_in:.0f} km2 per km along strike\n")
print(f"{'floor':>6} {'through the top':>18} {'through the base':>18}")
for k, r in runs.items():
    up = r["topography_mean_km"] * WIDTH_KM
    print(f"{k:>6} {up:>12.0f} km2 {pushed_in - up:>14.0f} km2   "
          f"({100 * up / pushed_in:.0f}% up)")

# %% [markdown]
# The rigid floor sends all of it up. The open floor sends one part in twenty up
# and the rest down — less than Airy's fifth, because that fraction belongs to
# the crust and the box is a 100 km column of which the crust is a third. The
# mantle lithosphere below it has the reference density, so its thickening
# displaces its own weight and goes down entire. Section 1's sum over the layers,
# for the mean thickening here, gives

# %%
strain = runs["open"]["shortening_percent"] / 100
by_hand = sum(strain * layer.thickness_km * (1 - layer.density / RHO_M)
              for layer in COLUMN[:-1])
print(f"mean surface height by hand:  {by_hand:+.3f} km")
print(f"in the model:                 {runs['open']['topography_mean_km']:+.3f} km")

# %% [markdown]
# The model stands 4% under the estimate. The next section finds where that goes.

# %% [markdown]
# ## 7. Verification: weighing the columns
#
# The slab of section 4 moved as one piece. A mountain belt does not, and no
# single column of it has to be in Airy balance: the plate has strength, and
# strength can hold a column above or below the level at which it would float.
#
# What must still hold is the balance of the whole. With free-slip walls and an
# open base nothing outside the box carries any vertical force, so the weight of
# all the topography equals the weight of all the mantle displaced. For each
# column, define the height at which it *would* float,
#
# $$\eta_{\text{iso}}(x) = -\frac{1}{\rho_s}\int (\rho - \rho_{\text{ref}})\,dz$$
#
# from the density field alone. Its mean must equal the mean of the actual
# topography; the difference between the two, column by column, is what the
# strength of the plate is carrying.

# %%
d = data["open"]
x, topo, iso = d["x_km"], d["topography_km"], d["isostatic_km"]
mean = lambda f: np.trapezoid(f, x) / np.ptp(x)
print(f"mean topography          {mean(topo):+.3f} km")
print(f"mean floating height     {mean(iso):+.3f} km")
print(f"difference               {100 * (mean(topo) / mean(iso) - 1):+.1f}%")
print(f"\ncolumn by column, topography minus floating height: "
      f"{(topo - iso).min():+.1f} to {(topo - iso).max():+.1f} km")

# %%
fig, ax = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True)
ax[0].plot(x, topo, "C3", lw=1.8, label="topography")
ax[0].plot(x, iso, "k--", lw=1.2, label="height at which each column floats")
ax[0].axhline(0.0, color="k", lw=0.6)
ax[0].set(ylabel="km")
ax[0].legend(fontsize=9, frameon=False, loc="upper right")
ax[1].fill_between(x, topo - iso, 0.0, color="0.75")
ax[1].plot(x, topo - iso, "k", lw=1.0)
ax[1].set(xlabel="distance (km)", ylabel="carried by the plate (km)")
for axis, letter in zip(ax, "ab"):
    axis.text(0.012, 0.9, letter, transform=axis.transAxes, fontweight="bold")
    axis.grid(alpha=0.3)
finish(fig)

# %% [markdown]
# **(a)** the surface of the open-floor model and the height at which each of
# its columns would float; **(b)** their difference.
#
# The two means agree to about two percent, and the sign of the difference is
# the lag of section 4: the surface answers each step's thickening before the
# root has been advected into place, so it stands one step's growth below where
# the density field says it should. One step in forty is 2.5%.
#
# That is half of the 4% by which the model stood under section 6's estimate.
# The other half is in the layers themselves, and the cell below weighs them:

# %%
convergence = strain * WIDTH_KM                    # km of wall motion, both walls
held = {COLUMN[0].name: np.trapezoid(d["upper_km"] + topo, x),
        COLUMN[1].name: np.trapezoid(d["moho_km"] - d["upper_km"], x)}
print(f"{'layer':>12} {'at the start':>13} {'pushed in':>10} {'now':>9} {'missing':>9}   (km2)")
for layer in COLUMN[:-1]:
    start, came = layer.thickness_km * WIDTH_KM, layer.thickness_km * convergence
    print(f"{layer.name:>12} {start:>13.0f} {came:>10.0f} {held[layer.name]:>9.0f} "
          f"{start + came - held[layer.name]:>+9.0f}")

# %% [markdown]
# The estimate assumed the box holds exactly the crust the walls pushed in. It
# holds a little less upper crust than that and a little more lower crust. Two
# things contribute: the interface between the layers drifts slightly as the
# level set is re-sharpened every step, and the walls deliver the column that
# stands beside them, not the reference one, once the plate there has bent.
# Lower crust is the heavier of the two, so the columns float that much lower.
#
# Column by column the picture is very different, and it is the result of the
# notebook. The belt stands up to 3 km *above* the height at which it would
# float. The surface beside it lies *below*, in two troughs, by nearly 6 km on
# one side and 4 km on the other. And beyond the troughs, 100 to 125 km from the
# axis, the surface rises again by nearly 2 km before settling towards the
# walls.
#
# That is **flexure**. A plate with strength does not let each column find its
# own level: the belt and its root load the plate, the plate bends, and the bend
# carries the load sideways — down into a **foreland basin** on each side, up
# into a **forebulge** beyond it. Nothing was added to the model to produce
# this. The rheology is T13's; the only change is that the floor no longer
# forbids it.
#
# It is also why the box is 400 km wide. In a 200 km box the walls stand 100 km
# from the axis, where the forebulge is, and a free-slip wall is a mirror: the
# bulge and its reflection add, and the surface at the walls rises to 4.7 km
# against a belt of 6.3.
#
# The amplitudes are those of a model with no erosion and no sediment. A real
# foreland basin fills as it forms, and a real range is cut down as it rises;
# here a hole more than 4 km deep stays a hole.

# %% [markdown]
# ## 8. What this model leaves out
#
# * **Erosion and sedimentation.** The surface only moves with the rock.
# * **Thermal buoyancy.** Density depends on material, not temperature, so a
#   cold, thickened mantle lithosphere is no heavier than the mantle around it
#   and never pulls the belt down or drips away.
# * **Everything below 100 km.** The open base treats what lies beneath as a
#   fluid with no viscosity and the reference density. It holds the column up
#   and offers no other resistance.
# * **Subduction.** Convergence is symmetric and pure shear at the walls; there
#   is no slab and no polarity.
#
# What it gains is the one thing T13 could not have: a surface whose height
# means something. T18 uses it to ask what the temperature of the plate does to
# the mountain belt built from it.

# %% [markdown]
# ## Extend this
#
# * Set `WIDTH_KM = 200` and `NX = 48` and look at the walls. How high do they stand, and what does section 7's lower panel look like now?
# * Add 0.7 to `THETAS`. Before running, use the recurrence to predict the first three surface heights; one of them is negative. What would that mean for a real slab?
# * Section 4 lays a slab *on* the column. Run the benchmark with `--eta0-km -2` instead, a slab taken away. Does the column rise to the same fraction?
# * Halve the convergence rate by adding `"--rate-cm-yr", 0.125` to `common`: the same forty steps then take twice as long to bring the same 32 km together. Which part of section 7's difference changes, the belt or the basins, and why would a plate that creeps care about the rate?
# * At the axis, compare the height of the belt with the depth of its root. How far is the ratio from the layer-by-layer Airy value, and in which direction?
#
# ## References
#
# * Airy, G.B. (1855). On the computation of the effect of the attraction of mountain-masses, as disturbing the apparent astronomical latitude of stations in geodetic surveys. *Phil. Trans. R. Soc. Lond.* 145, 101–104. https://doi.org/10.1098/rstl.1855.0003
# * Kramer, S.C., Wilson, C.R. & Davies, D.R. (2012). An implicit free surface algorithm for geodynamical simulations. *Phys. Earth Planet. Inter.* 194–195, 25–37. https://doi.org/10.1016/j.pepi.2012.01.001
#
# **Next:** T18 keeps this box and changes the temperature at the Moho, from a
# craton's to a young plate's.
