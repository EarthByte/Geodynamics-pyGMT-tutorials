# %% [markdown]
# # T19 — Melt, and what it does to thick crust
#
# **Cluster F — Part 5, orogens.** Requires the container.
#
# T16 kept a clock on thickened crust and found that, given tens of millions of
# years, its lower half melts. T18 built a mountain belt on a lithosphere hot
# enough for that and did not let it happen. This notebook does.
#
# The model is a plateau that already exists: crust thickened to twice its
# thickness fifty million years ago, standing beside the lithosphere it was made
# from, the two floating in balance. Nothing pushes. The walls stand still, and
# whatever happens is the crust's own doing. The same plateau is run three
# times, and the three differ in one thing only — what melt is allowed to do to
# viscosity.
#
# What melt does first is spectacular. Where the plateau ends, its lower crust
# sets off at 4 or at 18 cm/yr, depending on the rule, against 0.6 cm/yr for
# the same plateau without weakening. What it does in two million years is
# less than that start promises, and little of it shows at the surface. The plateau sinks by a few hundred metres of its six and a half
# kilometres, and its margin stays where it was and as steep as it was. The
# difference is at depth: the lower crust drains from under the plateau and
# collects under its margin, where it turns the gentle flank of the root into a
# front and moves it out by up to 9 km. Then it all but stops, because the weak
# layer ends where the melt ends, and a channel that ends cannot empty.
#
# That is the difference between this plateau and the published picture of
# crust oozing out from under Tibet (Clark & Royden 2000), and the last section
# measures it. On the way, the melting itself is verified: a column in which
# nothing moves is run in the flow model and laid beside the column solver of
# T16.
#
# ## Learning objectives
#
# 1. Put melting into a flow model as algebra on fields it already has — a melt fraction from temperature and pressure, and three things that respond to it — and say where each is evaluated and why it lags.
# 2. Check the pieces against answers known in advance: melt fraction and latent heat against the column of T16, and a whole run against what a closed, floating box must conserve.
# 3. Start a model from an orogen that already exists, and have it start afloat.
# 4. Use lubrication theory to decide whether a weak layer is flowing as a channel, and say what a channel needs besides weakness.
# 5. Judge a scaling law by the assumption it rests on.
#
# ## Prerequisites and runtime
#
# * T16 (the melting model and the clock), T17 (the floating box).
#   **Requires the container.**
# * **Measured runtime: about 13 minutes on two cores.** Two benchmark
#   runs and four model runs.

# %%
# === USER CONFIGURATION ===
HEAT = (2.0e-6, 0.75e-6)   # heat production of upper and lower crust, W/m3: T16's column
FACTOR = 2.0               # the plateau's crust is this many times the foreland's 35 km
INCUBATION_MYR = 50.0      # how long ago it was thickened
PLATEAU_KM = 150.0         # the plateau's edge, from the left wall: the middle of a ramp ...
RAMP_KM = 60.0             # ... this wide, from the plateau's top down to the foreland
NX, NY = 96, 24
WIDTH_KM = 400.0
TIME_MYR = 2.0             # how long the plateau is left to itself
DT_MAX = 1e-3              # longest timestep: 40 kyr; section 4 says why not T17's 160
DT_FIRST = 1e-4            # the first step, 4 kyr; each later one may be 30% longer
MU_MIN = 1e19              # lower limit on viscosity, Pa s
JOBS = 2                   # model runs side by side; each uses one core

# %%
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import column as CO
from geodynkit import lithosphere as LI
from geodynkit import melting as ME
from geodynkit import plotting

DRIVER = os.path.join("..", "tools", "gadopt_orogen_case.py")
MYR, YEAR = CO.SECONDS_PER_MYR, CO.SECONDS_PER_MYR / 1e6
CRUST_KM, T_BASE = 35.0, 1613.0
melt = ME.CRUST
RULES = {      # what melt does to viscosity; density and latent heat respond in all three
    "none": ("--melt", "ramp", "--melt-feedbacks", "density", "latent"),
    "ramp": ("--melt", "ramp"),
    "log-ramp": ("--melt", "log-ramp"),
}
COLOURS = {"none": "0.45", "ramp": "C3", "log-ramp": "C1"}
NAMES = {"none": "no weakening", "ramp": "published ramp",
         "log-ramp": "ramp in log-viscosity"}


def celsius(kelvin):
    return np.asarray(kelvin) - 273.15


def driver(*args):
    """Run the orogen driver and return its RESULT dict."""
    cmd = [sys.executable, DRIVER, *map(str, args)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    raise RuntimeError(f"no result:\n{p.stderr[-1500:]}")


def side_by_side(jobs):
    """Run `jobs`, a dict of name -> driver arguments, JOBS at a time."""
    with ThreadPoolExecutor(JOBS) as pool:
        started = {k: pool.submit(driver, *args) for k, args in jobs.items()}
    return {k: job.result() for k, job in started.items()}


def finish(fig):
    """Lay the figure out, check that no lettering collides, and show it."""
    fig.tight_layout()
    plotting.check_text(fig)
    plt.show()


def running(f, s):
    """The integral of f ds from the first point to each point (trapezoid rule)."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))])


def crossing(x_km, height, level):
    """Where a surface that falls from left to right first drops below `level`."""
    i = int(np.argmax(np.asarray(height) < level))
    x0, x1, h0, h1 = x_km[i - 1], x_km[i], height[i - 1], height[i]
    return x0 + (x1 - x0) * (h0 - level) / (h0 - h1)


# %% [markdown]
# ## 1. The plateau, from T16's clock
#
# The column is T16's: the lithosphere of Part 3 with the heat production of
# Beaumont et al. (2004), its crust doubled, the mantle root beneath it gone, so
# that the base of the box is at the adiabat. `column.incubate` thickens it and
# follows it; this notebook takes the temperature it has reached after
# `INCUBATION_MYR` and hands it to the flow model as a file.

# %%
upper, lower, mantle = LI.scaled_column(CRUST_KM)
reference = (replace(upper, heat_production=HEAT[0]),
             replace(lower, heat_production=HEAT[1]), mantle)
history, layers = CO.incubate(reference, FACTOR, INCUBATION_MYR, mantle="no root",
                              T_base=T_BASE, melt=melt)
z_col, t_col = history.z / 1e3, history.time / MYR
T_col, M_col = history.T[-1], history.melt[-1]
moho_col = sum(lay.thickness_km for lay in layers[:-1])
P_col = LI.lithostatic_pressure(z_col, layers)
depth_col = z_col[-1] + z_col[0]


def save_geotherm(path, T):
    """Depth below the column's surface (km) and temperature (K), for the driver."""
    np.savetxt(path, np.column_stack([np.r_[0.0, z_col, depth_col],
                                      np.r_[273.0, T, T_BASE]]), fmt="%.4f")


save_geotherm("t19_plateau.txt", T_col)


def extent(mask):
    return f"{z_col[mask].min():.0f}–{z_col[mask].max():.0f} km" if mask.any() else "none"


print(f"crust {moho_col:.0f} km thick, {INCUBATION_MYR:.0f} Myr after thickening:")
print(f"  Moho at {celsius(np.interp(moho_col, z_col, T_col)):.0f} °C, "
      f"middle of the crust at {celsius(np.interp(moho_col / 2, z_col, T_col)):.0f} °C")
print(f"  partly molten            {extent(M_col > 0)}")
print(f"  melt fraction above {melt.weak_start:.2f}  {extent(M_col > melt.weak_start)}")
print(f"  at the cap of {melt.cap:.2f}        {extent(M_col >= melt.cap - 1e-6)}")

eta_col = {}
for rule in ("none", "ramp", "log-ramp"):
    eta = np.empty_like(z_col)
    bottoms = np.cumsum([lay.thickness_km for lay in layers])
    for i, lay in enumerate(layers):
        sel = (z_col < bottoms[i]) & (z_col >= (bottoms[i - 1] if i else 0.0))
        eta[sel] = LI.dislocation_creep_viscosity(lay, T_col[sel], 1e-15, P_col[sel])
    if rule != "none":
        eta = eta * melt.viscosity_factor(M_col, form=rule)
    eta_col[rule] = np.clip(eta, MU_MIN, 1e26)
print(f"\nviscosity at 1e-15 /s, by what melt does to it (Pa s):")
print(f"{'depth':>8}" + "".join(f"{NAMES[r]:>24}" for r in eta_col))
for d in (30.0, 40.0, 50.0, 60.0, 68.0):
    i = np.argmin(np.abs(z_col - d))
    print(f"{d:>5.0f} km" + "".join(f"{eta_col[r][i]:>24.1e}" for r in eta_col))

# %% [markdown]
# Fifty million years after thickening, the lower 40 km of the crust is partly
# molten and all of the lower crust holds more than 15% melt, though none of it
# has reached the cap. This is the state T16 singled out. The lower crust is a
# strong rock — at these temperatures and a strain rate of 10⁻¹⁵ s⁻¹ its flow
# law still gives 10²² Pa s, within a factor of five either way — and what
# melt does to it depends on how the rule is drawn. The published ramp, linear
# in viscosity between melt fractions of 0.15 and 0.30 (Rey, Teyssier & Whitney
# 2009), takes off a factor of two at 40 km and a factor of fifty at 60. The
# same ramp drawn in log-viscosity takes off a factor of thirty at 40 km and
# has reached the model's lower limit by 60. So there are three plateaux to
# run: one with a strong lower crust, one with a weak one, and one in between,
# at the same temperatures and with the same melt.

# %% [markdown]
# ## 2. Melt in the flow model
#
# The driver gains one block, and all of it is algebra on fields the model
# already carries:
#
# ```python
# P = (p_reference + p_lagged) * STRESS                    # total pressure, Pa
# theta = clip((T - T_solidus(P)) / (T_liquidus(P) - T_solidus(P)), 0, 1)
# M = min(2.0684*theta - 4.0564*theta**2 + 2.988*theta**3, cap)   # of crust
#
# viscosity *= factor(M) ** crust_fraction                 # the ramp, or its log form
# density   *= 1 - 0.13 * M * crust_fraction
# rhocp      = 1 + (L / cp) * dM/dT                        # latent heat, in the energy equation
# ```
#
# The melt fraction is the cubic of McKenzie & Bickle (1988) between a solidus
# and a liquidus that curve with pressure, as in T16, and the cap stands for
# melt that would have left. Three choices in the block are worth a sentence
# each.
#
# **The pressure is the total pressure.** The Stokes solve returns pressure in
# excess of the reference column's weight (T17), and under a plateau that excess
# is the weight of the plateau. The solidus needs all of it. The solver's part
# is taken from the previous step, so that the melt field stands still while
# the flow is solved for.
#
# **Each feedback is blended the way its property already is.** The level set
# smears the Moho over a cell or so. Density is averaged arithmetically across
# it and viscosity geometrically, so the density change is scaled by the crust
# fraction and the viscosity factor is raised to it. Scaling the melt fraction
# itself and then applying the ramp would be wrong in a way that matters: the
# published ramp does nearly all its work in the last few percent of melt below
# the cap (T16, section 5), and a crust fraction of 0.95 would undo most of it.
#
# **Latent heat is lagged.** G-ADOPT's energy equation carries a factor
# `rhocp` on the time derivative and on advection alike, which is exactly what
# an effective heat capacity needs; a subclass of its Boussinesq approximation
# returns $1 + (L/c_p)\,\partial M/\partial T$, evaluated on the temperature of
# the previous step so that the solve stays linear. T16 showed that this form
# loses a few percent of the latent heat where the secant form loses none. The
# next section measures what that costs here.

# %% [markdown]
# ## 3. Check one: a column in which nothing moves
#
# Take the plateau's column alone, wall to wall, with walls that stand still,
# and let melt do one thing only: take up heat. Nothing is out of balance, so
# the flow solver has nothing to do, and what remains is conduction, heat
# production and melting — in the full driver, mesh, time stepping and all. The
# column solver of T16 can be laid beside that. It conserves enthalpy to one
# part in a hundred thousand and was itself tested against a similarity
# solution.
#
# The test is the last ten million years of the incubation: start both from the
# temperature the column had 10 Myr before `INCUBATION_MYR`, and compare where
# they arrive. The driver's thermal model is plainer than T16's — one
# conductivity and one volumetric heat capacity for every layer — so the column
# solver is run with the driver's values, which the benchmark reports.

# %%
STILL_MYR = 10.0
k_start = np.argmin(np.abs(t_col - (INCUBATION_MYR - STILL_MYR)))
save_geotherm("t19_still_start.txt", history.T[k_start])

still_common = ("--benchmark", "still-column", "--plateau-geotherm", "t19_still_start.txt",
                "--crust-km", moho_col, "--heat-production", *HEAT,
                "--time-myr", STILL_MYR, "--ny", 50)
still = side_by_side({
    "with latent heat": (*still_common, "--melt-feedbacks", "latent",
                         "--out", "t19_still_latent.npz"),
    "without": (*still_common, "--melt-feedbacks", "--out", "t19_still_plain.npz"),
})

thick = LI.scaled_column(moho_col)                  # the driver's column, 70 km of crust
checks = {}
for name, r in still.items():
    d = np.load(r["output"])
    th = r["thermal"]
    zc = CO.cell_centres(100.0, 400)
    zc_km = zc / 1e3
    A = np.select([zc_km < moho_col / 2, zc_km < moho_col], th["heat_production"][:2],
                  th["heat_production"][2])
    h = CO.evolve_column(
        np.interp(zc_km, d["depth_km"], d["start_temperature"]), zc,
        STILL_MYR * MYR / 400, 400, conductivity=th["conductivity"],
        heat_production=A, density=th["density"], cp=th["heat_capacity"],
        T_top=th["T_top"], T_bottom=th["T_bottom"],
        melt=melt if name == "with latent heat" else None,
        pressure=LI.lithostatic_pressure(zc_km, thick), melt_mask=zc_km < moho_col,
        save_every=400)
    checks[name] = dict(d=d, column=np.interp(d["depth_km"], zc_km, h.T[-1]),
                        budget=h.budget_error[-1])
    inside = (d["depth_km"] > 2.0) & (d["depth_km"] < 98.0)     # away from both ends
    print(f"{name:>17}: {r['steps']} steps, fastest motion {r['u_max']:.0e}; "
          f"flow model and column differ by at most "
          f"{np.abs(d['temperature'] - checks[name]['column'])[inside].max():.2f} K")

d_on, d_off = checks["with latent heat"]["d"], checks["without"]["d"]
warming = d_off["temperature"] - d_off["start_temperature"]
held = d_off["temperature"] - d_on["temperature"]
i_held = held.argmax()
print(f"\nin {STILL_MYR:.0f} Myr the column warms by up to {warming.max():.0f} K; "
      f"latent heat holds it back by up to {held.max():.1f} K, at {d_on['depth_km'][i_held]:.0f} km")
print(f"the same number from the column solver: "
      f"{(checks['without']['column'] - checks['with latent heat']['column']).max():.1f} K")

# %%
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
zd = d_on["depth_km"]
ax[0].plot(celsius(d_on["start_temperature"]), zd, color="0.6", lw=1.5, label="start")
for name, colour in (("without", "C0"), ("with latent heat", "C3")):
    ax[0].plot(celsius(checks[name]["column"]), zd, colour, lw=1.6,
               label=f"column solver, {name}")
    ax[0].plot(celsius(checks[name]["d"]["temperature"][::5]), zd[::5], "o", color=colour,
               ms=3.5, label=f"flow model, {name}")
    ax[1].plot(checks[name]["d"]["temperature"] - checks[name]["column"], zd, colour, lw=1.6)
ax[1].plot(-held, zd, "k--", lw=1.2, label="what latent heat does")
ax[0].set(xlabel="temperature (°C)", ylabel="depth (km)", xlim=(600, 1200), ylim=(80, 20))
ax[1].set(xlabel="temperature difference (K)")
ax[0].legend(fontsize=9, frameon=False, loc="lower left")
ax[1].legend(fontsize=9, frameon=False, loc="lower left")
for a, letter in zip(ax, "ab"):
    a.axhline(moho_col, color="0.4", lw=0.8, ls="--")
    a.text(0.96, 0.93, letter, transform=a.transAxes, ha="right", fontweight="bold")
    a.grid(alpha=0.3)
finish(fig)

# %% [markdown]
# **(a)** Temperature through the lower part of the plateau's column at the
# start and `STILL_MYR` later, from the flow model (points) and the column
# solver (lines). **(b)** Flow model minus column solver, with and without
# latent heat; the dashed line is the effect of the latent heat itself, for
# scale. The horizontal dashes mark the Moho.
#
# Over ten million years the column warms by up to 64 K, and latent heat holds
# its molten part back by up to 19 K. The flow model and the column solver
# agree on both to 0.4 K. They agree equally well with latent heat and without
# it, so the 0.4 K belongs to the two discretisations — a 2 km finite-element
# mesh against 250 m finite-volume cells — and not to the melting: the lagged
# heat capacity costs nothing that can be seen at this timestep. The test would
# have caught the alternative. Leave the latent heat out of the driver, and its
# curve in panel (b) follows the dashed line.

# %% [markdown]
# ## 4. The plateau, afloat
#
# Now the two-dimensional model. `--plateau-km` gives the left `PLATEAU_KM` of
# the box the thick column and blends it into the foreland across `RAMP_KM`.
# Three things about how it does that are not obvious.
#
# **The mesh stops at the reference level and the plateau does not.** A plateau
# stands kilometres above the foreland, and the model carries that as a surface
# height, which is a load and nothing else (T11). So the thick column is hung
# from its own surface: if the plateau is $h$ high, its layers sit $h$
# shallower in the mesh than their thicknesses add up to, and the rock at mesh
# depth $z$ has the temperature the column has at $z + h$.
#
# **$h$ is found, not given.** It is the height at which the plateau's column
# floats on the reference one — T17's sum, taken from the model's own density
# field, melt included — and it depends on where the layers are put, which
# depends on $h$. The driver iterates; the dependence is weak and five passes
# settle it to a metre. The surface is then set to the floating height of every
# column, so the model starts in Airy balance everywhere.
#
# **The melt law needs a pressure before there has been a solve.** So the
# driver makes one, at rest, takes its pressure, and settles again.
#
# The three runs start from the same plateau. Density and latent heat respond
# to melt in all of them; only the viscosity rule differs.
#
# One number in the configuration is different from T17's: the timestep cap.
# The Moho under this plateau separates two weak layers, molten lower crust and
# asthenosphere, with 400 kg m$^{-3}$ between them. An interface like that
# relaxes quickly, and the driver advects interfaces explicitly: a step longer
# than the relaxation time overshoots, and the next overshoots back. At T17's
# cap the weak runs develop exactly that within the first million years; at a
# quarter of it they do not. (The free surface itself is safe at any step: it
# is solved for with the flow.)

# %%
def plateau(dt_max=DT_MAX):
    """Driver arguments for the plateau; everything but the viscosity rule."""
    return ("--nx", NX, "--ny", NY, "--width-km", WIDTH_KM, "--mode", "static",
            "--base", "open", "--crust-km", CRUST_KM, "--heat-production", *HEAT,
            "--plateau-km", PLATEAU_KM, "--plateau-ramp-km", RAMP_KM,
            "--plateau-factor", FACTOR, "--plateau-geotherm", "t19_plateau.txt",
            "--mu-min", MU_MIN, "--seed-mode", "random", "--seed-amp", 0,
            "--time-myr", TIME_MYR, "--steps", 1000, "--dt-max", dt_max,
            "--dt-first", DT_FIRST, "--dt-growth", 1.3, "--snapshots", 2)


jobs = {k: (*plateau(), *args, "--out", f"t19_{k}.npz",
            "--first-out", f"t19_{k}_first.npz", "--history", f"t19_{k}.json")
        for k, args in RULES.items()}
# A fourth run for section 7: the weakest plateau again, at half the timestep cap.
jobs["half"] = (*plateau(dt_max=DT_MAX / 2), *RULES["log-ramp"],
                "--out", "t19_half.npz", "--history", "t19_half.json")
results = side_by_side(jobs)
runs, half = {k: results[k] for k in RULES}, results["half"]
data = {k: np.load(f"t19_{k}.npz") for k in RULES}
first = {k: np.load(f"t19_{k}_first.npz") for k in RULES}
record = {k: json.load(open(f"t19_{k}.json")) for k in RULES}
x, z = data["none"]["x_km"], data["none"]["depth_km"]
RATE = runs["none"]["rate_cm_yr"]        # the driver's velocity unit, cm/yr

for k, r in runs.items():
    note = "" if r["failure"] is None else f"   STOPPED: {r['failure'][:60]}"
    print(f"{NAMES[k]:>22}: {r['steps_completed']} steps to {r['time_myr']:.2f} Myr, "
          f"{r['seconds'] / 60:.1f} min{note}")

# %%
d = data["none"]
h_plateau = float(d["start_topography_km"][0])
fig = plotting.field_panel(
    celsius(d["start_temperature"]), x, z, kind="temperature", label="temperature",
    unit="°C", series=[0, 1400, 20], contours=[400, 600, 800, 1000, 1200],
    width_cm=17.0)
melt_grid = plotting.to_grid(d["start_melt"], x, z, name="melt fraction")
fig.grdcontour(grid=melt_grid, levels=[0.01], pen="1.4p,white")
fig.grdcontour(grid=melt_grid, levels=[melt.weak_start], pen="1.4p,white,4_2:0")
for key in ("start_upper_km", "start_moho_km"):
    fig.plot(x=x, y=d[key], pen="1p,black")
fig.show()

upper_ref, lower_ref, mantle_ref = reference
airy = sum((FACTOR - 1) * lay.thickness_km * (1 - lay.density / mantle_ref.density)
           for lay in (upper_ref, lower_ref))
print(f"the plateau starts {h_plateau:.2f} km high; its extra crust alone would float "
      f"at {airy:.2f} km, and its melt makes up the rest")
print(f"in the mesh its Moho is at {d['start_moho_km'][0]:.1f} km, "
      f"{d['start_moho_km'][0] + h_plateau:.1f} km below its own surface")

# The same rock, in the column of section 1 and in the plateau of the model.
# Compared at the nodes of the mesh, every fourth sample: in between, the
# sampled field is a straight line and the melt law is not.
inside = (z + h_plateau < moho_col - 4.0) & (z > 2.0) & (np.arange(z.size) % 4 == 0)
M_model = d["start_melt"][:, 0]
M_column = np.interp(z + h_plateau, z_col, M_col)
T_model = d["start_temperature"][:, 0]
print(f"\nplateau interior against the column of section 1, at the same rock:")
print(f"  temperature differs by at most "
      f"{np.abs(T_model - np.interp(z + h_plateau, z_col, T_col))[inside].max():.1f} K")
print(f"  melt fraction differs by at most {np.abs(M_model - M_column)[inside].max():.3f} "
      f"(largest value {M_column[inside].max():.2f})")

# %% [markdown]
# The starting state: temperature, with isotherms every 200 °C. The solid white
# line encloses rock that is partly molten and the dashed one rock with a melt
# fraction above 0.15. The black lines are the base of the upper crust and the
# Moho.
#
# The plateau stands 6.5 km above its foreland: 5.3 km for the extra crust, as
# T17's sum over the layers gives, and 1.2 km more because about a quarter of
# its lower crust is melt, and melt is light. Its Moho is 63.6 km down in
# the mesh and 70 km below its own surface. The rock in the model's plateau has
# the temperature of section 1's column exactly and its melt fraction to within
# 0.007 — it is under the weight of the whole plateau, as it should be, though
# the mesh stops 6.5 km short of the plateau's top.

# %% [markdown]
# ## 5. What the melt does at once
#
# The first step, before anything has moved far.

# %%
fig = plotting.field_stack(
    [np.log10(first[k]["viscosity"]) for k in RULES], x, z,
    stamps=[f"{letter}  {NAMES[k]}" for letter, k in zip("abc", RULES)],
    kind="viscosity", label="log@-10@- viscosity (Pa s)", series=[19, 26, 0.1],
    each=lambda fig, i: [fig.plot(x=x, y=d[key], pen="0.8p,white")
                         for key in ("start_upper_km", "start_moho_km")],
    width_cm=17.0)
fig.show()

print(f"fastest flow at the first step, and where:")
for k in RULES:
    s = record[k]["steps"][0]
    print(f"{NAMES[k]:>22}: {s['u_max_cm_yr']:>6.2f} cm/yr at x = {s['u_max_at_km'][0]:.0f} km, "
          f"{s['u_max_at_km'][1]:.0f} km deep")

# %% [markdown]
# Viscosity at the first step under the three rules. The white lines are the
# two interfaces.
#
# Two things are the same in every panel. The upper crust is strong at the top
# and soft at its base, where quartz at 570 to 750 °C has come down to between
# 10²⁰ and a few times 10²¹ Pa s: this plateau has a weak layer 15 to 28 km
# down whatever melt does. And the foreland is cold and strong from top to
# bottom.
#
# What changes is the lower crust, and the mantle under it follows. Left to
# its flow law the lower crust stays between 10²² and 10²⁴ Pa s at the rates
# this plateau deforms at, a stiff beam through the plateau's middle **(a)**.
# The published ramp takes the deepest 14 km of it below 10²⁰ Pa s, most of
# that to the lower limit **(b)**, and the ramp in log-viscosity the deepest
# 27 km **(c)**. The mantle under the plateau is asthenosphere, because the
# plateau has lost its root (section 1), and how weak that is depends on how
# fast it is made to flow: 10²⁰ to 10²¹ Pa s and more under the stiff lower
# crust of (a), the model's lower limit under the other two. In (b) and (c)
# weak crust lies directly on weak mantle, with nothing strong between them.
#
# The speeds follow. Without weakening the fastest rock in the model is in the
# soft base of the upper crust where the plateau ends, and moves at 0.6 cm/yr.
# With weakening it is in the lower crust under the same place, 54 to 58 km
# down, and moves at 3.7 and at 17.7 cm/yr. These are the
# speeds of a start: of a plateau held still for fifty million years and then
# let go. Section 6 shows how long they last. First, what kind of flow is it?
#
# ### Is it a channel?
#
# A weak layer between stronger ones, much longer than it is thick, is the
# setting of lubrication theory. Flow in it is along the layer, and the
# momentum balance loses everything but
#
# $$\frac{\partial}{\partial z}\!\left(\eta\,\frac{\partial u}{\partial z}\right)
#   = \frac{\partial p}{\partial x}.$$
#
# With uniform viscosity that is Poiseuille's parabola, the picture behind every
# estimate of crustal channel flow. The model can be asked how far its own
# lower crust fits the picture. It supplies a viscosity and a pressure gradient
# at every depth, so the equation can be integrated down a column of the model
# as it stands — twice, pinned to the model's velocity at the top and at the
# bottom of the lower crust — and laid over the velocity the model has in
# between. The model solves the full two-dimensional equations and knows
# nothing of the approximation.

# %%
def lubrication(f, x_km):
    """Velocity through the lower crust at x_km: the model's, and lubrication theory's.

    Returns depths (km) and two velocity profiles (cm/yr), from the base of the
    upper crust to the Moho.
    """
    i = np.argmin(np.abs(f["x_km"] - x_km))
    eta = f["viscosity"][:, i]
    rows = np.where((f["depth_km"] >= d["start_upper_km"][i])
                    & (f["depth_km"] <= d["start_moho_km"][i]))[0]
    zz = f["depth_km"][rows] * 1e3
    u = f["vx"][rows, i] * RATE * 1e-2 / YEAR                   # m/s
    dpdx = ((f["pressure"][rows, i + 3] - f["pressure"][rows, i - 3])
            / ((f["x_km"][i + 3] - f["x_km"][i - 3]) * 1e3))
    shear = running(dpdx, zz)                                   # eta du/dz, up to a constant
    part, unit = running(shear / eta[rows], zz), running(1.0 / eta[rows], zz)
    c = ((u[-1] - u[0]) - part[-1]) / unit[-1]                  # fixed by the lower wall
    theory = u[0] + part + c * unit
    return zz / 1e3, u * YEAR * 100, theory * YEAR * 100


SECTIONS = (60.0, 120.0)        # inside the plateau, and at the head of the ramp
fig, ax = plt.subplots(1, len(SECTIONS), figsize=(9.5, 4.2), sharey=True)
print(f"{'rule':>22} {'section':>8} {'top':>6} {'Moho':>6} {'bow, model':>11} {'theory':>7}   (cm/yr)")
for a, xs, letter in zip(ax, SECTIONS, "ab"):
    for k in ("ramp", "log-ramp"):
        zz, u, theory = lubrication(first[k], xs)
        a.plot(theory, zz, COLOURS[k], lw=1.6, label=NAMES[k])
        a.plot(u[::2], zz[::2], "o", color=COLOURS[k], ms=3.5)
        line = u[0] + (u[-1] - u[0]) * (zz - zz[0]) / (zz[-1] - zz[0])
        print(f"{NAMES[k]:>22} {xs:>5.0f} km {u[0]:>6.2f} {u[-1]:>6.2f} "
              f"{np.max(u - line):>11.2f} {np.max(theory - line):>7.2f}")
    a.set(xlabel="velocity towards the foreland (cm/yr)")
    a.set_title(f"{letter}  {xs:.0f} km from the wall", loc="left", fontweight="bold",
                fontsize=10)                                  # panel letter and section
    a.grid(alpha=0.3)
ax[0].set(ylabel="depth (km)")
ax[0].invert_yaxis()
ax[0].plot([], [], "k-", lw=1.6, label="lubrication theory")
ax[0].plot([], [], "ko", ms=3.5, label="flow model")
ax[0].legend(fontsize=9, frameon=False, loc="upper right")
finish(fig)

# %% [markdown]
# Velocity through the lower crust at the first step, **(a)** inside the plateau
# and **(b)** at the head of the ramp: the model's (points) and the lubrication
# integral of the model's own viscosity and pressure gradient between the same
# two end values (lines). The table gives the velocity at the top of the lower
# crust and at the Moho, and the *bow*: how far the profile bulges beyond a
# straight line between the two.
#
# At the head of the ramp **(b)** the answer is yes. The lower crust there
# outruns the rock above it and the rock below it. Under the weaker rule its
# profile stands 7.4 cm/yr proud of a straight line between its two edges, and
# the lubrication integral makes that 7.7. Under the published ramp the weak
# layer is three or four cells of the mesh thick and the agreement is rougher,
# 1.35 against 0.90 cm/yr, with the same shape. This is channel flow, and it is
# where the pressure gradient is: under the plateau's edge.
#
# Inside the plateau **(a)** the answer is no, and the no is worth more than
# the yes. There is no bow. Velocity climbs steadily from the top of the lower
# crust to the Moho, and the Moho is where it is fastest: 2.9 cm/yr under the
# weaker rule, against 0.2 at the top. A channel has two walls. This lower
# crust has a roof and no floor, because the mantle under it is as weak as it
# is, and the two move together. Lubrication theory still describes the
# profile once it has been told how fast the Moho moves — the line follows
# the points to about a tenth of their range — but it could not have said how
# fast that is, and Poiseuille's parabola between two walls at rest is nowhere
# in the panel. Even at the head of the ramp the floor is moving, at 10 cm/yr
# under the weaker rule.
#
# So this plateau's lower crust rides on its mantle, and bows forward as a
# channel only where the plateau ends. Whether thick crust has a floor under
# its weak layer depends on what became of the mantle beneath it: on whether
# the root survived the thickening. T16 gave that question a switch, and the
# column of section 1 was made with `mantle="no root"`.

# %% [markdown]
# ## 6. Two million years
#
# Then leave the plateau alone.

# %%
def history_of(k):
    """Time (Myr), fastest flow (cm/yr), plateau height and edge position (km)."""
    steps = record[k]["steps"]
    t = np.array([s["time_myr"] for s in steps])
    u = np.array([s["u_max_cm_yr"] for s in steps])
    snaps = record[k]["snapshots"]
    ts = np.array([s["time_myr"] for s in snaps])
    height = np.array([np.interp(25.0, s["x_km"], s["topography_km"]) for s in snaps])
    edge = np.array([crossing(s["x_km"], s["topography_km"], 0.5 * h_plateau)
                     for s in snaps])
    return t, u, ts, height, edge


x0 = crossing(x, d["start_topography_km"], 0.5 * h_plateau)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
print(f"{'rule':>22} {'fastest flow, first step':>25} {'after 0.1 Myr':>14} {'at the end':>11} "
      f"{'plateau':>9} {'edge':>8}")
for k in RULES:
    t, u, ts, height, edge = history_of(k)
    ax[0].semilogy(t, u, COLOURS[k], lw=1.6, label=NAMES[k])
    ax[1].plot(np.r_[0, ts], np.r_[0, height - h_plateau] * 1e3, COLOURS[k], lw=1.6)
    ax[2].plot(np.r_[0, ts], np.r_[0, edge - x0], COLOURS[k], lw=1.6)
    print(f"{NAMES[k]:>22} {u[0]:>19.2f} cm/yr {np.interp(0.1, t, u):>8.2f} cm/yr "
          f"{u[-1]:>5.2f} cm/yr {1e3 * (height[-1] - h_plateau):>+6.0f} m {edge[-1] - x0:>+5.1f} km")
ax[0].set(xlabel="time (Myr)", ylabel="fastest flow (cm/yr)")
ax[1].set(xlabel="time (Myr)", ylabel="change in the plateau's height (m)")
ax[2].set(xlabel="time (Myr)", ylabel="advance of its edge (km)")
ax[0].legend(fontsize=9, frameon=False, loc="upper right")
for a, letter in zip(ax, "abc"):
    a.set_title(letter, loc="left", fontweight="bold", fontsize=10)    # panel letter
    a.grid(alpha=0.3, which="both")
finish(fig)

root0 = crossing(x, d["start_moho_km"], 50.0)
print(f"\nthe Moho at 50 km depth, which starts {root0:.0f} km from the wall, ends:")
for k in RULES:
    print(f"{NAMES[k]:>22} {crossing(x, data[k]['moho_km'], 50.0) - root0:>+6.1f} km further out")

# Where the lower crust went: its area in section either side of the top of
# the ramp, and one column under the ramp, where the root grew most.
top = PLATEAU_KM - RAMP_KM / 2                       # the plateau is flat as far as this


def lower_crust(f, when=""):
    """Thickness of the lower crust (km) along the model, at the end or at the "start_"."""
    return f[when + "moho_km"] - f[when + "upper_km"]


gain = {k: lower_crust(data[k]) - lower_crust(data[k], "start_") for k in RULES}
foot = PLATEAU_KM + RAMP_KM / 2                      # the foreland begins here
places = {"plateau": x <= top, "ramp": (x > top) & (x <= foot), "foreland": x > foot}
print(f"\nchange in the area of lower crust, in section (km2):")
print(f"{'rule':>22}" + "".join(f"{'under the ' + name:>20}" for name in places))
for k in RULES:
    print(f"{NAMES[k]:>22}" + "".join(f"{np.trapezoid(gain[k][m], x[m]):>+20.0f}"
                                      for m in places.values()))

i_tip = int(np.argmax(gain["log-ramp"]))
print(f"\nthe column {x[i_tip]:.0f} km from the wall, where the root grew most:")
print(f"{'rule':>22} {'crust thicker by':>17} {'surface at':>11} {'it would float at':>18}")
for k in RULES:
    f = data[k]
    thicker = (f["moho_km"] + f["topography_km"]
               - f["start_moho_km"] - f["start_topography_km"])[i_tip]
    print(f"{NAMES[k]:>22} {thicker:>14.1f} km {f['topography_km'][i_tip]:>8.2f} km "
          f"{f['isostatic_km'][i_tip]:>15.2f} km")

# %%
fig, ax = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True)
ax[0].plot(x, d["start_topography_km"], "k:", lw=1.2, label="start")
for k in RULES:
    ax[0].plot(x, data[k]["topography_km"], COLOURS[k], lw=1.6, label=NAMES[k])
    ax[1].plot(x, data[k]["moho_km"], COLOURS[k], lw=1.6)
ax[1].plot(x, d["start_moho_km"], "k:", lw=1.2)
ax[0].set(ylabel="surface (km)", xlim=(0, 300))
ax[1].set(xlabel="distance (km)", ylabel="Moho depth (km)")
ax[1].invert_yaxis()
ax[0].legend(fontsize=9, frameon=False, loc="upper right")
for axis, letter, height in zip(ax, "ab", (0.1, 0.86)):      # clear of the curves
    axis.text(0.012, height, letter, transform=axis.transAxes, fontweight="bold")
    axis.grid(alpha=0.3)
finish(fig)

# %%
fig = plotting.field_stack(
    [data[k]["vx"] * RATE for k in RULES], x, z,
    stamps=[f"{letter}  {NAMES[k]}" for letter, k in zip("abc", RULES)],
    kind="temperature_anomaly", label="velocity towards the foreland", unit="cm/yr",
    series=[-0.3, 0.3, 0.01], stamp_colour="black",
    each=lambda fig, i: [fig.plot(x=x, y=data[list(RULES)[i]][key], pen="0.8p,black")
                         for key in ("upper_km", "moho_km")],
    width_cm=17.0)
fig.show()

# %% [markdown]
# The first figure follows the three runs through time: **(a)** the fastest
# flow anywhere in the model, **(b)** the height of the plateau 25 km from the
# left wall and **(c)** the position of its edge, taken where the surface
# stands at half the plateau's starting height. The second shows **(a)** the
# surface and **(b)** the Moho after `TIME_MYR`, against the start (dotted).
# The third is the horizontal velocity at the end, with the two interfaces.
#
# The start does not last. Within a tenth of a million years the fastest flow
# has fallen from 18 cm/yr to 4 under the weaker rule and from 3.7 to 1.6 under
# the published one, and after two million years the three plateaux move at
# 0.07, 0.19 and 0.23 cm/yr. A factor of thirty between them has become a factor
# of three, and two rules that give the lower crust viscosities more than ten
# times apart end within a quarter of each other.
#
# At the surface the three are hard to tell apart. The margin moves out by
# 5.5 km without weakening and by 5.8 and 6.3 km with it. That advance belongs
# to the soft base of the upper crust, which all three have: it carries upper
# crust from the outer plateau onto the ramp, which is why every curve has a
# shallow trough near 105 km and a fuller, steeper ramp beyond it. What melt
# changes is the plateau's height. With weakening the top sinks, by 150 m under
# the published ramp and by 270 m under the other, where three-quarters of the
# drop is over in 0.4 Myr. Without weakening it does not sink at all. It rises
# by 80 m, because a strong lower crust is a beam: buoyancy pushes up on the
# outer plateau where the upper crust has thinned, and the beam takes the
# interior up with it.
#
# The difference between the runs is underneath. With weakening, lower crust
# drains from the plateau and collects under the ramp: 119 and 216 km² of it,
# in section, leave the plateau, and 104 and 219 km² arrive under the ramp.
# (The two would be equal in a model that conserved crust exactly, and the
# 12 km² that the unweakened plateau seems to lose is of the same kind;
# section 7 measures this.) The root thins by one to two kilometres under the
# plateau, and its flank steepens into a front that moves out by 3 and by 9 km.
# None of this crust reaches the foreland.
#
# And the surface above it hardly answers. Under the weaker rule the crust
# 154 km from the wall has thickened by nearly 14 km, and the surface there
# stands 0.15 km higher than in the run where the crust thickened by one — and
# 1.2 km lower than the height at which that column would float. The cold
# crust of the margin is holding it down. Two million years are not enough for
# that lid to give way, and until it does, the topography of this margin says
# nothing about the lower crust beneath it.

# %% [markdown]
# ## 7. Check two: a closed box, and a shorter step
#
# The walls of this model do not move, so nothing enters or leaves through
# them. Whatever the crust does, there must be as much of it at the end as at
# the start; and since the box floats, the mean height of the surface must
# still be the mean height at which its columns float. Neither statement knows
# anything about melt or viscosity, which is what makes them worth checking
# after a run in which both changed by orders of magnitude.
#
# The second check is on the time stepping. Section 4 argued that the step must
# be short enough for the Moho under the plateau. If it is, a shorter one
# changes nothing. Section 4's fourth run is the weakest plateau again, with
# the cap halved.

# %%
data_half = np.load("t19_half.npz")          # the fourth run of section 4

area = lambda f, top, base: np.trapezoid(f[base] + f[top], x)
print(f"{'rule':>22} {'crust at the start':>19} {'at the end':>11} {'change':>8} "
      f"{'mean surface':>13} {'mean floating height':>21}")
for k in RULES:
    f = data[k]
    start = area(f, "start_topography_km", "start_moho_km")
    end = area(f, "topography_km", "moho_km")
    print(f"{NAMES[k]:>22} {start:>15.0f} km2 {end:>7.0f} km2 {100 * (end / start - 1):>+7.2f}% "
          f"{np.trapezoid(f['topography_km'], x) / WIDTH_KM:>10.3f} km "
          f"{np.trapezoid(f['isostatic_km'], x) / WIDTH_KM:>18.3f} km")


def outcome(f):
    """Change in plateau height (m), advance of the edge and of the root (km)."""
    return (1e3 * (np.interp(25.0, x, f["topography_km"])
                   - np.interp(25.0, x, f["start_topography_km"])),
            crossing(x, f["topography_km"], 0.5 * h_plateau) - x0,
            crossing(x, f["moho_km"], 50.0) - root0)


print(f"\n{'timestep cap':>22} {'steps':>6} {'plateau':>9} {'edge':>9} {'root':>9}")
kyr = 4e4            # one time unit of the driver is 100 km / 0.25 cm/yr = 40 Myr
for name, f, r in ((f"{DT_MAX * kyr:.0f} kyr", data["log-ramp"], runs["log-ramp"]),
                   (f"{DT_MAX / 2 * kyr:.0f} kyr", data_half, half)):
    dh, de, dr = outcome(f)
    print(f"{name:>22} {r['steps_completed']:>6} {dh:>+7.0f} m {de:>+6.2f} km {dr:>+6.2f} km")
print(f"largest difference between the two surfaces: "
      f"{1e3 * np.abs(data['log-ramp']['topography_km'] - data_half['topography_km']).max():.0f} m")

# %% [markdown]
# Crust is conserved to about a part in a thousand under every rule, through
# runs in which up to 216 km² of it changed places; that part in a thousand is
# the 10 to 20 km² by which section 6's accounts did not balance. The mean
# surface stays within two metres of the mean floating height. Section 6 found
# single columns a kilometre off their own floating height, and the box as a
# whole is afloat to two metres all the same: what one column carries for
# another does not change the sum.
#
# Halving the timestep changes the plateau's subsidence by 5 m in 259, moves
# its margin by 40 m and its root by 10 m, and no point of the surface by more
# than 12 m. The numbers of section 6 are therefore good to a few percent as
# far as time stepping goes, which is small beside every difference between
# the three rules that section 6 reports.

# %% [markdown]
# ## 8. A channel with no way out
#
# Sections 5 and 6 leave a question. This plateau stands 6.5 km above its
# foreland, its lower crust is as weak as the model allows, and the flow that
# sets off is all but over in a million years, having moved the margin hardly
# further than it moves with no melt at all. Why?
#
# Lubrication theory names what the flux through a layer depends on: its
# thickness cubed, over its viscosity, times the pressure gradient along it.
# The table follows one slab of the model, between 40 and 55 km depth, from
# under the plateau to under the foreland, in the weakest of the three runs.

# %%
LAYER_KM = (40.0, 55.0)      # a slab of the model inside the plateau's molten lower crust
FAR_KM = 250.0               # the foreland, for reference
rows = (z > LAYER_KM[0]) & (z < LAYER_KM[1])
at = lambda x_km: np.argmin(np.abs(x - x_km))


def along_the_slab(f):
    """Pressure above the foreland's (MPa), viscosity (Pa s) and velocity (cm/yr)."""
    p = f["pressure"][rows].mean(axis=0)
    return ((p - p[at(FAR_KM)]) / 1e6,
            np.exp(np.log(f["viscosity"][rows]).mean(axis=0)),      # geometric mean
            f["vx"][rows].mean(axis=0) * RATE)


slab = {"first": along_the_slab(first["log-ramp"]), "end": along_the_slab(data["log-ramp"])}
print(f"{LAYER_KM[0]:.0f} to {LAYER_KM[1]:.0f} km deep, {NAMES['log-ramp']}; "
      f"pressure is that above the same depths {FAR_KM:.0f} km from the wall")
print(f"{'':>14}{'at the first step':^40}{f'after {TIME_MYR:.0f} Myr':^40}")
print(f"{'from the wall':>14}" + 2 * f"{'pressure':>12}{'viscosity':>13}{'velocity':>15}")
for xs in (60, 100, 130, 140, 150, 160, 170, 180):
    print(f"{xs:>11.0f} km" + "".join(
        f"{p[at(xs)]:>8.0f} MPa{eta[at(xs)]:>8.0e} Pa s{u[at(xs)]:>9.2f} cm/yr"
        for p, eta, u in slab.values()))
i_moho = np.argmin(np.abs(z - CRUST_KM))
print(f"\nthe foreland's Moho is at {celsius(d['start_temperature'][i_moho, at(300)]):.0f} °C, "
      f"the plateau's at {celsius(np.interp(moho_col, z_col, T_col)):.0f} °C")

# %% [markdown]
# The plateau's weight puts this slab under 70 to 76 MPa more pressure than
# the same depths under the foreland. That is the head, and at the first step
# it drives the slab at up to 12 cm/yr. But follow that speed outwards: 12 cm/yr
# at 130 km from the wall, 1 at 150, nothing to speak of at 160. Over those
# 30 km the viscosity climbs from 10¹⁹ to 10²² Pa s, and it has to. The slab
# leaves the plateau's root there and enters the foreland, and at 40 to 55 km
# the foreland is mantle: lithospheric mantle under a Moho at 640 °C, with no
# melt in it, three to five orders of magnitude stronger than the crust facing
# it. What arrives at 12 cm/yr has nowhere to go but down and forward, into the
# corner between the root and the foreland's mantle. That is the front of
# section 6.
#
# Two million years later the slab is at one pressure from the wall to 140 km,
# to within a megapascal. A weak layer at rest is in balance with itself, and
# this one has got there. The whole head now stands across 30 km of rock at
# 10²² Pa s — the steepened flank of the root and the mantle in front of it —
# and that rock gives way at a millimetre a year. The lower crust is as weak as
# it was at the start. What it lacks is a way out.
#
# The same point can be made against a scaling law. Put Poiseuille's flux
# through a channel of thickness $h$ and viscosity $\eta$ together with floating
# balance, so that every column rises as its crust thickens, and topography
# $H$ obeys a diffusion equation:
#
# $$\frac{\partial H}{\partial t} = D\,\frac{\partial^2 H}{\partial x^2},
#   \qquad D = \frac{\rho_m - \rho_c}{\rho_m}\,\frac{\rho_c\, g\, h^3}{12\,\eta}.$$
#
# A plateau over such a channel spreads like heat. This is the "topographic
# ooze" that Clark & Royden (2000) compared with the margins of Tibet.

# %%
from math import erf

# The ooze: channel flux and floating balance together diffuse topography.
i60 = at(60)
weak = (z <= d["start_moho_km"][i60]) & (first["log-ramp"]["viscosity"][:, i60] < 2 * MU_MIN)
h_channel = weak.sum() * (z[1] - z[0]) * 1e3                       # m
rho_c, rho_m, g = lower_ref.density, mantle_ref.density, 9.81
ooze = (rho_m - rho_c) / rho_m * rho_c * g * h_channel**3 / (12.0 * MU_MIN)
reach = np.sqrt(ooze * TIME_MYR * MYR) / 1e3                       # km


def margin_width(height):
    """Distance (km) between where a margin stands at 75% and at 25% of the plateau's height."""
    return crossing(x, height, 0.25 * h_plateau) - crossing(x, height, 0.75 * h_plateau)


print(f"crust within a factor of two of {MU_MIN:.0e} Pa s under the weakest plateau: "
      f"{h_channel / 1e3:.0f} km")
print(f"ooze diffusivity for a channel of that thickness and viscosity: {ooze:.1e} m2/s")
print(f"\nafter {TIME_MYR:.0f} Myr {'the ooze law':>36} {'the model':>12}")
# A diffusing step stands at 75% and 25% of its height 0.477 * 2 sqrt(D t)
# either side of its middle; against a wall PLATEAU_KM behind the step, the
# height left at the wall is erf(PLATEAU_KM / 2 sqrt(D t)) of the original.
print(f"{'width of the margin':>24} {2 * 0.477 * 2 * reach:>18.0f} km "
      f"{margin_width(data['log-ramp']['topography_km']):>9.0f} km   "
      f"(it started {margin_width(d['start_topography_km']):.0f} km wide)")
print(f"{'height of the plateau':>24} {h_plateau * erf(PLATEAU_KM / (2 * reach)):>18.1f} km "
      f"{np.interp(25.0, x, data['log-ramp']['topography_km']):>9.1f} km   "
      f"(it started {h_plateau:.1f} km high)")
print(f"margin width under the other rules: "
      + ", ".join(f"{NAMES[k]} {margin_width(data[k]['topography_km']):.0f} km"
                  for k in ("none", "ramp")))

# %% [markdown]
# With the weakest plateau's own numbers — 23 km of crust at 10¹⁹ Pa s — the
# law spreads the margin over 280 km in two million years and takes the plateau
# down to half its height. The model's margin is 17 km wide under all three
# rules, two less than it began with, and the weakest plateau has lost a
# quarter of a kilometre.
#
# The law is sound. It is being used where its premise does not hold: it takes
# a channel that runs on under the low ground at the same thickness and
# viscosity, and under this foreland there is none. Clark & Royden drew the
# same distinction from the topography. They found the plateau's margins to be
# of two kinds, long and gentle or narrow and steep; for a channel 15 km thick
# they put a viscosity of 10¹⁸ Pa s under the first kind and 10²¹ Pa s under
# the second; and they concluded that the plateau's weak crust flows around the
# strong crust of the Sichuan and Tarim basins and piles up behind them. This
# model is a section through a steep margin, and its crust piles up.
#
# It also sits inside a limit found by other means. Rey, Teyssier & Whitney
# (2010) modelled a plateau and its foreland together and found the channel's
# extrusion held below 1 cm/yr, by cooling in the foreland among other things.
# Where the weak layer here meets the foreland it moves at a tenth of that.
#
# So what does melt do to thick crust? It makes a plateau's lower crust weak
# enough to flow, and within a million years the plateau has used that to
# settle its own root: the Moho under it is level, the pressure in its lower
# crust is uniform, and its top stands a few hundred metres lower. What melt
# does not do by itself is let the plateau out. That takes an exit as well: a
# foreland warm enough to carry the channel on, or a margin eroded fast enough
# to draw it up to the surface (Beaumont et al. 2001).

# %% [markdown]
# ## What this model leaves out
#
# * **Melt that moves.** Melt stays in its source and keeps its heat, its
#   buoyancy and its weakness there. In nature it segregates and leaves; the
#   cap on melt fraction is the only stand-in for that.
# * **Erosion.** Nothing is taken off the plateau's flank. The published
#   models in which a channel reaches the surface do it by removing the rock
#   in its way (Beaumont et al. 2001).
# * **A thermal profile above the reference level.** The plateau's top
#   kilometres are a load with no temperature of their own; the top of the mesh
#   is held at the temperature the column has at that depth.
# * **Convergence.** The walls stand still. A real plateau is being fed.
# * **The mantle below 100 km.** The box ends on an open base, which carries
#   weight and resists nothing, so the weak mantle under the plateau slides on
#   it freely. With the full depth of the asthenosphere below, it would slide a
#   little less freely.
# * **The third dimension**, in which a plateau's lower crust can also flow
#   around an obstacle instead of into it (Clark & Royden 2000).
#
# ## Extend this
#
# * Set `INCUBATION_MYR` ten million years either side. Which rule changes its answer, and why that one? (T16, section 5, has the table.)
# * Give the channel a way out: pull the walls apart by changing `"static"` to `"extension"` in `plateau()`. Rey, Teyssier & Whitney (2010) name extension in the plateau as one of the things that turn a channel upward. Where does the lower crust go now?
# * Switch off the density feedback for the log-ramp rule (`"--melt-feedbacks", "viscosity", "latent"`). The plateau starts lower. Does it flow differently?
# * Double `DT_MAX` twice. Which of section 6's numbers move, and at what step do the runs begin to ring?
# * Raise `MU_MIN` to 1e20. The two weak rules now give the lower crust nearly the same viscosity. How much of the difference between them is left in section 5, and how much in section 6?
# * Section 5 integrates the lubrication equation 60 and 120 km from the wall. Try 150 km, half way down the ramp. Why does the theory fail there?
#
# ## References
#
# * Beaumont, C., Jamieson, R.A., Nguyen, M.H. & Lee, B. (2001). Himalayan tectonics explained by extrusion of a low-viscosity crustal channel coupled to focused surface denudation. *Nature* 414, 738–742. https://doi.org/10.1038/414738a
# * Beaumont, C., Jamieson, R.A., Nguyen, M.H. & Medvedev, S. (2004). Crustal channel flows: 1. Numerical models with applications to the tectonics of the Himalayan-Tibetan orogen. *J. Geophys. Res.* 109, B06406. https://doi.org/10.1029/2003JB002809
# * Clark, M.K. & Royden, L.H. (2000). Topographic ooze: building the eastern margin of Tibet by lower crustal flow. *Geology* 28, 703–706. https://doi.org/10.1130/0091-7613(2000)28%3C703:TOBTEM%3E2.0.CO;2
# * McKenzie, D. & Bickle, M.J. (1988). The volume and composition of melt generated by extension of the lithosphere. *J. Petrol.* 29, 625–679. https://doi.org/10.1093/petrology/29.3.625
# * Rey, P.F., Teyssier, C. & Whitney, D.L. (2009). The role of partial melting and extensional strain rates in the development of metamorphic core complexes. *Tectonophysics* 477, 135–144. https://doi.org/10.1016/j.tecto.2009.03.010
# * Rey, P.F., Teyssier, C. & Whitney, D.L. (2010). Limit of channel flow in orogenic plateaux. *Lithosphere* 2, 328–332. https://doi.org/10.1130/L114.1
