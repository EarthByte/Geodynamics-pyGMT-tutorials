# %% [markdown]
# # T09 — Visco-plasticity and shear bands: what localises, and what sets its width
#
# **Part 3, the lithosphere.**
#
# Everything up to here has been viscous. Rock is not: near the surface it is cold,
# and cold rock breaks. A viscous model of the upper crust smears a fault over
# a hundred kilometres because it has no mechanism to concentrate deformation.
# Adding a **yield stress** gives it one, and the result is a *shear band*, a
# narrow zone that does most of the work.
#
# The governing equations are now nonlinear, the solver has to be led to the
# answer, and the numbers one would naturally quote from the output are of very
# different worth. This notebook runs eighteen small models to find out what a
# shear band's angle, strength and width depend on.
#
# The vehicle is the shear-band benchmark of Spiegelman et al. (2016), which
# G-ADOPT ships as its `Drucker_Prager` demo. We use it in shortening and in
# extension: **the two experiments differ by one sign.**
#
# ## Learning objectives
#
# 1. Combine a ductile and a brittle rheology, and say why the combination is the *weaker* of the two.
# 2. Say what the isoviscous, Picard and Newton stages of the solve each
#    contribute, and when to hand over from one to the next.
# 3. Predict the dip of a shear band from the friction angle, in shortening and
#    in extension, and compare the model with the prediction.
# 4. Find out where a maximum is before quoting it, and tell a property of the
#    band from a property of the mesh.
# 5. Explain what gives a visco-plastic shear band its width.
#
# ## Prerequisites and runtime
#
# * T04 (Stokes), T07 (G-ADOPT).
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 5 minutes** on two cores, for eighteen small models.

# %%
# === USER CONFIGURATION ===
NX = 128                  # cells across the box, twice the number down it
SWEEP = (64, 128, 256)    # resolutions for section 6
ARROW_EVERY = 12

# %%
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import launch, plotting

DRIVER = os.path.join("..", "tools", "gadopt_lithosphere_case.py")
MODES = ("shortening", "extension")

# %% [markdown]
# The model is a script, `tools/gadopt_lithosphere_case.py`. `launch.launch_all` runs it once
# for each entry of a dictionary, as many at a time as the machine has cores, and returns
# their results under the same names: `result` holds the numbers that a run printed at its
# end, `fields` the flow on a regular grid. What the runs write goes to the folder `runs`.
# From here on every notebook that needs the container works like this.

# %% [markdown]
# ## 1. The rheology, in three lines
#
# The ductile branch is an ordinary viscosity $\mu_1$. The brittle branch is a
# **Drucker–Prager** yield stress that grows with pressure, because rock is harder
# to break when you squeeze it:
#
# $$\sigma_y = C\cos\phi + P\sin\phi$$
#
# with cohesion $C = 100$ MPa and friction angle $\phi = 30°$. Yielding is written
# as an equivalent viscosity by asking what viscosity would produce exactly the
# yield stress at the local strain rate:
#
# $$\mu_{\text{plast}} = \frac{\sigma_y}{2\dot\varepsilon_{II}}$$
#
# and the two are combined harmonically,
#
# $$\frac{1}{\mu_{\text{eff}}} = \frac{1}{\mu_1} + \frac{1}{\mu_{\text{plast}}},$$
#
# which is a smooth stand-in for "whichever mechanism is easier wins". The
# middle equation is the source of the numerical difficulty: $\mu_{\text{plast}}$
# has $\dot\varepsilon_{II}$ in the **denominator**. Deform faster and the
# material gets weaker; get weaker and it deforms faster. That feedback makes
# the shear band, and it makes the equations hard to solve.
#
# It also means the viscosity is undefined at rest. At $u = 0$ the strain rate is
# zero and $\mu_{\text{plast}}$ is infinite, so the iteration cannot start from
# nothing.
#
# ### The geometry
#
# A 120 × 30 km box, a strong layer ($10^{23}$ Pa s, the upper 22.5 km) over a
# weak substrate ($10^{21}$ Pa s), pulled or pushed at 5 mm/yr on each side,
# with a small **notch** cut into the base of the strong layer at the centre, 5 km
# wide and 2.5 km high. Without the notch every column of the model would be like
# every other, and bands would appear only where round-off broke the symmetry.

# %% [markdown]
# ## 2. Two experiments, one sign
#
# ```python
# sgn = 1.0 if mode == "shortening" else -1.0
# bcs = {left: {"ux": sgn * 1}, right: {"ux": -sgn * 1}, bottom: {"uy": 0}}
# ```
#
# Material driven inward shortens; driven outward, it extends. Nothing else in the
# setup changes, so any difference in the answer comes from the physics.
#
# Each experiment is run twice. The pressure $P$ in the yield stress is the weight
# of the rock above plus the **dynamic pressure**, the part the flow itself
# creates. The second run of each pair leaves the dynamic part out, so that the
# yield stress depends on depth alone. Spiegelman et al. (2016) use the same
# comparison and call that rheology depth-dependent von Mises.

# %%
first = launch.launch_all(DRIVER, {
    f"{mode}, {stress}": dict(mode=mode, dynamic_pressure=weight)
    for mode in MODES for stress, weight in (("total pressure", 1), ("depth alone", 0))}, nx=NX)

print(f"{'yield stress from':>28} {'Picard steps':>13} {'Newton':>10}")
for name, run in first.items():
    print(f"{name:>28} {run.result['picard_iterations']:13d} "
          f"{'converged' if run.result['newton_converged'] else 'failed':>10}")
assert all(run.result["newton_converged"] for run in first.values())
steps = {name: run.result["picard_iterations"] for name, run in first.items()}
assert steps["shortening, depth alone"] == steps["extension, depth alone"]
assert steps["shortening, total pressure"] < steps["extension, total pressure"]

# %% [markdown]
# Read the Picard counts first; the next section says what they count. With a
# yield stress set by depth alone, shortening and extension need the **same**
# number of iterations. They are then the same problem: reverse the velocity
# everywhere and every equation still holds. Put the dynamic pressure back and
# the symmetry breaks. Shortening gets easier, and extension takes nearly twice
# as many iterations.
#
# The dynamic pressure does that because it changes sign between the two.
# Squeezing raises it, the yield stress rises with it, and the weakening feedback
# is partly undone: the nonlinearity limits itself. Stretching lowers it, the
# yield stress falls, and the feedback is reinforced. Extension is the less
# stable problem of the two, and the rift models of T10 to T13 pay for it.

# %% [markdown]
# ## 3. The solve is a ladder of three
#
# 1. **Isoviscous.** Solve once with plasticity switched off. This is the one
#    stage that cannot be left out: at rest the plastic viscosity divides by zero.
# 2. **Picard iteration.** Freeze the viscosity at the previous iterate's strain
#    rate, solve a *linear* Stokes problem, repeat. Slow but forgiving: it converges
#    from far away, because it never lets the feedback loop close within one solve.
# 3. **Newton.** Use the full nonlinear equations and their derivative. From
#    nearby it converges in a few steps; from far away its steps are too long and
#    have to be cut back.
#
# The counts above come from running Picard until the velocity stops changing.
# Is that worth doing? Here is extension again, with no Picard steps at all, with
# five, and with all of them:

# %%
ladder = {n: launch.launch(DRIVER, f"extension, at most {n} Picard steps", mode="extension", nx=NX,
                           picard_iters=n).result for n in (0, 5, 50)}
print(f"{'Picard':>7} {'Newton':>7} {'seconds':>8} {'strain rate':>12} {'band':>6}")
print(f"{'steps':>7} {'steps':>7} {'':>8} {'in the band':>12} {'dip':>6}")
for n, r in ladder.items():
    print(f"{r['picard_iterations']:7d} {r['newton_iterations']:7d} "
          f"{r['picard_seconds'] + r['newton_seconds']:8.0f} "
          f"{r['band_strain_rate']:12.4f} {r['band_dip_deg']:6.1f}")
assert all(r["newton_converged"] for r in ladder.values())
assert np.ptp([r["band_strain_rate"] for r in ladder.values()]) < 1e-3
assert ladder[50]["newton_iterations"] <= ladder[5]["newton_iterations"] < ladder[0]["newton_iterations"]

# %% [markdown]
# All three end at the same solution, and they differ in what it costs. Newton
# alone gets there, the hard way. Picard to convergence spends most of its
# time on digits that Newton supplies in two or three steps. **A few Picard steps
# and then Newton** is the cheapest route by a wide margin, and the rest of this
# notebook takes it. (Fraters et al., 2019, study this hand-over for the same
# benchmark.)

# %% [markdown]
# ## 4. What the bands look like

# %%
COULOMB = {"shortening": 30.0, "extension": 60.0}    # degrees; section 5
fields = {m: first[f"{m}, total pressure"].fields for m in MODES}
x, z = fields["extension"]["x_km"], fields["extension"]["depth_km"]
ten_km = int(np.argmin(np.abs(z - 10.0)))            # the row of the grid at 10 km depth


def dress(fig, i):
    """Arrows, and two lines through each band at 10 km: 45 degrees, and Coulomb's dip."""
    d = fields[MODES[i]]
    plotting.quiver(fig, x, z, d["vx"], d["vz"], every=ARROW_EVERY)
    crest = x[np.argmax(np.where(x < 60.0, d["strain_rate"][ten_km], 0.0))]
    for angle, pen in ((45.0, "1.2p,white"), (COULOMB[MODES[i]], "1.2p,white,4_3")):
        dx = 10.0 / np.tan(np.radians(angle))
        fig.plot(x=[crest - dx, crest + 0.8 * dx], y=[0.0, 18.0], pen=pen)
        fig.plot(x=[120.0 - crest + dx, 120.0 - crest - 0.8 * dx], y=[0.0, 18.0], pen=pen)


fig = plotting.field_stack(
    [fields[m]["strain_rate"] for m in MODES], x, z, kind="strain_rate",
    label="strain-rate invariant", unit="non-dimensional", series=[0.0, 1.2, 0.02],
    stamps=["a  shortening", "b  extension"], each=dress, width_cm=16.0,
)
fig.show()

# %% [markdown]
# Two conjugate bands rise from the notch to the surface in both cases. The white
# lines cross each band 10 km down: the solid ones dip at 45°, the dashed ones at
# the angle that faults of this friction angle have in textbooks, 30° in
# shortening and 60° in extension. The bands run along the solid lines. The
# colour scale stops at 1.2, short of the largest values, which are all in one
# place; section 6 says where.
#
# The viscosity field says the same thing from the other side: the bands are where
# the strong layer has been dragged down towards the substrate's strength.

# %%
fig = plotting.field_panel(
    np.log10(fields["extension"]["viscosity"] * 1e22), x, z, kind="viscosity",
    label="log@-10@- viscosity", unit="Pa s", width_cm=16.0,
)
fig.show()

# %% [markdown]
# ## 5. At what angle does a shear band form?
#
# Soil mechanics gives three answers, each an angle between the band and the
# **direction of greatest compression**, for a material with friction angle $\phi$
# and **dilatancy angle** $\psi$, which says how much it has to expand in order
# to shear:
#
# | | angle to the greatest compression | reasoning |
# |---|---|---|
# | **Coulomb** | $45° - \phi/2$ | the plane on which friction is overcome first |
# | **Roscoe** (1970) | $45° - \psi/2$ | the plane that is not stretched, whatever the friction |
# | **Arthur** et al. (1977) | $45° - (\phi+\psi)/4$ | half way between, as measured in sand |
#
# To turn an angle into a dip, ask which way the greatest compression points
# (Anderson, 1905). In shortening it is horizontal, and the dip is the angle
# itself. In extension it is vertical, and the dip is 90° minus the angle. That
# is why thrust faults are gentle and normal faults steep. Our model does not
# dilate ($\psi = 0$, the flow is incompressible):

# %%
PHI, PSI = 30.0, 0.0
theory = {"Coulomb": 45 - PHI / 2, "Arthur": 45 - (PHI + PSI) / 4, "Roscoe": 45 - PSI / 2}
print(f"{'dip, degrees':>32} {'shortening':>11} {'extension':>11}")
for name, angle in theory.items():
    print(f"{name:>32} {angle:11.1f} {90 - angle:11.1f}")
dips = {name: run.result["band_dip_deg"] for name, run in first.items()}
for stress in ("depth alone", "total pressure"):
    print(f"{'model, yield from ' + stress:>32} " + " ".join(f"{dips[f'{m}, {stress}']:11.1f}" for m in MODES))

assert dips["shortening, depth alone"] == dips["extension, depth alone"]
assert dips["shortening, total pressure"] < dips["shortening, depth alone"] < dips["extension, total pressure"]
assert all(abs(d - 45) < 7 for d in dips.values())

# %% [markdown]
# (The model's dips are the mean over the band from 4 to 16 km depth. The bands
# are gently curved, a few degrees steeper at the notch than at the surface.)
#
# With a yield stress set by depth alone, friction has nothing to act on, since
# the band is no harder to move where it is squeezed. The two dips are then the
# same, two or three degrees from 45°. With the total pressure the bands part,
# and in the right direction: shortening goes gentler, extension steeper, each
# **towards its own Coulomb angle**. But they go only a few degrees of the
# fifteen. The bands of this model are close to Roscoe's.
#
# That is a known property of such models and not of rock. Vermeer (1990) showed
# that theory admits every orientation between Roscoe's and Coulomb's. Kaus (2010)
# found that which of them a numerical model selects depends mostly on how
# many cells resolve the seed, with Coulomb angles appearing only where the seed
# is resolved by more than five to ten cells and stands well clear of the
# boundaries. Duretz et al. (2020), with a rheology that adds elasticity, obtained
# 30–35° in shortening and 55–60° in extension. So the dip of a band in a model
# is evidence about the model, and a friction angle should not be read from it.

# %% [markdown]
# ## 6. What converges, and where the maximum is
#
# Refine the mesh and watch four numbers: the largest strain rate anywhere in
# the box, which is the one an output file reports first, and three properties
# of the band itself, measured 10 km down, half way through the strong layer.

# %%
others = launch.launch_all(DRIVER, {f"{m}, {n} cells": dict(mode=m, nx=n) for m in MODES for n in SWEEP
                                    if n != NX}, picard_iters=5)
sweep = {(m, n): (others.get(f"{m}, {n} cells") or first[f"{m}, total pressure"]).result
         for m in MODES for n in SWEEP}

print(f"{'':>11} {'':>5} {'largest anywhere':>17} {'found at':>19} "
      f"{'in the band':>12} {'width':>7} {'dip':>6}")
print(f"{'':>11} {'cells':>5} {'':>17} {'x, depth (km)':>19} {'':>12} {'km':>7} {'deg':>6}")
for m in MODES:
    for n in SWEEP:
        r = sweep[m, n]
        where = "{:.1f}, {:.1f}".format(*r["strain_rate_max_at_km"])
        print(f"{m:>11} {n:5d} {r['strain_rate_max']:17.2f} {where:>19} "
              f"{r['band_strain_rate']:12.3f} {r['band_width_km']:7.2f} {r['band_dip_deg']:6.1f}")

for m in MODES:
    coarse, mid, fine = (sweep[m, n] for n in SWEEP)
    assert fine["strain_rate_max"] > 1.15 * mid["strain_rate_max"]
    assert mid["strain_rate_max"] > 1.15 * coarse["strain_rate_max"]
    assert abs(fine["band_strain_rate"] / mid["band_strain_rate"] - 1) < 0.05
    assert abs(fine["band_width_km"] / mid["band_width_km"] - 1) < 0.08
    assert abs(fine["band_dip_deg"] - mid["band_dip_deg"]) < 2.0
    assert all(sweep[m, n]["strain_rate_max_at_km"][1] > 19.0 for n in SWEEP)

# %%
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.7))
for m, colour, mk in zip(MODES, ("C0", "C3"), "os"):
    rows = [sweep[m, n] for n in SWEEP]
    ax[0].plot(SWEEP, [r["strain_rate_max"] for r in rows], mk + "-", color=colour,
               label=f"{m}, largest anywhere")
    ax[0].plot(SWEEP, [r["band_strain_rate"] for r in rows], mk + "--", color=colour, mfc="w",
               label=f"{m}, in the band")
    ax[1].plot(SWEEP, [r["band_width_km"] for r in rows], mk + "--", color=colour, mfc="w", label=m)
    ax[2].plot(SWEEP, [r["band_dip_deg"] for r in rows], mk + "--", color=colour, mfc="w", label=m)
ax[0].set(ylabel="strain-rate invariant", ylim=(0, None))
ax[1].set(ylabel="km", ylim=(0, 14))
ax[2].set(ylabel="degrees", ylim=(25, 65))
ax[2].axhline(45, color="k", lw=0.8, ls=":")
for a in ax:
    a.set_xlabel("cells across the box")
    a.set_xticks(SWEEP)
    a.grid(alpha=0.3)
ax[0].legend(fontsize=7.5, frameon=False, loc="upper left")
ax[1].legend(fontsize=8, frameon=False, loc="lower right")
plotting.letter(ax, ["strain rate", "band width", "band dip"])
plotting.finish(fig)

# %% [markdown]
# The largest value in the box does not converge. It rises by between 21 and 37%
# at each refinement and shows no sign of stopping. The band does converge: its
# strain rate and its width change by a few percent from the coarsest mesh to
# the finest, its dip by two degrees or less.
#
# The third column says why. **The maximum is not in the band.** It is on the
# edge of the notch, 20 km down or more, where the boundary between strong and weak
# rock turns a corner. Stress concentrates at a corner, without limit if the
# corner is sharp, so a finer mesh finds a larger number there every time. The
# notch's corners are rounded over 0.6 km, and only a mesh much finer than that
# would find the end of it.
#
# A second test makes the same point more cheaply. Leave the mesh alone and widen
# the notch from 5 to 5.625 km, which moves each edge by a third of a cell and
# puts it exactly on a line of the mesh:

# %%
reference = first["extension, total pressure"]
aligned = launch.launch(DRIVER, "extension, notch 5.625 km", mode="extension", nx=NX, notch_km=5.625,
                        picard_iters=5)
print(f"{'notch':>10} {'largest anywhere':>17} {'in the band':>12} {'width':>7}")
for r in (reference.result, aligned.result):
    print(f"{r['notch_km']:7.3f} km {r['strain_rate_max']:17.2f} "
          f"{r['band_strain_rate']:12.3f} {r['band_width_km']:7.2f}")
assert aligned.result["strain_rate_max"] > 1.1 * reference.result["strain_rate_max"]
assert abs(aligned.result["band_strain_rate"] / reference.result["band_strain_rate"] - 1) < 0.05

# %% [markdown]
# The maximum rises by 16%. The strain rate in the band changes by less than one
# percent, and the band widens a little, as section 7 will explain.
#
# The rule to take away has two parts. **Find out where a maximum is before you
# quote it**, because the largest value of a field is often at a corner, a wall or
# a material boundary and has nothing to do with the feature you are studying. And
# measure the feature itself, at a place you can name.

# %% [markdown]
# ## 7. What sets the width of a shear band?
#
# The band is some 7 to 11 km wide and the mesh does not decide it. That needs an
# explanation, because an ideal plastic material has no length scale in it and its
# shear bands should thin to nothing. Something here holds them open.
#
# Go back to the harmonic combination of section 1 and work out the stress it
# gives at a strain rate $\dot\varepsilon$:
#
# $$\sigma = 2\mu_{\text{eff}}\,\dot\varepsilon
#   = \frac{\sigma_y}{1 + \dot\varepsilon_c/\dot\varepsilon},
#   \qquad \dot\varepsilon_c = \frac{\sigma_y}{2\mu_1}$$
#
# The stress never quite reaches the yield stress. It goes on rising with strain
# rate, steeply at first and then slowly, so the middle of a band, which deforms
# fastest, is also a little *stronger* than its edges, and hands some of the
# deformation back to them. That opposes localisation, and it is what gives the
# band a width. The strength of the effect is set by $\dot\varepsilon_c$, and so
# by the **ductile viscosity of the strong layer**: the stiffer the rock, the
# sooner the stress saturates, and the narrower the band.
#
# That is a prediction. Test it by varying $\mu_1$ threefold either way, and beside
# it vary the other obvious candidate, the width of the seed, eightfold.

# %%
VISC = (3e22, 1e23, 3e23)
NOTCH = (2.5, 5.0, 20.0)
varied = launch.launch_all(DRIVER, {
    **{f"extension, {v:g} Pa s": dict(strong_viscosity=v) for v in VISC if v != 1e23},
    **{f"extension, notch {w:g} km": dict(notch_km=w) for w in NOTCH if w != 5.0},
}, mode="extension", nx=NX, picard_iters=5)
by_visc = {v: varied.get(f"extension, {v:g} Pa s", reference) for v in VISC}
by_notch = {w: varied.get(f"extension, notch {w:g} km", reference) for w in NOTCH}

# the yield stress 10 km down, at the weight of the rock above, in the driver's units
YEAR = 365 * 24 * 3600.0
RATE = (5e-3 / YEAR) / 30e3                                   # 1/s: the unit of strain rate
sigma_y = 1e8 * np.cos(np.radians(PHI)) + 2700 * 9.81 * 10e3 * np.sin(np.radians(PHI))

print(f"{'strong layer':>14} {'width':>7} {'strain rate':>12} {'stress reached there':>21}")
print(f"{'Pa s':>14} {'km':>7} {'in the band':>12} {'% of yield':>21}")
for v, run in by_visc.items():
    r, rate_c = run.result, sigma_y / (2 * v) / RATE
    print(f"{v:14.0e} {r['band_width_km']:7.2f} {r['band_strain_rate']:12.2f} "
          f"{100 / (1 + rate_c / r['band_strain_rate']):21.0f}")
print(f"\n{'notch, km':>14} {'width':>7} {'strain rate':>12}")
for w, run in by_notch.items():
    print(f"{w:14.1f} {run.result['band_width_km']:7.2f} {run.result['band_strain_rate']:12.2f}")

widths = [by_visc[v].result["band_width_km"] for v in VISC]
seeds = [by_notch[w].result["band_width_km"] for w in NOTCH]
assert widths[0] > 1.3 * widths[1] and widths[1] > 3 * widths[2]
assert seeds[0] < seeds[1] < seeds[2] < 2.5 * seeds[0]

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
for (v, run), ls in zip(by_visc.items(), ("C0", "k", "C3")):
    mantissa, exponent = f"{v:.0e}".split("e+")
    ax[0].plot(x, run.fields["strain_rate"][ten_km], ls, lw=1.4,
               label=rf"${mantissa}\times10^{{{exponent}}}$ Pa s")
for (w, run), ls in zip(by_notch.items(), ("C0", "k", "C3")):
    ax[1].plot(x, run.fields["strain_rate"][ten_km], ls, lw=1.4, label=f"{w:g} km")
for a in ax:
    a.set(xlabel="distance (km)", ylabel="strain-rate invariant", xlim=(20, 100), ylim=(0, None))
    a.grid(alpha=0.3)
ax[0].legend(fontsize=8, frameon=False, title="strong layer", title_fontsize=8, loc="upper left")
ax[1].legend(fontsize=8, frameon=False, title="notch", title_fontsize=8, loc="upper right")
plotting.letter(ax, ["viscosity of the strong layer", "width of the seed"])
plotting.finish(fig)

# %% [markdown]
# Both panels are profiles across the two bands at 10 km depth.
#
# The prediction holds (**a**). Tenfold in viscosity takes the band from a broad
# swell 10 km wide to a spike of less than 2 km, and the last column of the
# table says how far each has got along the stress curve. The softest layer
# reaches less than half its yield stress and can hardly be said to break. The
# stiffest is within a few percent of yield, where the curve is nearly flat and
# little is left to resist localisation. The seed matters less (**b**): it takes
# eight times the notch to double the width. (The 20 km notch sends up a band
# from each of its corners in both directions, and the two that lean inwards
# cross at the axis, which is the bump in the middle.)
#
# So this rheology carries its own length scale, and it comes from the viscous
# branch. Adding viscosity to plasticity on purpose, to give shear bands a width
# that the mesh can resolve, is called visco-plastic regularisation, and it is the
# remedy Duretz et al. (2020) recommend for geodynamic models.
#
# ### How far can it be pushed?
#
# Make the strong layer stiffer still, $10^{24}$ Pa s, once with each yield
# stress:

# %%
stiff = launch.launch_all(DRIVER, {f"1e24 Pa s, {stress}": dict(dynamic_pressure=weight)
                                   for stress, weight in (("depth alone", 0), ("total pressure", 1))},
                          mode="extension", nx=NX, strong_viscosity=1e24)
for name, run in stiff.items():
    print(f"{name:>25}: Picard stopped after {run.result['picard_iterations']} steps, Newton "
          f"{'converged' if run.result['newton_converged'] else 'FAILED'}")
assert stiff["1e24 Pa s, depth alone"].result["newton_converged"]
assert not stiff["1e24 Pa s, total pressure"].result["newton_converged"]

# %% [markdown]
# With the yield stress set by depth alone the solver still gets there. With the
# dynamic pressure in it, it does not: Picard uses up its fifty iterations and
# Newton then diverges. This is the central result of Spiegelman et al. (2016).
# When the yield stress depends strongly on a pressure that is itself an unknown,
# incompressible Stokes flow can become ill-posed, and no solver will find an
# answer that is not there. A driver has to say so when it happens, and this
# notebook quotes nothing from the run that failed.
#
# ## 8. What is still missing
#
# These solves are **instantaneous**, and the rheology has no memory. The band
# is where it is because of the notch; nothing has moved, and on the next solve
# the rock is as strong as it was before.
#
# Real faults remember. Slip damages rock, damaged rock is weaker, and weaker
# rock takes the next increment of slip too. Modelling that means **strain
# weakening**, reducing cohesion and friction as plastic strain accumulates, and
# it needs a model that steps through time, because in a single solve there is
# nothing to accumulate. That is T10.

# %% [markdown]
# ## Extend this
#
# * Change the friction angle in `tools/gadopt_lithosphere_case.py` to 15° and
#   work out the three predictions for it. Do the bands of the two modes move
#   closer together, as they should?
# * Repeat section 6 for the stiffer layer (`strong_viscosity=3e23`). Its band is
#   only a few cells wide at 128 cells. Is it still converged?
# * Repeat section 3 for the stiffer layer (`strong_viscosity=3e23`). How many
#   seconds do five Picard steps save now?
# * Lower the floor on the yielded viscosity (`visc_floor=3e19`). Nothing in the
#   table changes. What does that tell you about the floor?
#
# **Next:** T10 makes the model time-dependent, with material advection,
# accumulated plastic strain and strain weakening, and turns this benchmark into
# a rift.
#
# ## References
#
# Anderson, E. M. (1905). The dynamics of faulting. *Transactions of the Edinburgh
# Geological Society*, 8, 387–402. https://doi.org/10.1144/transed.8.3.387
#
# Arthur, J. R. F., Dunstan, T., Al-Ani, Q. A. J. L., & Assadi, A. (1977). Plastic
# deformation and failure in granular media. *Géotechnique*, 27(1), 53–74.
# https://doi.org/10.1680/geot.1977.27.1.53
#
# Duretz, T., de Borst, R., Yamato, P., & Le Pourhiet, L. (2020). Toward robust
# and predictive geodynamic modeling: The way forward in frictional plasticity.
# *Geophysical Research Letters*, 47, e2019GL086027.
# https://doi.org/10.1029/2019GL086027
#
# Fraters, M. R. T., Bangerth, W., Thieulot, C., Glerum, A. C., & Spakman, W.
# (2019). Efficient and practical Newton solvers for non-linear Stokes systems in
# geodynamic problems. *Geophysical Journal International*, 218(2), 873–894.
# https://doi.org/10.1093/gji/ggz183
#
# Kaus, B. J. P. (2010). Factors that control the angle of shear bands in
# geodynamic numerical models of brittle deformation. *Tectonophysics*, 484(1–4),
# 36–47. https://doi.org/10.1016/j.tecto.2009.08.042
#
# Roscoe, K. H. (1970). The influence of strains in soil mechanics.
# *Géotechnique*, 20(2), 129–170. https://doi.org/10.1680/geot.1970.20.2.129
#
# Spiegelman, M., May, D. A., & Wilson, C. R. (2016). On the solvability of
# incompressible Stokes with viscoplastic rheologies in geodynamics.
# *Geochemistry, Geophysics, Geosystems*, 17(6), 2213–2238.
# https://doi.org/10.1002/2015GC006228
#
# Vermeer, P. A. (1990). The orientation of shear bands in biaxial tests.
# *Géotechnique*, 40(2), 223–236. https://doi.org/10.1680/geot.1990.40.2.223
