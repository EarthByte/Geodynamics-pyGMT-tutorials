# %% [markdown]
# # T17 — What holds a mountain belt up: roots, and a plate that bends
#
# **Part 5, mountain belts.**
#
# The mountain belt of T13 left a riddle behind. It had a crest five kilometres
# high and a root to go with it, as a floating crust should. But on both sides of the
# crest lay a trough, almost four kilometres deep in one place, *where the crust had
# become thicker*. A crust that floats does not do that. Something was holding those
# columns down, and something else was holding the crest up.
#
# This notebook finds out what. It has to be able to trust the two boundaries that
# decide the matter, the surface and the base, so it starts with a benchmark for
# each. The second fails with the standard time step, for a reason that can be written
# down in a line. Then it weighs the belt column by column, and explains nearly all
# of its topography with one equation and two numbers.
#
# ## Learning objectives
#
# 1. Say how much of a thickened crust stands above the old surface, and why.
# 2. Measure the density a free surface loads the flow with, from a relaxation time.
# 3. Derive the stability limit of a time step that treats the surface implicitly
#    and the interfaces under it explicitly, and watch it hold.
# 4. Separate the weight that floats from the weight that the plate carries.
# 5. Bend a plate with a load and with a push, and read its elastic thickness off
#    the topography.
#
# ## Prerequisites and runtime
#
# * T11 (the floating base), T13 (the belt).
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 4 minutes** on two cores, for three benchmarks and two model runs.

# %%
# === USER CONFIGURATION ===
CRUST_KM = 35.0           # T10's column: half upper, half lower crust
NX, NY = 128, 32          # cells across and down a box of 400 km by 100 km
DT = 5e-3                 # longest timestep, in units of H/U0 = 40 Myr
STEPS = 40                # 8 Myr, in which the walls move by 40 km
THETAS = (1.0, 0.8)       # time weighting of the free surface, tried in section 3

# %%
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import flexure as FL, launch, lithosphere as LI, plotting

DRIVER = os.path.join("..", "tools", "gadopt_orogen_case.py")
MODEL = dict(base="open", width_km=400, nx=NX, ny=NY, crust_km=CRUST_KM,
             seed_mode="centre", seed_km=10, dt_max=DT, steps=STEPS)
COLUMN = LI.scaled_column(CRUST_KM)
RHO_C, RHO_M = COLUMN[0].density, COLUMN[-1].density
G, YEAR = 9.81, 86400 * 365.25

runs = launch.launch_all(DRIVER, {
    "mountain belt": dict(mode="shortening", **MODEL),
    "rift": dict(mode="extension", **MODEL),
    "relaxation": dict(benchmark="relaxation", fs_theta=0.5),
    **{f"slab, theta {theta}": dict(benchmark="slab-drop", fs_theta=theta) for theta in THETAS},
})
belt, rift = runs["mountain belt"], runs["rift"]
assert belt.result["failure"] is None and rift.result["failure"] is None

# %% [markdown]
# ## 1. What a floating crust keeps
#
# Add a thickness $\Delta h$ of crust to a column that floats on the mantle. The
# column sinks until the mantle it has pushed out of the way weighs what was added,
# and what is left above the old surface is
#
# $$\eta = \left(1 - \frac{\rho_c}{\rho_m}\right)\Delta h .$$
#
# The rest hangs below the old Moho as a root. That is Airy's isostasy (1855). In a
# crust of several layers it holds layer by layer, and the parts add up.

# %%
print(f"{'layer':>20} {'density':>8} {'left standing':>14}")
for layer in COLUMN:
    print(f"{layer.name:>20} {layer.density:8.0f} {100 * (1 - layer.density / RHO_M):12.0f} %")

shortening = belt.result["shortening_percent"] / 100
by_hand = sum(shortening * layer.thickness_km * (1 - layer.density / RHO_M) for layer in COLUMN)
f = belt.fields
middle = np.argmax(f["moho_km"])
extra = f["moho_km"][middle] + f["topography_km"][middle] - CRUST_KM
print(f"\nThe walls push {100 * shortening:.0f}% more rock into the box. Afloat, the surface is "
      f"{by_hand:.2f} km higher on average.\nIn the middle of the belt the crust has gained {extra:.0f} km. "
      f"Afloat, it stands {f['isostatic_km'][middle]:.1f} km high.")

# %% [markdown]
# Less than a fifth is left standing. A mountain four kilometres high needs some
# twenty-five kilometres of extra crust if it is to float, and the middle of T13's belt
# has nearly that. So far there is no riddle.
#
# ## 2. First boundary: what does the surface weigh?
#
# Take a box of uniform viscosity $\mu$, put a cosine of topography on it and let
# go. With free-slip walls and base, wavenumber $k$ and depth $D$ it decays as
# $e^{-t/\tau}$ with
#
# $$\tau = \frac{2 k \mu}{\rho g}\;
#   \frac{Dk + \sinh Dk\,\cosh Dk}{\sinh^2 Dk}$$
#
# (Kramer et al., 2012). The experiment fixes everything in this expression but
# $\rho$, the density of the load. So the measured decay time tells with which density
# the surface really presses on the flow, whatever was intended. T11 explained why
# that is worth asking: the driver writes buoyancy against a reference density, and
# the surface has to be told about it.

# %%
relax = runs["relaxation"].result
t = np.array(relax["time_kyr"])
fig, a = plt.subplots(figsize=(6.5, 3.6))
start, tau = relax["amplitude_m"][0], relax["tau_analytic_kyr"]
a.semilogy(t, start * np.exp(-t / tau), "k-", lw=1.2, label="exact, for a load of 2700 kg/m³")
a.semilogy(t, start * np.exp(-t / tau * 2100.0 / 2700.0), color="0.6", lw=1.2, ls="--",
           label="exact, for 2100 kg/m³")
a.semilogy(t[::2], relax["amplitude_m"][::2], "o", color="C3", ms=4, label="model")
a.set(xlabel="time (kyr)", ylabel="amplitude of the cosine (m)", xlim=(0, t[-1]))
a.set_yticks([20, 50, 100], labels=["20", "50", "100"])
a.minorticks_off()
a.legend(fontsize=8, frameon=False)
a.grid(alpha=0.3)
plotting.finish(fig)

print(f"decay time {relax['tau_over_analytic']:.4f} of the exact {tau:.0f} kyr: the surface weighs "
      f"{relax['load_density']:.0f} kg/m3, the rock {relax['rho']:.0f}")
assert abs(relax["load_density"] / relax["rho"] - 1.0) < 0.01

# %% [markdown]
# The model sits on the line for the rock it is made of. The dashed line is where it
# would be if the surface were handed the density of the rock, on top of a buoyancy
# that already contains the difference between that and the reference of 3300:
# $2700 + (2700 - 3300) = 2100$. The restoring force would be a fifth too small.
# Nothing in a picture of such a run looks wrong. It just relaxes at the wrong rate.
#
# ## 3. Second boundary: can a column sink?
#
# Now the base. Leave the walls where they are and start with the surface two
# kilometres above its level everywhere, as if a slab of upper crust had been laid on
# a column that was in balance. Nothing has to deform. The column sinks as a whole,
# mantle leaves through the open base, and it should stop when
# $1 - \rho_c/\rho_m = 0.18$ of the slab is still standing.
#
# This also tests the time stepping, and more sharply than one might think. The height
# of the surface is part of the solution and is advanced *implicitly*, weighted
# $\theta$ towards the end of the step. The interfaces below are moved *afterwards*,
# with the velocity just found. So while the surface is being balanced, the root is
# still the old one:
#
# $$\rho_c\,\big[\theta\,\eta^{n+1} + (1-\theta)\,\eta^{n}\big]
#   = (\rho_m - \rho_c)\,(\eta^0 - \eta^{n})$$
#
# With $a = (\rho_m - \rho_c)/\rho_c$ that gives each height from the one before,
#
# $$\eta^{n+1} = \frac{a\,\eta^0 - (a + 1 - \theta)\,\eta^{n}}{\theta} .$$
#
# It has Airy's value as its resting point, and the distance from it is multiplied by
# $-(a + 1 - \theta)/\theta$ in every step. That shrinks only if
#
# $$\theta > \frac{1 + a}{2} = \frac{\rho_m}{2\rho_c} .$$

# %%
excess = (RHO_M - RHO_C) / RHO_C
print(f"stable for theta > {0.5 * (1 + excess):.2f}")
for theta in (0.5, *sorted(THETAS)):
    print(f"  theta = {theta:.1f}: the error is multiplied by {-(excess + 1 - theta) / theta:+.2f} per step")
print("\nthe driver, asked for theta = 0.5:")
try:
    launch.launch(DRIVER, "refused", benchmark="slab-drop", fs_theta=0.5)
    raise AssertionError("an unstable time step was accepted")
except RuntimeError as refusal:
    print("  " + str(refusal).strip().splitlines()[-1])

# %% [markdown]
# G-ADOPT's default is $\theta = 0.5$, which is the more accurate choice for a surface
# above a rigid floor. On a floating column it is on the wrong side of the limit. The
# column would overshoot by 44% more in every step, and the driver does not let such a
# run begin. With larger values the model can be laid beside the formula, step by step:

# %%
def heights(theta, n):
    """The recurrence: height of the surface after 0 ... n steps, for a slab of 1."""
    eta = [1.0]
    for _ in range(n):
        eta.append((excess - (excess + 1 - theta) * eta[-1]) / theta)
    return np.array(eta)


fig, a = plt.subplots(figsize=(6.5, 3.6))
for theta, colour in zip(THETAS, ("C3", "C0")):
    model = np.array(runs[f"slab, theta {theta}"].result["ratio_by_step"])
    formula = heights(theta, model.size - 1)
    a.plot(formula, "-", color=colour, lw=1.0)
    a.plot(model, "o", color=colour, ms=4, label=rf"$\theta$ = {theta}")
    print(f"theta = {theta}: {model[-1]:.4f} of the slab left standing, Airy says {1 - RHO_C / RHO_M:.4f}; "
          f"furthest from the formula {np.abs(model - formula).max():.4f}")
    assert abs(model[-1] - (1 - RHO_C / RHO_M)) < 0.005
    assert np.abs(model - formula).max() < 0.01
a.axhline(1 - RHO_C / RHO_M, color="k", lw=0.8, ls=":")
a.set(xlabel="step", ylabel="height of the surface / thickness of the slab")
a.legend(fontsize=8, frameon=False)
a.grid(alpha=0.3)
plotting.finish(fig)

# %% [markdown]
# Lines are the formula, dots the model, and the dotted line is Airy. With
# $\theta = 1$ the first step sinks the *whole* slab, because no root is there yet to
# hold it up, and the second step gives some of it back. Whether a scheme can reach an
# equilibrium is a property of the scheme, and here it depends on a ratio of two
# densities. In a model that is being pushed the same lag remains as a small error: the
# surface answers each step's thickening before the root has followed.
#
# Both boundaries do what they should. Now the mountain.
#
# ## 4. Weighing the belt
#
# At which height *would* each column of the model float? Section 1 has the answer. Of all
# that a layer has gained, its part is left standing:
#
# $$\eta_{\text{float}}(x) = \sum_i \left(1 - \frac{\rho_i}{\rho_m}\right) \Delta h_i(x) .$$
#
# The driver goes another way. It adds up the density of a column, compares its weight with
# that of the column the model started from, and lets it rise or sink until they agree.
#
# The walls slide freely and the base is open, so nothing from outside holds the box
# up. The surface of the model need not be at the floating height column by column, but on
# average it must.

# %%
x, surface = f["x_km"], f["topography_km"]
floats = sum((1 - density / RHO_M) * gained for gained, density in FL.thickening(f, COLUMN))
mean = lambda profile: np.trapezoid(profile, x) / np.ptp(x)
print(f"mean height of the surface   {mean(surface):.3f} km")
print(f"mean height of floating      {mean(floats):.3f} km")
print(f"by hand, from section 1      {by_hand:.3f} km")
apart = np.abs(floats - f["isostatic_km"]).max()
print(f"floating by layers and by weight differ by {apart:.3f} km at most")
assert apart < 0.02
assert abs(mean(surface) / mean(floats) - 1.0) < 0.05
assert abs(mean(surface) / by_hand - 1.0) < 0.08

fig, a = plt.subplots(figsize=(8.5, 4.0))
a.plot(x, surface, "k-", lw=2, label="the surface")
a.plot(x, floats, "C0--", lw=1.6, label="where each column would float")
a.fill_between(x, floats, surface, where=surface > floats, color="C1", alpha=0.35, lw=0,
               label="held up by the plate")
a.fill_between(x, floats, surface, where=surface < floats, color="C2", alpha=0.35, lw=0,
               label="held down by the plate")
a.set(xlabel="distance (km)", ylabel="height (km)", xlim=(0, 400))
a.grid(alpha=0.3)
a.legend(fontsize=8, frameon=False, loc="lower left")
plotting.finish(fig)

carried = surface - floats
print(f"\nheld up by at most {carried.max():.1f} km and held down by at most {-carried.min():.1f} km, "
      f"which takes {RHO_M * G * max(carried.max(), -carried.min()) * 1e3 / 1e6:.0f} MPa")
assert carried.max() > 1.5 and carried.min() < -3.0

# %% [markdown]
# On average the box floats to within three percent. No single column does. The
# troughs are far below the height they would float at, and the swells and the crest
# are above it. What one part of the plate cannot carry another part does, and the
# stresses that pass the load along are of the order of a hundred megapascals.
#
# ## 5. A plate that bends
#
# Forget the layers, the shear zones and the flow laws, and replace the whole
# lithosphere with a thin elastic plate of rigidity $D$ lying on the mantle. A load
# $q$ bends it down by $w$, until its stiffness and the displaced mantle hold the
# load:
#
# $$D\,\frac{d^4 w}{dx^4} + N\,\frac{d^2 w}{dx^2} + \rho_m g\,w = q .$$
#
# The middle term is less well known. $N$ is the horizontal force on the plate, the
# number that T13 was about. In a flat plate it does nothing to the shape. In a plate
# that is bent already it pushes the bend further, as pressing on the ends of a bent
# ruler does. If $N$ is negative, a pull, it straightens the plate.
#
# Take the load apart into cosines. A cosine of wavenumber $k$ answers with a cosine,
#
# $$w = \frac{q}{\rho_m g}\;\frac{1}{1 + (D k^4 - N k^2)/\rho_m g} ,$$
#
# and the second factor compares the plate with one that has no stiffness and just
# floats. `geodynkit.flexure` adds the cosines up.

# %%
wavelength = np.geomspace(30.0, 2000.0, 400)
k = 2 * np.pi / (wavelength * 1e3)
D = FL.rigidity(19.0)
push, pull = (r.steps[-1]["force_tn_m"] * 1e12 for r in (belt, rift))
fig, a = plt.subplots(figsize=(7.5, 3.9))
for N, colour, name in ((push, "C3", "pushed as hard as the belt"), (0.0, "k", "left alone"),
                        (pull, "C0", "pulled as hard as the rift")):
    a.semilogx(wavelength, 1 / (1 + (D * k**4 - N * k**2) / (RHO_M * G)), color=colour, lw=1.7,
               label=f"{name}, {N / 1e12:.0f} TN/m")
a.axhline(1.0, color="0.6", lw=0.8)
a.set(xlabel="wavelength of the load (km)", ylabel="deflection / deflection\nwithout stiffness",
      xlim=(30, 2000), ylim=(0, None))
a.set_xticks([30, 100, 300, 1000], labels=["30", "100", "300", "1000"])
a.grid(alpha=0.3, which="both")
a.legend(fontsize=8, frameon=False, loc="upper left")
plotting.finish(fig)

folds = 2 * np.pi * (D / (RHO_M * G)) ** 0.25 / 1e3
print(f"a plate 19 km thick folds by itself under {FL.critical_push(D) / 1e12:.0f} TN/m, "
      f"in waves of {folds:.0f} km")
print(f"under the push of the belt, loads wider than {2 * np.pi * np.sqrt(D / push) / 1e3:.0f} km "
      "sink deeper than they would on a plate without stiffness")
assert push < FL.critical_push(D)

# %% [markdown]
# A plate is a filter. It holds up narrow loads and lets wide ones float: a mountain has
# no root of its own, a mountain range has one. Pushing changes that. The plate of
# the belt gives way to loads some 250 km across more than twice as much as a plate
# without any stiffness would, and at a somewhat greater push it would fold without a
# load. In [`course/explore.ipynb`](../course/explore.ipynb) you can bend such a plate with sliders.
#
# ## 6. The belt and the rift as bent plates
#
# The load comes from the model. Crust has been thickened, layer by layer, and that
# thickening is known at every $x$. What is not known is how much of it would stand on
# top of the plate if nothing could sink; call that part $s$. That leaves two numbers
# to find, $D$ and $s$. The force is not one of them. The model has recorded it.

# %%
fig, ax = plt.subplots(2, 1, figsize=(8.5, 6.6), sharex=True)
plates = {}
print(f"{'':>14} {'force':>12} {'elastic thickness':>18} {'part on top':>12} "
      f"{'misfit':>9} {'explained':>10}")
for a, (name, r) in zip(ax, (("mountain belt", belt), ("rift", rift))):
    h = r.fields["topography_km"]
    a.plot(x, h, "k-", lw=2, label="the model")
    for label, N, style in (("bent plate, with the force", r.steps[-1]["force_tn_m"] * 1e12, "C3-"),
                            ("bent plate, without it", 0.0, "C0--")):
        plate = FL.fit_plate(x, h, FL.thickening(r.fields, COLUMN), push=N)
        plates[name, label] = plate
        a.plot(x, plate.surface_km, style, lw=1.6, label=label)
        print(f"{name:>14} {N / 1e12:7.0f} TN/m {plate.elastic_km:15.0f} km {plate.share:12.2f} "
              f"{plate.misfit_km:6.2f} km {100 * plate.explained:8.0f} %")
    a.set(ylabel="height (km)", xlim=(0, 400))
    a.grid(alpha=0.3)
ax[1].set_xlabel("distance (km)")
ax[1].legend(fontsize=8, frameon=False, loc="lower left")
plotting.letter(ax, ["mountain belt", "rift"])
plotting.finish(fig)

pushed, unpushed = (plates["mountain belt", key] for key in
                    ("bent plate, with the force", "bent plate, without it"))
assert pushed.explained > 0.6 and unpushed.explained < 0.3
assert plates["rift", "bent plate, with the force"].explained > 0.95

# %% [markdown]
# The rift is a bent plate and hardly anything else. Two numbers give its basin, its
# steep sides and its shoulders to within a third of a kilometre.
#
# The belt is the more interesting case. A plate that only carries the weight of the
# mountains cannot explain it: it makes the crest too high, the troughs too shallow,
# and the swells beyond them hardly show. **Give it the force of T13 as well and the
# troughs and swells appear**, in the right places and nearly the right size. The
# troughs are deep because the plate is being pushed while it is bent. (The rest of
# the misfit is at the crest and at the walls. The plate of the model is broken in the
# middle, and that of the theory is not.)
#
# So the riddle is solved. The troughs lie low because the belt weighs on the plate and
# because the plate is squeezed, and the crest stands two kilometres higher than it would
# float because the plate takes part of its weight.
#
# Such troughs exist. They run along the front of nearly every mountain range, filled
# with what the range has shed: the Ganges plain, the Swiss Molasse, the plains east of
# the Rocky Mountains. Karner & Watts (1983) fitted bent plates to three of them. And
# there is a place where the push alone does the work. South of the Bay of Bengal the
# floor of the Indian Ocean lies in folds some 190 km from crest to crest (McAdoo &
# Sandwell, 1985). It is the plate that carries India against Asia, and it buckles.
#
# ## 7. An elastic plate made of rock that flows and breaks
#
# There is nothing elastic in the model. What does it mean that it bends like an elastic
# plate 19 or 24 km thick? The lithosphere of the model is strong down to 45 km or so.
#
# Burov & Diament (1995) have an answer. The strength envelope shows strong layers
# with weaker rock in between (T10). When a stack of sheets is bent, and the sheets can
# slide on each other, each bends by itself, and the rigidities add up. Rigidity goes
# with the cube of the thickness, so
#
# $$T_e = \big(h_1^3 + h_2^3 + h_3^3\big)^{1/3},$$
#
# far less than the thickness of the whole stack. Take for $h_i$ the part of each layer
# that breaks instead of flowing (`lithosphere.breaking_layers`):

# %%
z = np.linspace(0.0, 100.0, 2001)
heat_flow = LI.heat_flow_for_base_temperature(1613.0, COLUMN)
print(f"{'':>14} {'strong layers (km)':>22} {'their stack':>12} {'cube rule':>10} {'the model':>10}")
estimate = {}
for name, mode in (("mountain belt", "shortening"), ("rift", "extension")):
    env = LI.strength_envelope(z, strain_rate=0.5e-2 / YEAR / 400e3, column=COLUMN,
                               mode=mode, surface_heat_flow=heat_flow)
    h = LI.breaking_layers(env, COLUMN)
    strong_to = z[env["brittle_MPa"] < env["ductile_MPa"]].max()
    estimate[name] = FL.stack(h)
    fitted = plates[name, "bent plate, with the force"].elastic_km
    print(f"{name:>14} {'  '.join(f'{v:4.0f}' for v in h):>22} {strong_to:9.0f} km "
          f"{estimate[name]:7.0f} km {fitted:7.0f} km")
    assert abs(estimate[name] / fitted - 1.0) < 0.35

# %% [markdown]
# The rule comes within a quarter of the plate that the topography asked for, in both
# cases from below. That is as good as can be expected: rock a little below the depth
# where it stops breaking is still strong, and the layers do not slide on each other
# quite freely. It is also right about the order. The plate bends more easily when it
# is pushed, because pushing makes rock stronger where it breaks and so moves the depth
# upwards at which flowing becomes the easier way.
#
# **The elastic thickness of a continent is not a depth at which something is.** It
# is a summary of several strong layers, and it changes with their temperature and with
# the load. T18 measures it for four mountain belts from cold to hot.
#
# ## What this leaves out
#
# * **Sediment.** The troughs of the model stay empty. Real ones are filled, and the
#   fill weighs on the plate and makes them deeper and wider.
# * **Erosion.** It takes load off the crest, and the root rises.
# * **Heat and density.** Density depends on the rock alone. A cold, thickened mantle
#   would pull the belt down as well.
#
# ## Extend this
#
# * Fill the troughs with sediment of 2300 kg/m³ up to the old surface. It is one more
#   load: bend the plate under its weight with `flexure.deflection`, fill what has sunk,
#   and repeat until nothing changes. Do it without the force first. How much deeper is
#   the basement? Then do it with the force of the belt. What happens, and what would
#   stop it in nature?
# * Lay a slab of −2 km on the column of section 3 (`eta0_km=-2`), that is, take one
#   away. Does the surface come back up by the same fraction?
# * Add 0.7 to `THETAS`. Use the recurrence to predict the first three heights before
#   you run it. One of them is negative. What would that mean for a real slab?
# * Fit the belt at its fifth, tenth and twentieth step (`keep=[5, 10, 20]`). Does the
#   elastic thickness fall as the belt grows? Burov & Diament (1995) expect it to.
#
# **Next:** T18 keeps this box and changes the temperature at the Moho, from a craton's
# to that of the hot side of a subduction zone.
#
# ## References
#
# Airy, G. B. (1855). On the computation of the effect of the attraction of
# mountain-masses, as disturbing the apparent astronomical latitude of stations in
# geodetic surveys. *Philosophical Transactions of the Royal Society of London*, 145,
# 101–104. https://doi.org/10.1098/rstl.1855.0003
#
# Burov, E. B., & Diament, M. (1995). The effective elastic thickness (Te) of
# continental lithosphere: What does it really mean? *Journal of Geophysical Research*,
# 100(B3), 3905–3927. https://doi.org/10.1029/94JB02770
#
# Karner, G. D., & Watts, A. B. (1983). Gravity anomalies and flexure of the lithosphere
# at mountain ranges. *Journal of Geophysical Research*, 88(B12), 10449–10477.
# https://doi.org/10.1029/JB088iB12p10449
#
# Kramer, S. C., Wilson, C. R., & Davies, D. R. (2012). An implicit free surface
# algorithm for geodynamical simulations. *Physics of the Earth and Planetary
# Interiors*, 194–195, 25–37. https://doi.org/10.1016/j.pepi.2012.01.001
#
# McAdoo, D. C., & Sandwell, D. T. (1985). Folding of oceanic lithosphere. *Journal of
# Geophysical Research*, 90(B10), 8563–8569. https://doi.org/10.1029/JB090iB10p08563
