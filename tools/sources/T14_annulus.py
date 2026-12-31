# %% [markdown]
# # T14 — The annulus: a mantle without side walls
#
# **Part 4, the mantle.**
#
# Every model so far has lived in a box, and a box has side walls. What happens at them
# is an invention, because the mantle has no edge. A slice through a planet does without
# them. It is an annulus, closed on itself, and its surface is longer than its base.
#
# This notebook asks what follows from the shape. It fixes how the heat that enters at
# the base spreads over the surface, and how warm the inside gets. Neither needs a model,
# so both can test one. What the shape does not fix is how many plumes rise. That depends
# on how the model was started, and the model takes a very long time to forget it.
#
# ## Learning objectives
#
# 1. Say what changes when a domain closes on itself: the heat flow, the temperature
#    inside, and a rotation that the equations leave open.
# 2. Test a model against exact solutions for its shape, one for heat and one for flow.
# 3. Tell a balance that holds from a number that is right.
# 4. Plot several annuli with pyGMT's polar projection.
# 5. Recognise a steady state that depends on where the model came from.
#
# ## Prerequisites and runtime
#
# * T06 (convection in a box), T07 (G-ADOPT).
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 8 minutes** on two cores.

# %%
# === USER CONFIGURATION ===
RA = 1e5                       # Rayleigh number
NCELLS, NLAYERS = 96, 24       # cells around the annulus and across it
REFINE = 3                     # cells in the middle are this many times thicker than those at the boundaries
PLUMES = (3, 4, 5, 6)          # bulges of the temperature that the models start from
TIME = 0.4                     # they stop here, or when nothing changes any more

# %%
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import annulus as AN, launch, plotting

DRIVER = os.path.join("..", "tools", "gadopt_annulus_case.py")
RMIN, RMAX = AN.RMIN, AN.RMAX

# %% [markdown]
# ## 1. What the shape changes
#
# The annulus lies between the radii $r_{\min} = 1.22$ and $r_{\max} = 2.22$. It is one unit
# deep, like the boxes, and the ratio of its radii is that of the Earth's core and surface.
# The base is at a temperature of 1, the surface at 0, and both slip freely. This is the test
# case of Davies et al. (2022), whose equations and elements the model uses.
#
# **Its boundaries differ in length.** The surface is $r_{\max}/r_{\min} = 1.82$ times longer
# than the base. In a steady state the heat that comes in at the base leaves at the
# surface, so per unit of length the heat flow is 1.82 times *larger* at the base.
#
# **It has no walls.** In a box the walls decide how wide the cells may be. Here a whole
# number of them has to fit around, and nothing says which.
#
# **It can spin.** Rock that slips freely on both circles can turn as a whole at no cost.
# Any spin added to a solution of the Stokes equations gives another solution. The matrix is
# singular, and the solver is told in which directions: this one, and a constant added to
# the pressure, which every closed box has as well.
#
# ```python
# undetermined = create_stokes_nullspace(Z, closed=True, rotational=True)
# ```
#
# ## 2. Two known answers
#
# Before the model may convect it has to get right what can be worked out by hand, for heat
# and for flow separately.
#
# **Heat.** If nothing moves, the same heat passes every circle. The circles get longer
# outwards, so the slope of the temperature falls as $1/r$ and the temperature is a logarithm,
#
# $$T(r) = \frac{\ln(r_{\max}/r)}{\ln(r_{\max}/r_{\min})}.$$
#
# The model starts from the straight line of a flat layer, without buoyancy, and has to find
# its own way there.
#
# **Flow.** The temperature $\cos(4\theta)/r$ drives four pairs of cells. Its flow has a
# closed form: the biharmonic equation for the stream function has five terms in powers of
# $r$, and the conditions at the two circles say how much of each (`geodynkit.annulus`
# writes it out). The model solves the Stokes equations once.

# %%
MESHES = ((16, 4), (32, 8), (64, 16), (128, 32))
heat = launch.launch_all(DRIVER, {f"conduction {n}": dict(ncells=n, nlayers=k) for n, k in MESHES},
                         ra=0, start="flat", amplitude=0, tol=1e-6, dt_first=1e-3, dt_max=0.05)
flow = launch.launch_all(DRIVER, {f"flow {n}": dict(ncells=n, nlayers=k) for n, k in MESHES},
                         ra=RA, forcing=4)

exact = AN.driven_flow(4, RA)
error = {"heat": [], "flow": []}
for h, w in zip(heat.values(), flow.values()):
    f = h.fields
    away = f["temperature"] - AN.conduction(f["radius"])[:, None]
    error["heat"].append(np.abs(away).max())
    f = w.fields
    TH, R = np.meshgrid(np.radians(f["theta_deg"]), f["radius"])
    u_r, u_theta = exact(R, TH)
    error["flow"].append(np.hypot(f["u_r"] - u_r, f["u_theta"] - u_theta).max() / np.hypot(u_r, u_theta).max())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
f = heat["conduction 64"].fields
ax[0].plot(RMAX - f["radius"], f["radius"], "0.6", ls="--", label="a flat layer")
ax[0].plot(AN.conduction(f["radius"]), f["radius"], "C3", label="exact")
ax[0].plot(f["temperature"][::10, 0], f["radius"][::10], "ko", ms=4, label="the model")
ax[0].set(xlabel="temperature", ylabel="radius")
cells = np.array([k for _, k in MESHES])
for (what, e), mark in zip(error.items(), ("o-", "s-")):
    ax[1].loglog(cells, e, mark, label=what)
ax[1].loglog(cells, 0.5 * error["heat"][0] * (cells[0] / cells) ** 3.0, "k:", label="third order")
ax[1].set(xlabel="cells across the annulus", ylabel="largest error, relative")
ax[1].set_xticks(cells, cells)
ax[1].minorticks_off()
for a in ax:
    a.legend(fontsize=9, frameon=False)
    a.grid(alpha=0.3)
plotting.letter(ax, ["conduction", "errors"])
plotting.finish(fig)

last = heat["conduction 64"].result
print("heat flow by conduction     base   surface")
print(f"  exact                  {AN.conductive_flow(RMIN):7.4f}   {AN.conductive_flow(RMAX):7.4f}")
print(f"  model, 64 by 16 cells  {last['heat_base']:7.4f}   {last['heat_top']:7.4f}")
order = {what: np.log2(np.array(e[:-1]) / e[1:]) for what, e in error.items()}
print("order of convergence: " + "; ".join(f"{what} " + ", ".join(f"{o:.1f}" for o in v) for what, v in order.items()))
assert min(v[-1] for v in order.values()) > 2.5
assert abs(last["heat_base"] / AN.conductive_flow(RMIN) - 1) < 1e-3

# %% [markdown]
# Heat and flow both converge at third order or better, which is what quadratic elements
# promise. The temperature in the middle is lower than in a flat layer, and the
# conducted heat flow is not 1 any more: 1.37 at the base and 0.75 at the surface.
#
# That matters for the **Nusselt number**. It compares the heat flow of a convecting layer with
# what conduction would carry, and in a box conduction carries 1 everywhere. Many codes,
# G-ADOPT among them, print the mean slope of the temperature at a boundary and call it a
# Nusselt number. In an annulus the two boundaries then have different ones, in a ratio of
# 1.82, at any Rayleigh number. Divided by the conduction of the annulus, they agree.
#
# ## 3. Four models of one mantle
#
# Now let it convect. The four models below have the same equations, the same boundaries and
# the same Rayleigh number. They start from conduction with a small ripple in it, 2 % of the
# temperature difference, and differ in one thing: how many bulges the ripple has.
#
# The viscosity is constant, so the matrix of the Stokes equations is the same at every step.
# The driver factorises it once and only substitutes afterwards. That is why a thousand steps
# take less than a minute.

# %%
runs = launch.launch_all(DRIVER, {f"{n} plumes": dict(wavenumber=n) for n in PLUMES}, ra=RA,
                         ncells=NCELLS, nlayers=NLAYERS, refine=REFINE, courant=2, tol=1e-2, time=TIME)
runs = {n: runs[f"{n} plumes"] for n in PLUMES}
theta, radius = runs[4].fields["theta_deg"], runs[4].fields["radius"]


def late(run, key):
    """Mean over the last quarter of a run: one of the four keeps swinging."""
    t, v = (np.array([s[k] for s in run.steps]) for k in ("time", key))
    dt = np.array([s["dt"] for s in run.steps])
    end = t > 0.75 * t[-1]
    return np.average(v[end], weights=dt[end])


fig = plotting.annulus_panels(
    [r.fields["temperature"] for r in runs.values()], theta, radius,
    stamps=[[letter, f"from {n} bulges"] for letter, n in zip("abcd", runs)],
    u_r=[r.fields["u_r"] for r in runs.values()], u_theta=[r.fields["u_theta"] for r in runs.values()],
    every=14, arrow_cm=0.4, width_cm=5.4, series=[0, 1, 0.02], angles=None)
fig.show()

print(f"{'bulges':>7} {'plumes':>7} {'u_rms':>7} {'heat in':>9} {'heat out':>9} {'ratio':>7} "
      f"{'Nusselt':>8} {'inside':>8} {'ended at':>9}")
inside, nusselt = {}, {}
middle = (radius > RMIN + 0.2) & (radius < RMAX - 0.2)
for n, r in runs.items():
    T = r.fields["temperature"][:, :-1]
    ring = T[radius.size // 2] - T[radius.size // 2].mean()
    plumes = np.sum((ring > 0.1) & (np.roll(ring, 1) <= 0.1))
    q_in, q_out = late(r, "heat_base"), late(r, "heat_top")
    inside[n], nusselt[n] = T[middle].mean(), q_out / AN.conductive_flow(RMAX)
    print(f"{n:>7} {plumes:>7} {late(r, 'u_rms'):7.1f} {q_in:9.3f} {q_out:9.3f} {q_in / q_out:7.3f} "
          f"{nusselt[n]:8.2f} {inside[n]:8.3f} {r.result['time']:9.2f}")
    assert plumes == n and abs(q_in / q_out / (RMAX / RMIN) - 1) < 0.02
print(f"\nr_max / r_min = {RMAX / RMIN:.3f}")

# %% [markdown]
# Hot rock rises from the base, cold rock falls from the surface, and all four keep the
# number of plumes that they started with. Two columns of the table are the same for all,
# and two are not.
#
# **The ratio of the heat flows is that of the radii.** That is the geometry of section 1, and it
# says that heat is conserved on its way through.
#
# **The inside is at 0.385, not at one half.** In a box the two boundary layers are alike and
# share the temperature difference equally. Here they carry the same heat over different
# lengths. Each is as thick as it can be before it becomes unstable, which goes with the drop
# in temperature across it to the power $-1/3$ (T06). Its heat flow is the drop over the
# thickness and goes with the power $4/3$, so that
#
# $$r_{\min}\,(1 - T_i)^{4/3} = r_{\max}\,T_i^{4/3} \quad\Longrightarrow\quad
#   T_i = \frac{1}{1 + (r_{\max}/r_{\min})^{3/4}} .$$
#
# This is the argument of Jarvis (1993). It needs nothing but the two radii:

# %%
T_i = 1.0 / (1.0 + (RMAX / RMIN) ** 0.75)
print(f"boundary-layer argument {T_i:.3f}; the four models {min(inside.values()):.3f} to {max(inside.values()):.3f}")
print(f"Nusselt number from {min(nusselt.values()):.2f} to {max(nusselt.values()):.2f}, "
      f"a difference of {100 * (max(nusselt.values()) / min(nusselt.values()) - 1):.0f} %")
assert all(abs(v / T_i - 1) < 0.03 for v in inside.values())
assert max(nusselt.values()) / min(nusselt.values()) > 1.15

# %% [markdown]
# The argument gives 0.390, within two percent of every model.
#
# **What differs is how much heat gets out.** The mantle with five or six plumes loses a fifth
# more than the one with three. The equations do not choose between them. The start of the
# model does.
#
# ## 4. A balance is not an accuracy
#
# Heat in and heat out agree, once the lengths are taken into account. It is tempting to read
# that as proof that the heat flow is right. Take the model with four plumes on a series
# of meshes and measure the heat flow in two ways: as the slope of the temperature at the
# boundary, and from the energy equation itself. For the second, the equation is tested
# with a function that is one on the boundary and zero at every other node, which leaves
# the heat flow as the only unknown.

# %%
SERIES = {"48 by 12": (48, 12, 1), "64 by 16": (64, 16, 1), "64 by 16, refined": (64, 16, 3),
          "128 by 32, refined": (128, 32, 3)}
mesh = launch.launch_all(DRIVER, {
    f"mesh {name}": dict(ncells=n, nlayers=k, refine=thin) for name, (n, k, thin) in SERIES.items()
}, ra=RA, wavenumber=4, courant=3, tol=1e-2, time=TIME)
mesh = {name: mesh[f"mesh {name}"].result for name in SERIES}

best = mesh["128 by 32, refined"]["heat_top"]
print(f"{'':>20} {'from the slope':^34} {'from the equation':^34}")
print(f"{'cells':>20} " + f"{'in':>9} {'out':>8} {'ratio':>7} {'off':>7} " * 2)
off = {}
for name, r in mesh.items():
    line = f"{name:>20} "
    for way in ("slope", "heat"):
        q_in, q_out = r[f"{way}_base"], r[f"{way}_top"]
        off[name, way] = q_out / best - 1
        line += f"{q_in:9.3f} {q_out:8.3f} {q_in / q_out:7.3f} {100 * off[name, way]:+6.1f}% "
    print(line)
assert abs(mesh["64 by 16"]["slope_base"] / mesh["64 by 16"]["slope_top"] / (RMAX / RMIN) - 1) < 0.01
assert off["64 by 16", "slope"] > 0.05 > 0.02 > abs(off["64 by 16", "heat"])

# %% [markdown]
# On 64 by 16 cells the slopes balance to better than one percent, and both are seven
# percent too large. The balance cannot see that, because the error is the same on both
# sides: sixteen equal cells are too coarse for the thin layers at the boundaries, at the
# base and at the surface alike. A check that compares two numbers of the same run finds what makes
# them differ and nothing else. It takes a second mesh to find the rest.
#
# Two things help. Moving cells from the middle to the boundaries costs nothing. And the
# heat flow from the equation is off by about one percent where the slope is off by
# seven, on the same mesh. The numbers of section 3 are of that kind.
#
# ## 5. How long a mantle remembers
#
# Did the four models of section 3 have enough time? The unit of time is $L^2/\kappa$. For a
# mantle 2890 km deep that diffuses heat at $10^{-6}$ m²/s it is 265 billion years.

# %%
GYR = 2890e3**2 / 1e-6 / (1e9 * 365.25 * 24 * 3600)      # the unit of time in billions of years
fig, a = plt.subplots(figsize=(8.5, 3.9))
for (n, r), colour in zip(runs.items(), ("C0", "k", "C1", "C2")):
    a.plot([s["time"] for s in r.steps], [s["heat_top"] for s in r.steps], colour, lw=1.2, label=f"{n} plumes")
a.axvline(4.5 / GYR, color="C3", ls="--", lw=1.2)
a.annotate("age of the Earth", (4.5 / GYR, 13.2), xytext=(6, 0), textcoords="offset points", color="C3", fontsize=9)
a.set(xlabel="time", ylabel="heat flow at the surface", xlim=(0, TIME), ylim=(0, 14))
a.legend(fontsize=9, frameon=False, loc="lower right", ncol=4)
a.grid(alpha=0.3)
plotting.finish(fig)
print(f"unit of time {GYR:.0f} Gyr; the runs end after {', '.join(f'{r.result["time"] * GYR:.0f}' for r in runs.values())} Gyr")

# %% [markdown]
# Three of the models settle. The one with three plumes looks settled for a while and then
# begins to swing: patches of warmer and colder rock travel round its wide cells with the
# flow, and the heat flow goes up and down as they pass. All four keep their number of plumes
# to the end, and the end is many times the age of the Earth away.
#
# So a steady state is a good test of a code and a poor picture of a planet. The Earth's mantle
# is more vigorous. Its Rayleigh number is a hundred times higher or more, and velocities grow
# with its power of about $2/3$ (from 42.9 at $10^4$ to 193 at $10^5$ in the benchmark of T06).
# That makes the clock of the figure run twenty times faster. Even then the whole age of the
# Earth is about as long as these models take to settle, and all the while plates form,
# move and vanish at the surface. The pattern of such a mantle is its history. T15 puts that
# history in.
#
# ## Extend this
#
# * Start from two bulges, and from eight. How many plumes do you end up with? Do more plumes
#   always carry more heat?
# * Raise `RA` to $10^6$, on 160 by 40 cells with `refine=4` and up to `time=0.08`. Which of
#   the numbers of section 3 change, and which cannot? How does the Nusselt number compare
#   with the power 1/3 of T06?
# * Work out the temperature inside a *sphere*, where areas go with the square of the radius.
#   Deschamps et al. (2010) measured $f^2/(1+f^2)$, with $f = r_{\min}/r_{\max}$, in
#   three dimensions. How close does the argument get?
# * Run the model with three plumes to `time=1`, on 64 by 16 equal cells and on 128 by 32 with
#   `refine=3`, and plot `u_rms` against time. Do the swings die away? What do the two meshes
#   agree on, and what can you learn from neither?
#
# **Next:** T15 replaces the free surface of the annulus with the plates of the last 250
# million years.
#
# ## References
#
# Davies, D. R., Kramer, S. C., Ghelichkhan, S., & Gibson, A. (2022). Towards automatic
# finite-element methods for geodynamics via Firedrake. *Geoscientific Model Development*,
# 15(13), 5127–5166. https://doi.org/10.5194/gmd-15-5127-2022
#
# Deschamps, F., Tackley, P. J., & Nakagawa, T. (2010). Temperature and heat flux scalings
# for isoviscous thermal convection in spherical geometry. *Geophysical Journal
# International*, 182(1), 137–154. https://doi.org/10.1111/j.1365-246X.2010.04637.x
#
# Jarvis, G. T. (1993). Effects of curvature on two-dimensional models of mantle convection:
# Cylindrical polar coordinates. *Journal of Geophysical Research*, 98(B3), 4477–4485.
# https://doi.org/10.1029/92JB02117
