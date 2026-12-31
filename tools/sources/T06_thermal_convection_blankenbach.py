# %% [markdown]
# # T06 — Thermal convection and the Blankenbach benchmark
#
# **Part 1, the numerical ladder.** Its last rung.
#
# Everything so far has been one physical process at a time. Now we couple two:
# buoyancy drives flow, flow carries heat, heat changes buoyancy. That feedback
# loop is mantle convection.
#
# Non-dimensionalised the standard way, the whole system collapses onto a single
# number, the **Rayleigh number**
#
# $$\mathrm{Ra} = \frac{\rho g \alpha \Delta T\, d^3}{\eta \kappa}$$
#
# In these units the box is the unit square, $\eta = \kappa = 1$, temperature runs
# from 0 at the top to 1 at the bottom, and buoyancy enters as $\mathrm{Ra}\,T$.
#
# **And this notebook is where we stop trusting ourselves.** Blankenbach et al.
# (1989) compared finite-difference, finite-element and spectral codes on this
# problem and published best estimates of the true solution. If we cannot
# reproduce them, the suite is wrong. If we can, everything upstream of this
# notebook has been tested along with it.
#
# ## Learning objectives
#
# 1. Couple Stokes to the energy equation: flow from temperature, then heat
#    through the faces of every cell.
# 2. Diagnose a convecting system with the **Nusselt number** and RMS velocity.
# 3. Measure the order of convergence on three grids, and compare with a
#    published benchmark.
# 4. Use **Richardson extrapolation** to get an accurate answer from
#    inaccurate ones.
#
# ## Prerequisites and runtime
#
# * T01–T05.
# * Runs in
#   [the conda environment](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-conda-environment): NumPy, SciPy and pyGMT.
# * **Runtime: about 1 minute**, for three resolutions run to a steady state.

# %%
# === USER CONFIGURATION ===
RA = 1e4                   # Rayleigh number: 1e4 is case 1a of the benchmark, 1e5 is case 1b
RESOLUTIONS = (16, 32, 64) # cells per side, each grid twice as fine as the last
MAX_STEPS = 20000
TOL = 1e-4                 # steady when no cell's temperature changes faster than this

# %%
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import plotting
from geodynkit.convection import BLANKENBACH_1A, BLANKENBACH_1B, ConvectionModel, heat_fluxes

# At any other Rayleigh number there is nothing published to compare with.
PUBLISHED = {1e4: BLANKENBACH_1A, 1e5: BLANKENBACH_1B}.get(RA, {"Ra": RA, "Nu": np.nan, "v_rms": np.nan})
print("Blankenbach et al. (1989): isoviscous, heated from below, unit box")
for k, v in PUBLISHED.items():
    print(f"  {k:6s} = {v}")

# %% [markdown]
# ## 1. One timestep
#
# Two things happen in a step:
#
# 1. **solve Stokes** for the velocity implied by the current temperature (T04);
# 2. **move heat through every cell face** with that velocity, by advection and
#    by conduction together.
#
# The Stokes solve has no time derivative in it. The flow is determined
# instantaneously, so the timestep is entirely about transport.
#
# Temperature sits at cell centres, where the Stokes grid keeps density, and
# the velocities of T04 already sit on the faces between cells. So the energy
# equation can be written as a budget: a cell warms by what flows in through
# its four faces, less what flows out. Whatever leaves one cell enters its
# neighbour, so no heat is created or lost inside the box. This is a
# finite-volume scheme.
#
# The heat carried through a face is the velocity there times the mean of the
# two temperatures either side. That is the centred scheme of T03, the one
# that blew up. It does not blow up here, because conduction is in the same
# step and damps what the centred flux amplifies, provided the step is shorter
# than $2\kappa/v^2$ as well as the conductive limit of T02 (Hindmarsh et al.,
# 1984). Physical diffusion does the work that upwind's numerical diffusion
# did in T03, and brings no error with it.
#
# The top and bottom walls lie half a cell from the first cell centres. The
# wall temperature is imposed there, through a ghost cell beyond the wall whose
# value is chosen so that the mean of ghost and first cell is the wall
# temperature. The sides are insulating, as in T02.

# %%
model = ConvectionModel(nx=RESOLUTIONS[0], nz=RESOLUTIONS[0], Ra=RA)
print(model.grid)

fig = plotting.field_panel(
    model.T, model.x, model.z, kind="temperature",
    label="temperature", unit="non-dimensional",
    xlabel="x", ylabel="depth", width_cm=10.0,
)
fig.show()

# %% [markdown]
# The run starts from a conductive profile with a perturbation of one cell's
# width. Before running it, check the budget on a box that is far out of
# balance, one colder inside than conduction would have it. Over one step its
# heat content should change by exactly what crosses its top and bottom.

# %%
trial = ConvectionModel(nx=RESOLUTIONS[0], nz=RESOLUTIONS[0], Ra=RA)
trial.T = trial.T ** 2                 # too cold inside: heat must flow in
trial.solve_flow()

dx, dz = trial.grid.dx, trial.grid.dz
qx, qz = heat_fluxes(trial.T, trial.vx, trial.vz, dx, dz)
before = trial.T.sum() * dx * dz
dt = trial.timestep()
gained = trial.T.sum() * dx * dz - before
through_walls = dt * (qz[0].sum() - qz[-1].sum()) * dx          # q is positive downwards

print(f"heat content of the box changed by  {gained:.15f}")
print(f"heat through top and bottom walls   {through_walls:.15f}")
print(f"largest flux through a side wall    {np.abs(qx[:, [0, -1]]).max():.1e}")
assert gained > 0 and abs(gained / through_walls - 1) < 1e-10
assert np.abs(qx[:, [0, -1]]).max() < 1e-14

# %% [markdown]
# They agree to round-off, and no reference solution was needed to find that
# out.
#
# ## 2. Run to steady state
#
# At Ra = 1e4 the system settles into a single steady cell, so we can integrate
# until the temperature field stops changing instead of guessing an end time.

# %%
runs = {}
for n in RESOLUTIONS:
    m = ConvectionModel(nx=n, nz=n, Ra=RA)
    t0 = time.time()
    steps = m.run(max_steps=MAX_STEPS, tol=TOL)
    assert m.rate < TOL, f"n = {n} is not steady after {steps} steps"
    runs[n] = m
    print(f"n={n:3d}: {steps:5d} steps, t={m.time:.3f}, {time.time() - t0:5.1f} s  "
          f"|  Nu={m.nusselt():.4f}  v_rms={m.v_rms():.3f}")

# %% [markdown]
# Because advection and conduction are computed from the same temperature field
# and applied in one step, a field that has stopped changing satisfies the
# discrete steady equations whatever the timestep was. So the steady state
# should not depend on the step. Check it on the coarsest grid, run much closer
# to steady than above, with the step halved:

# %%
steady = []
for safety in (0.8, 0.4):
    m = ConvectionModel(nx=RESOLUTIONS[0], nz=RESOLUTIONS[0], Ra=RA)
    while m.rate > 1e-9 and m.step < 50000:
        m.timestep(safety=safety)
    assert m.rate <= 1e-9
    steady.append((m.nusselt(), m.v_rms()))
    print(f"timestep at {safety} of the limit: {m.step:5d} steps, "
          f"Nu = {m.nusselt():.9f}, v_rms = {m.v_rms():.8f}")
assert np.allclose(steady[0], steady[1], rtol=1e-8)

# %% [markdown]
# Twice as many steps, the same answer to nine digits. Whatever error the
# runs above carry is the grid's, and none of it the timestep's.
#
# ## 3. The steady state
#
# One cell, hot material rising on one side and cold sinking on the other, with
# thin thermal boundary layers top and bottom.

# %%
m = runs[RESOLUTIONS[-1]]
fig = plotting.field_panel(
    m.T, m.x, m.z, kind="temperature",
    label="temperature", unit="non-dimensional",
    contours=0.1,
    vx=m.vxc, vz=m.vzc, every=4,
    stamp=f"Nu = {m.nusselt():.3f}",
    xlabel="x", ylabel="depth", width_cm=12.0,
)
fig.show()

# %% [markdown]
# ## 4. Diagnostics
#
# Scalar time series go in matplotlib, per the policy set in T00.
#
# The **Nusselt number** is the heat flux through the surface divided by what
# conduction alone would deliver. Nu = 1 means no convection; Nu ≈ 4.9 means
# convection is moving nearly five times as much heat as conduction would. The
# flux is taken as the scheme takes it, from the wall temperature and the first
# cell centre, because that is the heat that actually leaves the box.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for n, mm in runs.items():
    h = np.array(mm.history)
    ax[0].plot(h[:, 0], h[:, 1], label=f"n = {n}")
    ax[1].plot(h[:, 0], h[:, 2], label=f"n = {n}")
ax[0].axhline(PUBLISHED["Nu"], color="k", ls="--", lw=1, label="Blankenbach")
ax[1].axhline(PUBLISHED["v_rms"], color="k", ls="--", lw=1, label="Blankenbach")
ax[0].set(xlabel="time", ylabel="Nu")
ax[1].set(xlabel="time", ylabel=r"$v_{rms}$")
for a in ax:
    a.legend(fontsize=8, frameon=False)
    a.grid(alpha=0.3)
plotting.letter(ax, ["Nusselt number", "RMS velocity"])
plotting.finish(fig)

# %% [markdown]
# Both diagnostics overshoot as the first plume crosses the box, ring a few
# times, and settle on values that climb towards the dashed benchmark as the
# grid is refined.
#
# ## 5. Comparing with the benchmark
#
# No resolution reproduces the published numbers. The question is whether the
# differences behave like discretisation error.

# %%
QUANTITIES = (("Nu", lambda mm: mm.nusselt(), PUBLISHED["Nu"]),
              ("v_rms", lambda mm: mm.v_rms(), PUBLISHED["v_rms"]))
values = {name: np.array([get(runs[n]) for n in RESOLUTIONS]) for name, get, _ in QUANTITIES}

print(f"{'n':>5} {'Nu':>9} {'error':>8} {'v_rms':>9} {'error':>8}")
for k, n in enumerate(RESOLUTIONS):
    print(f"{n:5d} " + " ".join(
        f"{values[name][k]:9.4f} {100 * (values[name][k] / published - 1):+7.2f}%"
        for name, _, published in QUANTITIES))

# Three grids, each twice as fine: if the error is C h^p, the two differences
# between successive grids are in the ratio 2^p.
order = {name: np.log2((v[1] - v[0]) / (v[2] - v[1])) for name, v in values.items()}
print("\nobserved order of convergence: "
      + ", ".join(f"{name} {p:.2f}" for name, p in order.items()))
assert all(1.8 < p < 2.2 for p in order.values())

# %% [markdown]
# The errors are a few percent on the coarsest grid and fall by a factor of
# four each time the grid spacing is halved. **The scheme is second order**,
# as centred differences on a uniform grid should be, and that is measured
# here on three grids, not assumed.
#
# An error with a known order can be removed. If
# $f(h) \approx f_{\text{exact}} + Ch^2$, two grids are enough to eliminate $C$:
#
# $$f_{\text{exact}} \approx f(h/2) + \frac{f(h/2) - f(h)}{3}$$
#
# This is **Richardson extrapolation** (Richardson, 1911), and it is the single
# most useful thing in this notebook.

# %%
print(f"{'':>8} {'n = ' + str(RESOLUTIONS[-2]):>10} {'n = ' + str(RESOLUTIONS[-1]):>10} "
      f"{'extrapolated':>13} {'published':>11} {'error':>10}")
for name, _, published in QUANTITIES:
    coarse, fine = values[name][-2:]
    extrapolated = fine + (fine - coarse) / 3.0
    print(f"{name:>8} {coarse:10.4f} {fine:10.4f} {extrapolated:13.5f} "
          f"{published:11.5f} {100 * (extrapolated / published - 1):+9.4f}%")
    assert abs(extrapolated / published - 1) < 2e-4

# %% [markdown]
# The finest run alone is within 0.2% of the benchmark. Extrapolated with the
# run before it, both numbers land within a few parts in a million of the
# published best estimates. **The under-resolved runs were not wrong. They
# were converging, and regularly enough to extrapolate through.**
#
# That is the lesson to take out of Part 1. A single model run at a single
# resolution says very little. Runs at three resolutions give the order, and
# with the order an estimate of the answer and of how far each run is from it.
# A published geodynamic result that reports no resolution test should be
# read with that in mind.

# %% [markdown]
# ## 6. The thermal boundary layer
#
# Where does the resolution go? Into the top and bottom boundary layers, across
# which nearly all of the temperature difference falls. All the heat crosses
# them by conduction, so each is about $1/(2\,\mathrm{Nu})$ thick: a tenth of
# the box at this Rayleigh number, and thinner as $\mathrm{Ra}^{-1/3}$ above
# it (Turcotte & Schubert, 2014).

# %%
fig, ax = plt.subplots(figsize=(5, 4))
for n, mm in runs.items():
    ax.plot(np.r_[0.0, mm.T.mean(axis=1), 1.0], np.r_[0.0, mm.z, 1.0],
            marker="o", ms=3, lw=1, label=f"n = {n}")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="pure conduction")
ax.invert_yaxis()
ax.set(xlabel="horizontally averaged temperature", ylabel="depth")
ax.legend(fontsize=9, frameon=False)
ax.grid(alpha=0.3)
plotting.finish(fig)

delta = 1.0 / (2 * m.nusselt())
print(f"boundary-layer thickness, 1/(2 Nu) = {delta:.3f}")
for n in RESOLUTIONS:
    print(f"  n = {n:3d}: {delta * n:.1f} cells across it")

# %% [markdown]
# The interior is nearly isothermal, close to the mean of the two walls, and
# the coarsest grid has fewer than two cells in each boundary layer, which is
# why it is the least accurate of the three.
#
# ## Extend this
#
# * Raise `RA` to 1e5, which is case 1b of the benchmark. The boundary layers are about
#   half as thick. What does that do to the error on each grid, and does the
#   extrapolation still land?
# * `stable_timestep` takes the shorter of two limits. On the 32-cell grid
#   that is the conductive one, on the 16-cell grid the advective one (print
#   `0.25 * dx**2` and `2 / v**2` to see). Start from each steady state and
#   call `m.timestep(safety=1.2)` a few hundred times. Which run blows up, and
#   what does that say about how sharp each limit is?
# * Pass `viscosity=lambda T: np.exp(-np.log(10) * T)` to `ConvectionModel`
#   on a 24-cell grid: a viscosity that falls tenfold from the cold top to the
#   hot base. (Allow a few minutes, because the Stokes matrix is now rebuilt at
#   every step.) The two boundary layers are no longer alike. Are
#   `m.nusselt("top")` and `m.nusselt("bottom")` still equal at steady state,
#   and why must they be?
# * Widen the box with `aspect=2` and start from noise with `seed=0`. How many
#   cells form? Linear stability theory prefers cells $\sqrt{2}$ wide
#   (Turcotte & Schubert, 2014). Which of the widths that fit the box is
#   closest?
#
# **Next — Part 2.** Everything so far ran on NumPy alone. From T07 the suite
# switches to [G-ADOPT](https://gadopt.org), a finite-element code built on
# Firedrake, for what a few hundred lines of NumPy cannot do: parallel solvers,
# visco-plastic rheology, a free surface, and a cylindrical annulus driven by
# plate motions. The plotting layer does not change: the same `field_panel`
# draws finite-element output once it has been sampled onto a regular grid.
#
# ## References
#
# Blankenbach, B., Busse, F., Christensen, U., Cserepes, L., Gunkel, D.,
# Hansen, U., Harder, H., Jarvis, G., Koch, M., Marquart, G., Moore, D., Olson,
# P., Schmeling, H., & Schnaubelt, T. (1989). A benchmark comparison for mantle
# convection codes. *Geophysical Journal International*, 98(1), 23–38.
# https://doi.org/10.1111/j.1365-246X.1989.tb05511.x
#
# Hindmarsh, A. C., Gresho, P. M., & Griffiths, D. F. (1984). The stability of
# explicit Euler time-integration for certain finite difference approximations
# of the multi-dimensional advection–diffusion equation. *International Journal
# for Numerical Methods in Fluids*, 4(9), 853–897.
# https://doi.org/10.1002/fld.1650040905
#
# Richardson, L. F. (1911). The approximate arithmetical solution by finite
# differences of physical problems involving differential equations, with an
# application to the stresses in a masonry dam. *Philosophical Transactions of
# the Royal Society A*, 210, 307–357. https://doi.org/10.1098/rsta.1911.0009
#
# Turcotte, D. L., & Schubert, G. (2014). *Geodynamics* (3rd ed.). Cambridge
# University Press. https://doi.org/10.1017/CBO9780511843877
