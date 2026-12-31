# %% [markdown]
# # T05 — Markers, a falling block, and why averaging matters
#
# **Part 1, the numerical ladder.**
#
# Rock does not diffuse. A basalt dyke intruding granite stays a dyke; a subducting
# slab keeps its identity for hundreds of millions of years. But the schemes of
# T03 either smeared a sharp front or set it ringing within one trip round the
# domain.
#
# The cure is to carry material on **Lagrangian markers**: particles that move
# with the flow and remember what they are made of. This is the marker-in-cell
# method (Harlow & Welch, 1965), and in the form given to it by Gerya & Yuen
# (2003) it is what a large part of lithosphere-scale modelling runs on.
#
# The cycle each timestep:
#
# 1. interpolate marker properties **onto the grid** (density, viscosity);
# 2. solve Stokes on the grid;
# 3. interpolate grid velocity **back onto the markers**;
# 4. advect the markers.
#
# Steps 1 and 3 are where accuracy is won or lost, and step 1 hides a decision
# that changes the answer by nearly a factor of two at the resolution used here.
#
# ## Learning objectives
#
# 1. Build a marker swarm and project its properties onto a grid.
# 2. Run a falling-block experiment, a standard first test of a Stokes code
#    with markers.
# 3. Show that a very stiff block moves as a **rigid body**, in its velocity
#    field and in where its markers end up.
# 4. Measure how much the choice of **viscosity average** changes the answer,
#    and find by refining the grid which choice is closest.
#
# ## Prerequisites and runtime
#
# * T04 (Stokes). Familiarity with interpolation.
# * Runs in
#   [the conda environment](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-conda-environment): NumPy, SciPy and pyGMT.
# * **Runtime: about 15 seconds.**

# %%
# === USER CONFIGURATION ===
LX = LZ = 500e3            # box, metres
N = 48                     # grid cells per side
PER_CELL = 4               # markers per cell per direction (so 16 per cell)
ETA_MANTLE = 1e21          # Pa s
ETA_BLOCK = 1e27           # Pa s  -> a contrast of 10^6
RHO_MANTLE = 3200.0        # kg/m3
RHO_BLOCK = 3300.0
N_STEPS = 12               # advection steps
CFL = 0.5
RESOLUTIONS = (16, 24, 32, 48, 64, 96, 128)    # for section 3; the last is twice an earlier one

# %%
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import pygmt

sys.path.insert(0, "..")
from geodynkit import plotting
from geodynkit.markers import MarkerSet, markers_to_grid
from geodynkit.stokes import StokesGrid, solve_stokes, velocity_to_centres

CM_YR = 365.25 * 24 * 3600 * 100     # m/s -> cm/yr
MYR = 1e6 * 365.25 * 24 * 3600
AVERAGES = ("arithmetic", "geometric", "harmonic")


def in_block(x, z):
    """The block: a quarter of the box wide and high, centred a quarter of the way down."""
    return (np.abs(x - LX / 2) < LX / 8) & (np.abs(z - LZ / 4) < LZ / 8)


def new_swarm(n):
    swarm = MarkerSet.regular(LX, LZ, n, n, per_cell=PER_CELL, seed=1)
    return swarm.set_phase_where(in_block(swarm.x, swarm.z), 1)


# %% [markdown]
# ## 1. A marker swarm
#
# Markers are laid out regularly, a fixed number to each cell, and then
# **jittered**, so that the regular lattice does not line up with the regular
# grid.

# %%
grid = StokesGrid(N, N, LX, LZ)
swarm = new_swarm(N)

print(f"{len(swarm):,} markers ({PER_CELL**2} per cell)")
print(f"{(swarm.phase == 1).sum():,} in the block ({100 * (swarm.phase == 1).mean():.1f}%)")

# %% [markdown]
# ## 2. Projecting markers onto the grid
#
# The Stokes solver needs density and viscosity **on the grid**, so the marker
# values have to be combined cell by cell. For density the arithmetic mean is
# the right one: mass is additive.
#
# For **viscosity** there is no single right one, and with a contrast of six
# decades the choice matters. Two materials side by side and stretched
# together share a strain rate, the stiff one carries the stress, and the
# pair behaves with the *arithmetic* mean of their viscosities. Two materials
# stacked and sheared share a stress, the weak one takes the strain, and the
# pair behaves with the *harmonic* mean. A cell that straddles an interface
# can be in either state, depending on how the flow meets the interface
# (Schmeling et al., 2008). The *geometric* mean, the mean of $\log\eta$, lies
# between the two.
#
# First, a check that any implementation must pass: **with a single material
# all three means are the same.**

# %%
uniform = np.full(len(swarm), ETA_MANTLE)
same = [markers_to_grid(swarm.x, swarm.z, uniform, grid.xc, grid.zc, average=a)
        for a in AVERAGES]
discrepancy = max(np.abs(s / same[0] - 1).max() for s in same[1:])
print(f"one material: the three means differ by at most {discrepancy:.0e} of the viscosity")
assert discrepancy < 1e-12

# %% [markdown]
# Now the block, with the contrast switched on.

# %%
def sinking(n, average):
    """Solve for the block at n x n cells; fields and three numbers in cm/yr."""
    g, s = StokesGrid(n, n, LX, LZ), new_swarm(n)
    rho = markers_to_grid(s.x, s.z, s.property_map([RHO_MANTLE, RHO_BLOCK]), g.xc, g.zc)
    eta = markers_to_grid(s.x, s.z, s.property_map([ETA_MANTLE, ETA_BLOCK]), g.xc, g.zc,
                          average=average)
    vx, vz, p = solve_stokes(g, eta, rho, gz=9.81, bc="free-slip")
    vxc, vzc = velocity_to_centres(g, vx, vz)
    inside = vzc[in_block(*np.meshgrid(g.xc, g.zc))]
    return dict(eta=eta, sink=inside.mean() * CM_YR, fastest=np.hypot(vxc, vzc).max() * CM_YR,
                spread=inside.std() / inside.mean())


at_n = {a: sinking(N, a) for a in AVERAGES}
print(f"{'mean':>11} {'block sinks at':>15} {'fastest flow':>13} {'spread inside':>14}")
print(f"{'':>11} {'cm/yr':>15} {'cm/yr':>13} {'the block':>14}")
for a, r in at_n.items():
    print(f"{a:>11} {r['sink']:15.3f} {r['fastest']:13.3f} {r['spread']:14.4f}")

speeds = [at_n[a]["sink"] for a in AVERAGES]
assert 0 < speeds[0] < speeds[1] < speeds[2]
assert all(r["fastest"] < 3 * r["sink"] and r["spread"] < 0.05 for r in at_n.values())

# %% [markdown]
# Three things to read off that table.
#
# **The block sinks** (positive $v_z$, because $z$ is depth).
#
# **It moves as one body.** The sinking speed varies by 2% or less across the
# block's cells (last column). A block $10^6$ times stiffer than its
# surroundings should move rigidly, and it does. The fastest flow in the box
# is mantle running in under the lid to fill the space the block leaves, at
# between one and two times the block's speed. A flow tens of times faster
# than the block would be a spike at the interface, and a fault.
#
# **The three means disagree, by a factor of 1.7 between the slowest and the
# fastest.** The order is the one Schmeling et al. (2008) report for a
# subducting slab: slowest with the arithmetic mean, fastest with the
# harmonic, the geometric between. That is a modelling choice with the weight
# of a material parameter, and the table cannot say which is right.
#
# ## 3. Which mean is closest?
#
# The three differ only in the cells the block's edge passes through, and
# those cells shrink with the grid. So refine, and see where the three go.

# %%
t0 = time.time()
study = {a: np.array([sinking(n, a)["sink"] for n in RESOLUTIONS]) for a in AVERAGES}

# the error falls roughly in proportion to the cell size, so two solutions a
# factor of two apart point at the limit (Richardson, 1911)
fine = RESOLUTIONS[-1]
coarse = RESOLUTIONS.index(fine // 2)
limits = {a: 2 * study[a][-1] - study[a][coarse] for a in AVERAGES}
limit = np.mean(list(limits.values()))

print(f"{'cells':>6} " + " ".join(f"{a:>11}" for a in AVERAGES) + "    (block sinks at, cm/yr)")
for k, n in enumerate(RESOLUTIONS):
    print(f"{n:6d} " + " ".join(f"{study[a][k]:11.3f}" for a in AVERAGES))
print(f"{'limit':>6} " + " ".join(f"{limits[a]:11.3f}" for a in AVERAGES)
      + f"    (extrapolated from {fine // 2} and {fine} cells)")
print(f"\nat {N} cells, relative to the mean limit of {limit:.3f} cm/yr: "
      + ", ".join(f"{a} {100 * (study[a][RESOLUTIONS.index(N)] / limit - 1):+.0f}%"
                  for a in AVERAGES))
print(f"({time.time() - t0:.0f} s)")

assert max(limits.values()) / min(limits.values()) < 1.02, "the three do not share a limit"
errors = {a: np.abs(study[a] / limit - 1) for a in AVERAGES}
assert np.all(errors["harmonic"] < errors["geometric"])
assert np.all(errors["geometric"] < errors["arithmetic"])

# %%
row = N // 4                                   # a row of cells through the block
edge = 5 * LX / 8                              # the block's right-hand side
near = np.abs(grid.xc - edge) < 3.6 * grid.dx

fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.6))
ax[0].step([grid.xc[near][0] / 1e3, edge / 1e3, grid.xc[near][-1] / 1e3],
           np.log10([ETA_BLOCK, ETA_MANTLE, ETA_MANTLE]), "k--", lw=1, where="post",
           label="the markers")
for a, colour, marker in zip(AVERAGES, ("C3", "C2", "C0"), "osD"):
    ax[0].plot(grid.xc[near] / 1e3, np.log10(at_n[a]["eta"][row, near]), marker=marker,
               color=colour, lw=1)
    ax[1].semilogx(RESOLUTIONS, study[a], marker=marker, color=colour, lw=1.2,
                   label=f"{a} mean")
ax[0].set(xlabel="x (km)", ylabel=r"$\log_{10}$ viscosity (Pa s)")
ax[0].legend(frameon=False, loc="lower left")                  # the colours are those of panel b
ax[1].axhline(limit, color="k", ls=":", lw=1.2, label="extrapolated limit")
ax[1].set(xlabel="cells per side", ylabel="block sinks at (cm/yr)")
ax[1].set_xticks(RESOLUTIONS, [str(n) for n in RESOLUTIONS])
ax[1].minorticks_off()
ax[1].legend(frameon=False, loc="lower right")
for a_ in ax:
    a_.grid(alpha=0.3)
plotting.letter(ax, [f"viscosity across the block's edge, {N} cells",
                     "sinking speed against resolution"])
plotting.finish(fig)

# %% [markdown]
# Panel **b** is the answer. The three means approach one speed from two
# sides, the arithmetic and geometric from below and the harmonic from above,
# and extrapolated separately they agree on it to within one percent. Three
# different discretisations converging on one number is as good a reference as
# this problem offers, since it has no analytic solution.
#
# Measured against that limit, **the harmonic mean is the closest at every
# resolution**. At 48 cells it is 8% fast, where the geometric mean is 19%
# slow and the arithmetic mean 38% slow. At 16 cells the arithmetic mean does
# not sink the block at all.
#
# Panel **a** shows why. The dashed step is what the markers say: block up to
# the edge, mantle beyond it. A cell centre within one cell of the edge
# receives markers of both kinds. The arithmetic mean of a little block and a
# lot of mantle is within a factor of ten of the block's viscosity, so the
# stiff body grows by a cell on every side. The harmonic mean of a little
# mantle and a lot of block is within a factor of ten of the mantle's, so the
# stiff body shrinks by a cell. A larger rigid body of the same weight sinks
# more slowly, a smaller one faster, and each error fades as the cell does. At 16 cells the arithmetic block reaches
# to within one cell of the lid and seizes against it.
#
# The cell is not the only place where a mean is taken. The solver needs the
# shear viscosity at cell corners and, unless it is given one, takes the
# arithmetic mean of the four cells around each corner, whatever was used at
# the centres. Deubelbeiss & Kaus (2008) compared such choices against
# analytic solutions and found differences in accuracy of up to an order of
# magnitude, with a harmonic mean from markers to centres and a second one
# from centres to corners the most accurate in their tests. "Extend this"
# returns to it.
#
# ## 4. Advecting the block
#
# Now the full cycle, with the harmonic mean.

# %%
swarm = new_swarm(N)
start_x, start_z = swarm.x.copy(), swarm.z.copy()
block = swarm.phase == 1

t0 = time.time()
model_time, expected = 0.0, 0.0

for step in range(N_STEPS + 1):
    rho = markers_to_grid(swarm.x, swarm.z,
                          swarm.property_map([RHO_MANTLE, RHO_BLOCK]),
                          grid.xc, grid.zc, average="arithmetic")
    eta = markers_to_grid(swarm.x, swarm.z,
                          swarm.property_map([ETA_MANTLE, ETA_BLOCK]),
                          grid.xc, grid.zc, average="harmonic")
    vx, vz, p = solve_stokes(grid, eta, rho, gz=9.81, bc="free-slip")
    vxc, vzc = velocity_to_centres(grid, vx, vz)
    if step == N_STEPS:
        break                                   # fields for the figures; no further move

    vmax = max(np.abs(vxc).max(), np.abs(vzc).max())
    dt = CFL * min(grid.dx, grid.dz) / vmax
    expected += dt * vzc[rho > 0.5 * (RHO_MANTLE + RHO_BLOCK)].mean()
    swarm.advect(vxc, vzc, grid.xc, grid.zc, dt, LX, LZ, order=2)
    model_time += dt

down = (swarm.z - start_z)[block] / 1e3
sideways = np.abs(swarm.x - start_x)[block] / 1e3
# how far inside the block's surface each of its markers started
inside = np.minimum(LX / 8 - np.abs(start_x - LX / 2), LZ / 8 - np.abs(start_z - LZ / 4))[block]
core = inside > grid.dx

print(f"{N_STEPS} steps in {time.time() - t0:.1f} s, {model_time / MYR:.1f} Myr of model time")
print(f"sinking speed x time: {expected / 1e3:.1f} km\n")
print(f"{'markers of the block':>24} {'number':>7} {'moved down':>11} {'spread':>7} {'sideways, at most':>18}")
print(f"{'':>24} {'':>7} {'km':>11} {'km':>7} {'km':>18}")
for name, sel in (("more than a cell inside", core), ("in its outermost cell", ~core)):
    print(f"{name:>24} {sel.sum():7,d} {down[sel].mean():11.1f} {down[sel].std():7.2f} "
          f"{sideways[sel].max():18.1f}")

assert abs(down[core].mean() / (expected / 1e3) - 1) < 0.02
assert down[core].std() < 0.01 * down[core].mean()
assert sideways[core].max() < 0.05 * down[core].mean()

# %% [markdown]
# Everything more than one cell inside the block has gone down by the distance
# the sinking speed predicts, and in one piece: the distances agree among
# those markers to a tenth of a percent, and none has moved sideways by more
# than a kilometre. This is the check of rigid motion in the objectives, made
# on the markers themselves and not on the velocity field.
#
# The outermost cell has not kept up. That is the harmonic mean again. It
# leaves the block's edge cells within a factor of ten of the mantle's
# viscosity (panel **a** above), and their markers go with the flow along the
# block's faces. So the mean that gets the speed most nearly right lets the
# block shed its skin, and the arithmetic mean, which holds every marker of
# the block in place ("Extend this"), gets the speed 38% wrong. Both errors
# are one cell thick, and both shrink with the grid.
#
# ## 5. The result, in pyGMT
#
# Density carries the block's shape, so we plot that with the flow field over it.

# %%
fig = plotting.field_panel(
    rho, grid.xc / 1e3, grid.zc / 1e3,
    kind="density", label="density", unit="kg m@+-3@+",
    vx=vxc, vz=vzc, every=3,
    stamp=f"{model_time / MYR:.1f} Myr",
    width_cm=12.0,
)
fig.show()

# %% [markdown]
# The block descends, mantle runs in under the lid to fill the space above
# it, and a return flow rises up both sides. The arrows inside the block are
# all alike.
#
# The markers can also be drawn directly, coloured by what they are made of,
# which is how to see what has become of an interface.

# %%
# Subsample RANDOMLY, not by stride. The swarm is stored in grid order, so
# taking every 6th marker samples the lattice periodically and draws phantom
# vertical stripes that are an artefact of the plot, not of the model.
rng = np.random.default_rng(0)
sub = rng.choice(len(swarm), size=len(swarm) // 6, replace=False)

region, projection = plotting.box_projection(LX / 1e3, LZ / 1e3, 12.0)

fig = pygmt.Figure()
fig.basemap(region=region, projection=projection, frame=plotting.box_frame())
# Two materials, plotted as two explicit layers. Clearer than a categorical
# CPT, and there is no doubt about which colour means what.
for phase, colour, label in ((0, "steelblue", "mantle"), (1, "firebrick", "block")):
    sel = sub[swarm.phase[sub] == phase]
    fig.plot(x=swarm.x[sel] / 1e3, y=swarm.z[sel] / 1e3, style="c0.05c", fill=colour,
             label=f"{label}+S0.2c")
fig.legend(position="JTR+jTR+o0.2c", box="+gwhite+p0.5p")
fig.show()

print(f"plotted {len(sub):,} of {len(swarm):,} markers: "
      f"{(swarm.phase[sub] == 0).sum():,} mantle, {(swarm.phase[sub] == 1).sum():,} block")

# %% [markdown]
# Compare that with the fronts of T03. Nothing has diffused. Where the skin
# of the block has begun to trail from its upper corners it has done so as
# block, because **the interface was never represented on the grid in the
# first place**: a marker is block or it is mantle, and no step of the cycle
# can make it anything between.
#
# ## Extend this
#
# * The corner viscosity. Compute `eta_n = centre_to_corner(eta, "harmonic")`
#   (from `geodynkit.stokes`) and pass it to `solve_stokes`, as Deubelbeiss &
#   Kaus (2008) recommend, and repeat section 3. Is the harmonic mean still the
#   closest? Then project the corner viscosity straight from the markers with
#   `markers_to_grid(..., grid.xn, grid.zn, ...)`.
# * Run section 4 with the arithmetic mean for the viscosity. What becomes of
#   the outermost cell, and of the distance?
# * Drop `ETA_BLOCK` to `1e22` and re-run. At what contrast does the block start
#   to visibly deform as it sinks, and what happens to the gap between the
#   three means?
# * Reduce `PER_CELL` to 2 and then 1. `markers_to_grid` fills empty cells with
#   the swarm mean. How many empty cells appear, and what does it do to the
#   answer?
# * Switch `swarm.advect(..., order=1)` to forward Euler and compare marker paths
#   after 50 steps. Where does the difference show up first?
# * Invert the density contrast so the block is buoyant, like a salt diapir.
#   Add a second, denser layer above it and watch a Rayleigh–Taylor
#   instability grow (van Keken et al., 1997, is the benchmark).
#
# **Next:** T06 couples Stokes to the energy equation and reproduces the
# Blankenbach benchmark, the first time the suite is measured against a
# published number.
#
# ## References
#
# Deubelbeiss, Y., & Kaus, B. J. P. (2008). Comparison of Eulerian and
# Lagrangian numerical techniques for the Stokes equations in the presence of
# strongly varying viscosity. *Physics of the Earth and Planetary Interiors*,
# 171(1–4), 92–111. https://doi.org/10.1016/j.pepi.2008.06.023
#
# Gerya, T. V., & Yuen, D. A. (2003). Characteristics-based marker-in-cell
# method with conservative finite-differences schemes for modeling geological
# flows with strongly variable transport properties. *Physics of the Earth and
# Planetary Interiors*, 140(4), 293–318.
# https://doi.org/10.1016/j.pepi.2003.09.006
#
# Harlow, F. H., & Welch, J. E. (1965). Numerical calculation of time-dependent
# viscous incompressible flow of fluid with free surface. *Physics of Fluids*,
# 8(12), 2182–2189. https://doi.org/10.1063/1.1761178
#
# Richardson, L. F. (1911). The approximate arithmetical solution by finite
# differences of physical problems involving differential equations, with an
# application to the stresses in a masonry dam. *Philosophical Transactions of
# the Royal Society A*, 210, 307–357. https://doi.org/10.1098/rsta.1911.0009
#
# Schmeling, H., Babeyko, A. Y., Enns, A., Faccenna, C., Funiciello, F., Gerya,
# T., Golabek, G. J., Grigull, S., Kaus, B. J. P., Morra, G., Schmalholz, S. M.,
# & van Hunen, J. (2008). A benchmark comparison of spontaneous subduction
# models—Towards a free surface. *Physics of the Earth and Planetary
# Interiors*, 171(1–4), 198–223. https://doi.org/10.1016/j.pepi.2008.06.028
#
# van Keken, P. E., King, S. D., Schmeling, H., Christensen, U. R., Neumeister,
# D., & Doin, M.-P. (1997). A comparison of methods for the modeling of
# thermochemical convection. *Journal of Geophysical Research: Solid Earth*,
# 102(B10), 22477–22495. https://doi.org/10.1029/97JB01353
