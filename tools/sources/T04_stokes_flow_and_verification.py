# %% [markdown]
# # T04 — 2-D Stokes flow, and how to know it is right
#
# **Part 1, the numerical ladder.**
#
# This is the notebook the whole suite turns on. Everything after it (falling
# blocks, thermal convection, rifting) is this solver plus a transport equation.
#
# In the infinite-Prandtl limit that applies to the mantle, inertia is
# negligible and the momentum equation loses its time derivative:
#
# $$\frac{\partial}{\partial x_j}\left(2\eta\,\dot\varepsilon_{ij}\right) - \frac{\partial P}{\partial x_i} + \rho g_i = 0, \qquad \frac{\partial v_i}{\partial x_i} = 0$$
#
# The flow has no memory. It is determined *instantaneously* by the current
# density and viscosity fields, which is why a geodynamic timestep is "solve
# Stokes, then move things".
#
# ## Learning objectives
#
# 1. Explain why the unknowns sit on a **staggered grid** and what goes wrong if they do not.
# 2. Assemble the Stokes system as a sparse matrix and solve it.
# 3. **Verify** it against a manufactured solution, with constant and with
#    variable viscosity, and measure the convergence rate.
# 4. Recognise what a badly scaled matrix returns, and check a solution against
#    what it was required to satisfy.
#
# ## Prerequisites and runtime
#
# * T00–T03. Some linear algebra.
# * Runs in
#   [the conda environment](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-conda-environment): NumPy, SciPy and pyGMT.
# * **Runtime: about 10 seconds.**

# %%
# === USER CONFIGURATION ===
RESOLUTIONS = (16, 24, 32, 48, 64)    # cells down the box, for the convergence study
DEMO_N = 64                            # resolution for the single solves
CONTRAST = 1e3                         # viscosity rise across, and down, the second test's box

# %%
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import plotting
from geodynkit.stokes import (
    StokesGrid,
    manufactured_solution,
    solve_stokes,
    velocity_to_centres,
)

CM_YR = 365.25 * 24 * 3600 * 100       # m/s to cm/yr

# %% [markdown]
# ## 1. The staggered grid
#
# The obvious thing to do is put velocity and pressure at the same points. That
# arrangement admits a **checkerboard pressure mode**: a pressure field
# alternating from cell to cell, which the centred difference across a point
# cannot see, because it compares the two neighbours and skips the point itself
# (Patankar, 1980). A pressure the momentum equation cannot see is free to take
# any amplitude.

# %%
i, j = np.indices((6, 6))
checkerboard = (-1.0) ** (i + j)
same_points = (checkerboard[:, 2:] - checkerboard[:, :-2]) / 2    # centred, across a point
staggered = checkerboard[:, 1:] - checkerboard[:, :-1]            # between neighbours
print(f"pressure gradient of a checkerboard, all unknowns at the same points: "
      f"{np.abs(same_points).max():.0f}")
print(f"the same on a staggered grid:                                         "
      f"{np.abs(staggered).max():.0f}")
assert np.abs(same_points).max() == 0 and np.abs(staggered).min() == 2

# %% [markdown]
# The cure is to stagger (Harlow & Welch, 1965): pressure at cell centres, the
# two velocity components on the two sets of faces, so that every pressure
# gradient is a difference between neighbours.
#
# ```
#       vz(i,j)          vz at horizontal faces, shape (nz+1, nx)
#     +----|----+
#     |         |
#  -- vx   P    vx --    vx at vertical faces, shape (nz, nx+1)
#     |         |        P  at cell centres,    shape (nz, nx)
#     +----|----+
# ```
#
# Viscosity has to live in two places, because the two terms of the deviatoric
# stress tensor are evaluated at different points: **normal** viscosity at cell
# centres, **shear** viscosity at corners (Gerya & Yuen, 2003).

# %%
grid = StokesGrid(nx=DEMO_N, nz=DEMO_N, lx=1.0, lz=1.0)
print(grid)
print(f"  vx  {grid.n_vx:6d} unknowns")
print(f"  vz  {grid.n_vz:6d} unknowns")
print(f"  P   {grid.n_p:6d} unknowns")

# %% [markdown]
# ## 2. Verification with a manufactured solution
#
# The method of manufactured solutions is the standard way to test a PDE solver
# (Roache, 2002). Rather than looking for a problem whose answer is known, you
# **choose** the answer and work out what forcing produces it.
#
# Take a stream function $\psi = \sin(\pi x/L_x)\sin(\pi z/L_z)$ and set
#
# $$v_x = \frac{\partial \psi}{\partial z}, \qquad v_z = -\frac{\partial \psi}{\partial x}$$
#
# which is divergence-free by construction. Pick a pressure. Substitute into the
# momentum equation, and whatever is left over is the body force that makes
# this flow the solution.
#
# This stream function satisfies **free-slip and impermeable conditions on all
# four walls**, so it tests the solver with the boundary conditions the later
# notebooks use.

# %%
exact = manufactured_solution(grid)
t0 = time.time()
vx, vz, p = solve_stokes(grid, exact["eta_c"], np.zeros((DEMO_N, DEMO_N)), gz=0.0,
                         fx_c=exact["fx"], fz_c=exact["fz"], bc="free-slip")
print(f"solved {grid.ndof} unknowns in {time.time() - t0:.2f} s")
print(f"max |vx - exact| = {np.abs(vx - exact['vx']).max():.1e}  "
      f"(the largest vx is {np.abs(exact['vx']).max():.2f})")

# %% [markdown]
# One error is not a verification. **Refine and measure the rate.** A
# second-order method cuts the error by four each time the grid spacing halves.
#
# And one problem is not enough either. With a constant viscosity every term of
# the momentum equation that contains a viscosity gradient is zero, and in a
# square box this flow has no shear strain rate at all, so half of the stencil
# goes untested. The study below therefore runs a second problem beside the
# first: a box twice as wide as it is deep, with cells twice as wide as deep,
# in which the viscosity rises a thousandfold from left to right and another
# thousandfold from top to bottom.

# %%
PROBLEMS = {
    "constant viscosity, square box": dict(lx=1.0, contrast=1.0),
    f"viscosity x{CONTRAST:g} each way, wide box": dict(lx=2.0, contrast=CONTRAST),
}


def errors(n, lx, contrast):
    """Relative RMS errors (velocity, pressure) of one solve at n x n cells."""
    g = StokesGrid(n, n, lx, 1.0)
    ex = manufactured_solution(g, contrast_x=contrast, contrast_z=contrast)
    ux, uz, pp = solve_stokes(g, ex["eta_c"], np.zeros((n, n)), gz=0.0, eta_n=ex["eta_n"],
                              fx_c=ex["fx"], fz_c=ex["fz"], bc="free-slip")
    ev = np.sqrt(np.mean((ux - ex["vx"]) ** 2) + np.mean((uz - ex["vz"]) ** 2))
    ev /= np.sqrt(np.mean(ex["vx"] ** 2) + np.mean(ex["vz"] ** 2))
    # the solver fixes the pressure in one cell, so compare with both means removed
    dp, p0 = pp - pp.mean(), ex["p"] - ex["p"].mean()
    return ev, np.sqrt(np.mean((dp - p0) ** 2) / np.mean(p0 ** 2))


study = {}
for name, problem in PROBLEMS.items():
    study[name] = np.array([errors(n, **problem) for n in RESOLUTIONS])
    print(f"{name}\n{'n':>5} {'error v':>10} {'error P':>10} {'rate v':>7} {'rate P':>7}")
    for k, n in enumerate(RESOLUTIONS):
        rates = (np.log(study[name][k - 1] / study[name][k]) / np.log(n / RESOLUTIONS[k - 1])
                 if k else (np.nan, np.nan))
        print(f"{n:5d} {study[name][k, 0]:10.2e} {study[name][k, 1]:10.2e} "
              f"{rates[0]:7.2f} {rates[1]:7.2f}")
        assert k == 0 or min(rates) > 1.9, f"{name}: order {min(rates):.2f} at n = {n}"

# %%
ns = np.array(RESOLUTIONS, float)
fig, ax = plt.subplots(figsize=(6.2, 4.8))
for (name, e), colour in zip(study.items(), ("C0", "C3")):
    ax.loglog(ns, e[:, 0], "o-", color=colour, label=f"velocity, {name}")
    ax.loglog(ns, e[:, 1], "s--", color=colour, label=f"pressure, {name}")
anchor = 0.5 * min(e[0].min() for e in study.values())
ax.loglog(ns, anchor * (ns / ns[0]) ** -2.0, "k:", lw=1.2, label="slope $-2$")
ax.set(xlabel="cells down the box", ylabel="relative RMS error")
ax.set_xticks(ns, [f"{n:g}" for n in ns])
ax.minorticks_off()
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
plotting.finish(fig)

# %% [markdown]
# All four curves run parallel to the dotted reference slope. **The solver is
# second order in velocity and in pressure**, with a constant viscosity and
# with one that varies by six orders of magnitude between opposite corners of
# the box. The errors are larger in the second problem, as they should be for
# a harder one, and they fall at the same rate.
#
# ## 3. A solve that returns numbers is not a solve that worked
#
# In SI units the matrix of a lithospheric problem holds viscous coefficients
# of order $\eta/h^2 \approx 10^{13}$ beside pressure-gradient and continuity
# coefficients of order $1/h \approx 10^{-4}$, and rows that pin a wall
# velocity or the reference pressure, which hold a 1. Gaussian elimination
# keeps its rounding errors small compared with the *largest* entries of the
# matrix, not compared with each row (Higham, 2002). In double precision that
# is sixteen digits below the largest entry, so here anything under about
# $10^{-3}$ is noise, and the continuity equation is under it. The matrix has
# to be balanced before it is factorised, and there is more than one way to do
# that.
#
# The test problem is a box of uniform rock under gravity. Nothing in it can
# move: the exact answer is **no flow at all**, with a pressure that carries
# the weight of the rock. `solve_stokes` takes a `scaling` argument for this
# demonstration only. `"rows"`, its default, divides every row by that row's
# largest entry. `"type"` divides every momentum row by $\eta/h^2$ and every
# continuity row by $1/h$, which reads like the same thing. `"none"` solves the
# coefficients as assembled.

# %%
n = 48
g = StokesGrid(n, n, 500e3, 500e3)
RHO, ETA, G = 3300.0, 1e21, 9.81
at_rest = {}
print(f"{'scaling':>8} {'fastest flow':>14} {'through the walls':>19} {'divergence':>12}")
print(f"{'':>8} {'cm/yr':>14} {'cm/yr':>19} {'1/yr':>12}")
for scaling in ("rows", "type", "none"):
    ux, uz, pp = solve_stokes(g, np.full((n, n), ETA), np.full((n, n), RHO), gz=G,
                              scaling=scaling)
    walls = max(np.abs(ux[:, [0, -1]]).max(), np.abs(uz[[0, -1], :]).max())
    div = np.abs((ux[:, 1:] - ux[:, :-1]) / g.dx + (uz[1:] - uz[:-1]) / g.dz).max()
    at_rest[scaling] = max(np.abs(ux).max(), np.abs(uz).max()) * CM_YR
    print(f"{scaling:>8} {at_rest[scaling]:14.1e} {walls * CM_YR:19.1e} "
          f"{div * CM_YR / 100:12.1e}")
    if scaling == "rows":
        p_rest = pp

assert at_rest["rows"] < 1e-10, "the balanced solve should leave the box at rest"
assert at_rest["type"] > 1e-4 and at_rest["none"] > 1.0, "the unbalanced solves should not"

# %% [markdown]
# None of the three raised an error or a warning.
#
# With **no scaling** the continuity rows are below the rounding, the flow is
# not incompressible (last column), and the velocities are absurd. Nobody
# would be fooled.
#
# Scaling **by type of equation** is the dangerous one. It brings the momentum
# and continuity rows to order one, and it divides the pinned rows along with
# them: the 1 that pins a wall velocity becomes $10^{-13}$, and the 1 that pins
# the pressure becomes $10^{4}$. The largest entry is now $10^{4}$, the
# rounding $10^{-12}$, and the rows that say "nothing crosses this wall" are
# below it. The table shows the result: rock flows **through the impermeable
# walls**, at velocities of geological size, the size a real flow in this box
# would have. (The figure itself is amplified round-off. It changes with the
# grid and from one machine to the next.)
#
# Scaling **each row by its own largest entry** treats every row alike,
# whatever it is, and leaves the box at rest to round-off.
#
# The lesson reaches further than this solver. The size of the answer could
# not tell the second row from a real flow, and a picture of it would not have
# either. What did was checking the solution against the conditions it was
# asked to satisfy: the wall velocities and the divergence, both of which
# should be zero and are printed above. The pressure can be checked the same
# way, since at rest it must carry the weight of the rock above it:

# %%
drop = p_rest[-1].mean() - p_rest[0].mean()
weight = RHO * G * (g.zc[-1] - g.zc[0])
print(f"pressure, bottom row of cells minus top row: {drop / 1e9:.6f} GPa")
print(f"weight of the rock between their centres:    {weight / 1e9:.6f} GPa")
assert abs(drop / weight - 1) < 1e-9

# %% [markdown]
# ## 4. Looking at the solution
#
# Now plot the manufactured flow of the second problem, as the solver returned
# it, with the T00 idioms. This is a unit of model space rather than a depth
# section, so the vertical axis increases upwards.

# %%
wide = StokesGrid(2 * DEMO_N, DEMO_N, 2.0, 1.0)
ex = manufactured_solution(wide, contrast_x=CONTRAST, contrast_z=CONTRAST)
vx, vz, p = solve_stokes(wide, ex["eta_c"], np.zeros((DEMO_N, 2 * DEMO_N)), gz=0.0,
                         eta_n=ex["eta_n"], fx_c=ex["fx"], fz_c=ex["fz"])
vxc, vzc = velocity_to_centres(wide, vx, vz)

fig = plotting.field_panel(
    np.hypot(vxc, vzc), wide.xc, wide.zc,
    kind="velocity", label="speed", unit="non-dimensional",
    vx=vxc, vz=vzc, every=8,
    xlabel="x", ylabel="z", depth_down=False, width_cm=14.0,
)
fig.show()

# %% [markdown]
# One cell fills the box, fastest along the walls and still at its centre and
# in its corners. The velocity is the one that was prescribed; what the solver
# had to find, with a viscosity a million times larger in one corner than in
# the opposite one, is that this flow and this forcing belong together.
#
# ## Extend this
#
# * Time the solve as a function of `n`. A direct sparse solve in 2-D costs
#   roughly $\mathcal{O}(n^3)$ operations with a good ordering of the unknowns
#   (George, 1973). At what resolution does that become the bottleneck, and
#   what would you reach for instead?
# * Solve the manufactured problem with `bc="no-slip"`. The errors stop
#   falling. Why is that not a fault of the solver?
# * Leave `eta_n` out of the convergence study, so that the solver averages the
#   corner viscosity from the four cells around each corner. Is it still second
#   order? What changes if the viscosity jumps instead of varying smoothly?
# * Repeat the comparison of section 3 with a dense, stiff block in the box
#   (the problem of T05), where there is a real flow to compare with. How
#   wrong is `scaling="type"` there?
# * Give the viscosity a jump of $10^6$ across the middle of the box and
#   inspect the pressure field. This is the SolCx benchmark (Zhong, 1996;
#   Duretz et al., 2011) in miniature.
#
# **Next:** T05 puts material on Lagrangian markers so compositional interfaces
# survive large finite strain, and drops a dense block through the box.
#
# ## References
#
# Duretz, T., May, D. A., Gerya, T. V., & Tackley, P. J. (2011). Discretization
# errors and free surface stabilization in the finite difference and
# marker-in-cell method for applied geodynamics: A numerical study.
# *Geochemistry, Geophysics, Geosystems*, 12, Q07004.
# https://doi.org/10.1029/2011GC003567
#
# George, A. (1973). Nested dissection of a regular finite element mesh. *SIAM
# Journal on Numerical Analysis*, 10(2), 345–363.
# https://doi.org/10.1137/0710032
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
# Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*
# (2nd ed.). Society for Industrial and Applied Mathematics.
# https://doi.org/10.1137/1.9780898718027
#
# Patankar, S. V. (1980). *Numerical Heat Transfer and Fluid Flow*. Hemisphere.
# https://doi.org/10.1201/9781482234213
#
# Roache, P. J. (2002). Code verification by the method of manufactured
# solutions. *Journal of Fluids Engineering*, 124(1), 4–10.
# https://doi.org/10.1115/1.1436090
#
# Zhong, S. (1996). Analytic solutions for Stokes' flow with lateral variations
# in viscosity. *Geophysical Journal International*, 124(1), 18–28.
# https://doi.org/10.1111/j.1365-246X.1996.tb06349.x
