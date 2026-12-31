# %% [markdown]
# # T03 — Advection, and the diffusion you did not ask for
#
# **Part 1, the numerical ladder.**
#
# Diffusion is forgiving. Advection is not. This notebook takes one initial
# condition, moves it once around a periodic domain with four different schemes,
# and shows that the results look nothing like each other.
#
# The equation could hardly be simpler:
#
# $$\frac{\partial C}{\partial t} + v\frac{\partial C}{\partial x} = 0$$
#
# The exact solution is the initial condition, translated. Anything else the
# code produces is error, which makes this a clean diagnostic.
#
# ## Learning objectives
#
# 1. Define the Courant number and explain what it controls.
# 2. Distinguish **stability**, **accuracy** and **monotonicity** — three different things.
# 3. Recognise numerical diffusion and numerical dispersion on sight, and
#    measure the first.
# 4. Explain why real geodynamic codes use semi-Lagrangian advection or markers.
#
# ## Prerequisites and runtime
#
# * T01. NumPy.
# * Runs in
#   [the conda environment](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-conda-environment): NumPy, SciPy and pyGMT.
# * **Runtime: about 10 seconds.**

# %%
# === USER CONFIGURATION ===
NX = 200
VELOCITY = 1.0
CFL_STABLE = 0.5
CFL_LARGE = 2.5       # choose it so that NX / CFL_LARGE is a whole number of steps

# %%
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import plotting
from geodynkit.advection import SCHEMES, advect_1d, courant_dt

L = 1.0
dx = L / NX
x = np.arange(NX) * dx
NAMES = {"upwind": "upwind", "ftcs": "FTCS", "lax_wendroff": "Lax–Wendroff",
         "semi_lagrangian": "semi-Lagrangian"}

square = np.where(np.abs(x - 0.3) < 0.1, 1.0, 0.0)
gaussian = np.exp(-((x - 0.7) ** 2) / 0.005)
C0 = square + gaussian     # a sharp front AND a smooth bump, to probe both failure modes


def one_revolution(cfl):
    """(timestep, steps) that carry the field exactly once round the domain."""
    steps = NX / cfl
    assert abs(steps - round(steps)) < 1e-9, f"NX / Co = {steps} is not a whole number"
    return courant_dt(VELOCITY, dx, cfl=cfl), round(steps)


# %% [markdown]
# ## 1. The Courant number
#
# $$\mathrm{Co} = \frac{v\,\Delta t}{\Delta x}$$
#
# It is the number of cells a parcel crosses in one timestep. Explicit schemes
# generally require $\mathrm{Co} \le 1$: information must not outrun the stencil
# (Courant et al., 1928).

# %%
dt, nsteps = one_revolution(CFL_STABLE)
print(f"Co = {CFL_STABLE},  dt = {dt:.5f},  {nsteps} steps for one revolution")
print("After exactly one revolution the exact answer is the initial condition.")

# %% [markdown]
# ## 2. Four schemes, one revolution

# %%
history = {s: advect_1d(C0, VELOCITY, dx, dt, nsteps, scheme=s) for s in SCHEMES}
results = {s: h[-1] for s, h in history.items()}

fig, ax = plt.subplots(2, 2, figsize=(6.7, 4.1), sharex=True)
for a, s in zip(ax.ravel(), SCHEMES):
    a.plot(x, C0, "k--", lw=1, label="exact")
    a.plot(x, results[s], "C0", lw=1.5, label="computed")
    a.grid(alpha=0.3)
    if s == "ftcs":
        a.set_yscale("symlog", linthresh=10.0)
        a.set_yticks([-1e18, -1e12, -1e6, 0.0, 1e6, 1e12, 1e18])
for a in ax[1]:
    a.set_xlabel("x")
for a in ax[:, 0]:
    a.set_ylabel("C")
ax[0, 0].set_ylim(-0.05, 1.35)
ax[0, 0].legend(frameon=False, loc="upper center", ncols=2)
plotting.letter(ax, [NAMES[s] for s in SCHEMES])
plotting.finish(fig)

print(f"{'scheme':>16} {'peak':>10} {'min':>10} {'mass error':>11}")
m0 = C0.sum()
for s in SCHEMES:
    r = results[s]
    print(f"{NAMES[s]:>16} {r.max():10.3g} {r.min():10.3g} {r.sum() / m0 - 1:11.1e}")

# FTCS: every Fourier mode grows, the four-cell wave fastest, by sqrt(1 + Co^2) a step.
ftcs_size = np.abs(history["ftcs"]).max(axis=1)
measured = (ftcs_size[-1] / ftcs_size[-101]) ** (1 / 100)
predicted = np.hypot(1.0, CFL_STABLE)
print(f"\nFTCS growth per step: measured {measured:.4f}, predicted {predicted:.4f}")

top = C0.max()
assert results["ftcs"].max() > 1e6 and abs(measured / predicted - 1) < 0.01
assert -1e-12 < results["upwind"].min() and results["upwind"].max() < top
assert results["lax_wendroff"].min() < -0.1 and results["lax_wendroff"].max() > top + 0.1
for s in ("upwind", "lax_wendroff", "semi_lagrangian"):
    assert abs(results[s].sum() / m0 - 1) < 1e-10, f"{s} does not conserve mass"

# %% [markdown]
# Four panels, each with the exact answer (the initial condition) dashed, and
# four different outcomes.
#
# **FTCS** (**b**, on a logarithmic axis) is second-order accurate in space and
# **unconditionally unstable** for pure advection: the amplification factor of a
# mode is $1 - \mathrm{i}\,\mathrm{Co}\sin k\Delta x$, whose modulus exceeds one
# at every Courant number. After one revolution the field has reached
# $10^{18}$, growing by the predicted $\sqrt{1 + \mathrm{Co}^2}$ at every step.
# Accuracy and stability are independent properties, and a scheme can have the
# first without the second.
#
# **Upwind** (**a**; Courant et al., 1952) survives, and is **monotone**: no
# value appears that was not already in the initial condition. It pays for that
# with heavy **numerical diffusion**. The square wave has rounded off and the
# Gaussian has lost three tenths of its amplitude. Nobody asked for diffusion; it is
# an artefact of the discretisation, and in the output it cannot be told from
# the physical kind.
#
# **Lax–Wendroff** (**c**; Lax & Wendroff, 1960) is second order and keeps the
# Gaussian almost exactly, but it is **dispersive**: different wavelengths
# travel at slightly different speeds, so ripples trail the sharp fronts,
# overshooting to 1.23 and undershooting to −0.23. For a concentration or a
# temperature that can be physically impossible.
#
# **Semi-Lagrangian** (**d**; Staniforth & Côté, 1991) traces the
# characteristic backwards from each grid point and interpolates there. Here it
# looks exactly like upwind, and section 3 shows that it is.
#
# All but FTCS conserve the total to round-off, as the table shows; FTCS does
# too in exact arithmetic, and what the table prints for it is the rounding
# error of numbers of size $10^{18}$.

# %% [markdown]
# ## 3. Below Courant 1, upwind and semi-Lagrangian are one scheme
#
# With linear interpolation and $\mathrm{Co} \le 1$, the semi-Lagrangian
# departure point lies less than one cell upstream, so the interpolation
# weights *are* the upwind coefficients.

# %%
diff = np.abs(results["upwind"] - results["semi_lagrangian"]).max()
print(f"max |upwind - semi-Lagrangian| at Co = {CFL_STABLE}: {diff:.1e}")
assert diff < 1e-10

# %% [markdown]
# ## 4. Above Courant 1 they part company
#
# The semi-Lagrangian scheme has **no Courant restriction**: tracing a
# characteristic backwards is valid however far back it goes. The explicit
# schemes are bound by their stencils.

# %%
dt_big, nsteps_big = one_revolution(CFL_LARGE)
big = {s: advect_1d(C0, VELOCITY, dx, dt_big, nsteps_big, scheme=s)[-1]
       for s in ("upwind", "lax_wendroff", "semi_lagrangian")}

print(f"At Co = {CFL_LARGE}, after {nsteps_big} steps:")
for s, r in big.items():
    state = "stable" if np.abs(r).max() < 10 else "destroyed"
    print(f"  {NAMES[s]:>16}: max |C| = {np.abs(r).max():10.3g}   {state}")
print(f"Gaussian's peak, semi-Lagrangian: {big['semi_lagrangian'][x > 0.5].max():.3f} "
      f"at Co = {CFL_LARGE}, {results['semi_lagrangian'][x > 0.5].max():.3f} at Co = {CFL_STABLE}")

fig, ax = plt.subplots(figsize=(4.9, 2.6))
ax.plot(x, C0, "k--", lw=1, label="exact")
ax.plot(x, results["semi_lagrangian"], "C0", lw=1.2, label=f"Co = {CFL_STABLE}")
ax.plot(x, big["semi_lagrangian"], "C2", lw=1.5, label=f"Co = {CFL_LARGE}")
ax.set(xlabel="x", ylabel="C")
ax.legend(loc="upper center", frameon=False)
ax.grid(alpha=0.3)
plotting.finish(fig)

assert np.abs(big["upwind"]).max() > 1e6 and np.abs(big["lax_wendroff"]).max() > 1e6
assert -1e-12 < big["semi_lagrangian"].min() and big["semi_lagrangian"].max() < top
assert big["semi_lagrangian"][x > 0.5].max() > results["semi_lagrangian"][x > 0.5].max()

# %% [markdown]
# At a Courant number of 2.5 upwind and Lax–Wendroff are destroyed and the
# semi-Lagrangian scheme is untroubled. It is also *sharper* than it was at
# Courant 0.5: the green curve keeps 0.91 of the Gaussian's peak where the blue
# kept 0.71. Each step interpolates once, and each interpolation smooths, so
# five times fewer steps round the domain is five times less smoothing. For
# this scheme a larger timestep is the more accurate one, until the velocity
# field varies enough within a step that the straight back-trajectory is wrong.
#
# ## 5. Numerical diffusion is a real number
#
# Upwind's smearing has a size. Expand the scheme in a Taylor series and the
# equation it solves is not the advection equation but, to leading order,
# advection with a diffusivity (Warming & Hyett, 1974)
#
# $$\kappa_{\text{num}} = \frac{v\,\Delta x}{2}\left(1 - \mathrm{Co}\right).$$
#
# A diffusivity widens a pulse: its variance grows by $2\kappa t$, as the
# Gaussian of T01 did. So advect a Gaussian alone once round the domain and
# read $\kappa_{\text{num}}$ off its widening.

# %%
bump = np.exp(-((x - 0.5) ** 2) / 0.005)


def variance(C):
    centre = (C * x).sum() / C.sum()
    return (C * (x - centre) ** 2).sum() / C.sum()


print(f"{'Co':>6} {'steps':>6} {'kappa_num':>11} {'from the widening':>18} {'peak kept':>10}")
for cfl in (0.1, 0.25, 0.5, 0.8, 1.0):
    d, n = one_revolution(cfl)
    r = advect_1d(bump, VELOCITY, dx, d, n, scheme="upwind")[-1]
    formula = VELOCITY * dx / 2 * (1 - cfl)
    widening = (variance(r) - variance(bump)) / (2 * n * d)
    print(f"{cfl:6.2f} {n:6d} {formula:11.3e} {widening:18.3e} {r.max():10.3f}")
    assert abs(widening - formula) < 1e-6 * VELOCITY * dx, "upwind's diffusivity is not the formula's"

# %% [markdown]
# The two columns agree to every digit shown. For this scheme the agreement is
# exact: one upwind step replaces each value by a weighted mean of itself and
# its upstream neighbour, which adds $\mathrm{Co}(1 - \mathrm{Co})\Delta x^2$ to
# the variance of any pulse.
#
# Two consequences. The diffusivity **vanishes at Co = 1**, where the scheme is
# exact translation. And it is proportional to $\Delta x$, so the only way to
# reduce it is to refine the grid, which is expensive. That is why T05 abandons
# grid-based advection for materials altogether.

# %% [markdown]
# ## Extend this
#
# * Double `NX` and repeat section 5. Does the numerical diffusivity halve?
# * Implement a flux-limited scheme (van Leer, 1974) and show it is both second
#   order in smooth regions *and* monotone at the front.
# * Advect the square wave for ten revolutions instead of one. Does the error grow
#   linearly with time?
# * Set `CFL_LARGE` to 2.0. Why is the semi-Lagrangian answer then exact?
#
# **Next:** T04 introduces the Stokes solver, the piece that generates the
# velocity field we have so far just assumed.
#
# ## References
#
# Courant, R., Friedrichs, K., & Lewy, H. (1928). Über die partiellen
# Differenzengleichungen der mathematischen Physik. *Mathematische Annalen*,
# 100, 32–74. https://doi.org/10.1007/BF01448839
#
# Courant, R., Isaacson, E., & Rees, M. (1952). On the solution of nonlinear
# hyperbolic differential equations by finite differences. *Communications on
# Pure and Applied Mathematics*, 5(3), 243–255.
# https://doi.org/10.1002/cpa.3160050303
#
# Lax, P., & Wendroff, B. (1960). Systems of conservation laws. *Communications
# on Pure and Applied Mathematics*, 13(2), 217–237.
# https://doi.org/10.1002/cpa.3160130205
#
# Staniforth, A., & Côté, J. (1991). Semi-Lagrangian integration schemes for
# atmospheric models—a review. *Monthly Weather Review*, 119(9), 2206–2223.
# https://doi.org/10.1175/1520-0493(1991)119<2206:SLISFA>2.0.CO;2
#
# van Leer, B. (1974). Towards the ultimate conservative difference scheme. II.
# Monotonicity and conservation combined in a second-order scheme. *Journal of
# Computational Physics*, 14(4), 361–370.
# https://doi.org/10.1016/0021-9991(74)90019-9
#
# Warming, R. F., & Hyett, B. J. (1974). The modified equation approach to the
# stability and accuracy analysis of finite-difference methods. *Journal of
# Computational Physics*, 14(2), 159–179.
# https://doi.org/10.1016/0021-9991(74)90011-4
