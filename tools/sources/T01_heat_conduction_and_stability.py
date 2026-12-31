# %% [markdown]
# # T01 — Heat conduction, and why stability is not accuracy
#
# **Part 1, the numerical ladder.**
#
# The first solver in the suite. One equation,
#
# $$\frac{\partial T}{\partial t} = \kappa \frac{\partial^2 T}{\partial x^2},$$
#
# two ways of discretising it in time, and one idea that trips up everyone the
# first time: a scheme can be stable and wrong, and a scheme can be accurate
# and unusable.
#
# ## Learning objectives
#
# 1. Discretise a second derivative and march it forward in time.
# 2. Derive and then *observe* the explicit stability limit $\Delta t \le \Delta x^2 / 2\kappa$,
#    and measure how fast a solution blows up beyond it.
# 3. Verify a numerical solution against an analytic one, and measure the order of convergence.
# 4. Say when the extra machinery of an implicit scheme earns its keep.
#
# ## Prerequisites and runtime
#
# * T00 for the plotting idioms. NumPy.
# * Runs in
#   [the conda environment](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-conda-environment): NumPy, SciPy and pyGMT.
# * **Runtime: about 10 seconds.**

# %%
# === USER CONFIGURATION ===
KAPPA = 1e-6          # thermal diffusivity, m^2/s  (typical for rock)
L_KM = 100.0          # domain length
NX = 201
W0_KM = 5.0           # half-width of the initial Gaussian anomaly
SAFETY = 0.4          # fraction of the explicit stability limit to use
T_END = 150           # end time, in units of the explicit stability limit
OVERSHOOT = 1.1       # the unstable run: timestep as a multiple of the limit

# %%
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import plotting
from geodynkit.diffusion import (
    diffusion_stability_dt,
    gaussian_analytic_1d,
    solve_1d_explicit,
    solve_1d_implicit,
)

SECONDS_PER_MYR = 1e6 * 365.25 * 24 * 3600
WALLS = ("neumann", "neumann")      # insulating ends


def gaussian(x, t):
    """The analytic solution: a 500 K Gaussian anomaly after time t."""
    return gaussian_analytic_1d(x, t, KAPPA, amplitude=500.0, width=W0_KM * 1e3)


# %% [markdown]
# ## 1. The explicit scheme, and its limit
#
# Forward in time, centred in space (FTCS):
#
# $$T_i^{n+1} = T_i^n + r\left(T_{i+1}^n - 2T_i^n + T_{i-1}^n\right),
# \qquad r = \frac{\kappa \Delta t}{\Delta x^2}$$
#
# Put a single Fourier mode $T_i^n = G^n e^{\mathrm{i}ki\Delta x}$ into it, which
# is von Neumann's analysis (Charney et al., 1950), and each step multiplies the
# mode by
#
# $$G = 1 - 4r\sin^2\!\left(\tfrac{1}{2}k\Delta x\right).$$
#
# The scheme is stable if no mode grows, $|G| \le 1$. The mode that fails first
# is the shortest the grid can hold, the sawtooth with $k\Delta x = \pi$, for
# which $G = 1 - 4r$. So
#
# $$\Delta t \le \frac{\Delta x^2}{2\kappa}.$$
#
# The limit is severe: **halving the grid spacing quarters the timestep**, so
# doubling the resolution costs eight times the work in 1-D, not two.

# %%
x = np.linspace(-L_KM / 2, L_KM / 2, NX) * 1e3     # metres
dx = x[1] - x[0]
dt_max = diffusion_stability_dt(KAPPA, dx, safety=1.0)
t_end = T_END * dt_max

print(f"dx      = {dx / 1e3:.3f} km")
print(f"dt_max  = {dt_max / SECONDS_PER_MYR:.4f} Myr   (the stability limit)")
print(f"using   = {SAFETY * dt_max / SECONDS_PER_MYR:.4f} Myr")
print(f"t_end   = {t_end / SECONDS_PER_MYR:.3f} Myr")

# %% [markdown]
# `solve_1d_explicit` refuses an unstable timestep rather than returning garbage.

# %%
T0 = gaussian(x, 0.0)
try:
    solve_1d_explicit(T0, KAPPA, dx, dt=1.5 * dt_max, nsteps=10)
except ValueError as err:
    print("refused:", err)
else:
    raise AssertionError("an unstable timestep was accepted")

# %% [markdown]
# Now cross the limit on purpose, by ten per cent, and compare with a run that
# stays inside it.

# %%
dt_ok = SAFETY * dt_max
nsteps = round(T_END / SAFETY)
hist_ok = solve_1d_explicit(T0, KAPPA, dx, dt_ok, nsteps, bc=WALLS)

dt_bad = OVERSHOOT * dt_max
n_bad = 250
hist_bad = solve_1d_explicit(T0, KAPPA, dx, dt_bad, n_bad, bc=WALLS,
                             check_stability=False)   # deliberately crossing the limit

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for k in (0, nsteps // 4, nsteps // 2, nsteps):
    ax[0].plot(x / 1e3, hist_ok[k], label=f"{k * dt_ok / SECONDS_PER_MYR:.2f} Myr")
ax[0].set(xlabel="x (km)", ylabel="T anomaly (K)")
ax[0].legend(fontsize=8, frameon=False)

ax[1].plot(x / 1e3, hist_bad[-1], "C3", lw=0.6)
ax[1].set(xlabel="x (km)", ylabel="T anomaly (K)")
ax[1].set_yscale("symlog", linthresh=500.0)
ax[1].set_yticks([-1e5, -1e4, -1e3, 0.0, 1e3, 1e4, 1e5])
plotting.letter(ax, [f"timestep {SAFETY:g} of the limit",
                     f"{OVERSHOOT:g} of the limit, after {n_bad} steps"])
plotting.finish(fig)

# How fast did the sawtooth grow? Its amplitude is what is left when the
# values at neighbouring points are taken with alternating signs.
signs = (-1.0) ** np.arange(NX)
sawtooth = np.abs((hist_bad * signs).mean(axis=1))
measured = (sawtooth[-1] / sawtooth[-51]) ** (1 / 50)
predicted = 4 * OVERSHOOT * 0.5 - 1               # |G| for the sawtooth, r = OVERSHOOT / 2

print(f"largest value in the unstable run: {np.abs(hist_bad[-1]).max():.1e} K "
      f"(the anomaly started at {T0.max():.0f} K)")
print(f"growth of the sawtooth per step: measured {measured:.4f}, predicted {predicted:.4f}")
assert np.abs(hist_bad[-1]).max() > 100 * T0.max(), "the run past the limit did not blow up"
assert abs(measured / predicted - 1) < 0.01, "growth does not match the von Neumann factor"

# %% [markdown]
# Panel **a** is the stable run: the anomaly spreads and its peak falls, as
# conduction should have it. Panel **b**, on a logarithmic scale above 500 K, is
# the run ten per cent past the limit after 250 steps. The 500 K anomaly is
# buried under a sawtooth at the grid scale some hundred thousand kelvin high.
#
# Nothing put that sawtooth into the initial condition. It grew out of round-off
# in the sixteenth digit, multiplied at every step by the factor the analysis
# gives for the shortest mode, $|1 - 4r| = 1.2$, and 250 steps of that is a
# factor of nearly $10^{20}$. The measured growth above agrees with the
# prediction to four digits. An instability is not a gradual loss of accuracy: just inside the
# limit a run is fine, and just outside it the answer is destroyed, at a rate
# that can be worked out in advance.
#
# ## 2. Verification against the analytic solution
#
# A Gaussian of initial half-width $w_0$ diffuses as
# $w(t) = \sqrt{w_0^2 + 4\kappa t}$ while conserving its integral. That gives us
# something to be *right against*, which is the only way to know a solver works.
#
# The analytic solution is for an unbounded rod, and the model has insulating
# walls 50 km from the centre. The comparison is fair only while the anomaly has
# not reached them, which is why the run ends when its half-width has doubled to
# 10 km: the walls are then five half-widths away, where the anomaly is
# $e^{-25}$ of its peak.

# %%
exact = gaussian(x, t_end)
err = np.abs(hist_ok[-1] - exact).max()
width_km = np.hypot(W0_KM, np.sqrt(4 * KAPPA * t_end) / 1e3)
print(f"half-width after {t_end / SECONDS_PER_MYR:.3f} Myr: {width_km:.1f} km; "
      f"anomaly at the walls: {gaussian(x[-1:], t_end)[0] / exact.max():.0e} of the peak")
print(f"max error: {err:.4f} K ({100 * err / exact.max():.4f}% of the {exact.max():.0f} K peak)")

# %% [markdown]
# One number is not a verification. It could be right by luck. **Refine the grid
# and measure the rate.** With the timestep kept at a fixed fraction of the
# stability limit it shrinks as $\Delta x^2$, so the whole error is second order
# in $\Delta x$ and must fall by four each time the grid doubles.

# %%
print(f"{'nx':>6} {'dx (km)':>9} {'steps':>6} {'max error (K)':>14} {'rate':>6}")
errors = {}
for nx in (51, 101, 201, 401):
    xg = np.linspace(-L_KM / 2, L_KM / 2, nx) * 1e3
    dxg = xg[1] - xg[0]
    dtg = SAFETY * diffusion_stability_dt(KAPPA, dxg, safety=1.0)
    steps = round(t_end / dtg)
    hg = solve_1d_explicit(gaussian(xg, 0.0), KAPPA, dxg, dtg, steps, bc=WALLS)
    errors[dxg] = np.abs(hg[-1] - gaussian(xg, steps * dtg)).max()
    spacings = list(errors)
    rate = (np.log(errors[spacings[-2]] / errors[dxg]) / np.log(spacings[-2] / dxg)
            if len(errors) > 1 else np.nan)
    print(f"{nx:6d} {dxg / 1e3:9.3f} {steps:6d} {errors[dxg]:14.5f} {rate:6.2f}")

assert abs(rate - 2.0) < 0.05, f"the explicit scheme converges at order {rate:.2f}, not 2"

# %% [markdown]
# Second order, on every refinement. The coarsest grid has two and a half points
# across the initial half-width and is still on the line.
#
# ## 3. The implicit scheme
#
# Backward Euler evaluates the spatial derivative at the *new* time level, so
# each step requires solving a tridiagonal system. Its amplification factor is
# $G = 1/\left(1 + 4r\sin^2\tfrac{1}{2}k\Delta x\right)$, which is below one for
# every mode and every timestep: the scheme is **unconditionally stable**.
#
# Stable is not the same as right. Run it to the same end time with the timestep
# at 50, 10, 2 and 0.4 times the explicit limit.

# %%
print(f"{'dt / limit':>10} {'steps':>6} {'max error (K)':>14} {'% of peak':>10} {'rate':>6}")
implicit = {}
for multiple in (50, 10, 2, SAFETY):
    steps = round(T_END / multiple)
    h = solve_1d_implicit(T0, KAPPA, dx, multiple * dt_max, steps, bc=WALLS)
    implicit[multiple] = (h[-1], np.abs(h[-1] - exact).max())
    multiples = list(implicit)
    rate = (np.log(implicit[multiples[-2]][1] / implicit[multiple][1])
            / np.log(multiples[-2] / multiple) if len(implicit) > 1 else np.nan)
    print(f"{multiple:10g} {steps:6d} {implicit[multiple][1]:14.4f} "
          f"{100 * implicit[multiple][1] / exact.max():10.2f} {rate:6.2f}")

first_order = np.log(implicit[50][1] / implicit[10][1]) / np.log(5.0)
assert 0.9 < first_order < 1.1, f"backward Euler converges in time at order {first_order:.2f}"
assert implicit[SAFETY][1] > 5 * err, "at the same timestep the implicit run should be the less accurate"

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(x / 1e3, T0, "k--", lw=1, label="initial")
ax.plot(x / 1e3, exact, "k", lw=1.2, label="analytic")
ax.plot(x / 1e3, implicit[50][0], "C3", lw=1.5, label="implicit, 50 x the limit (3 steps)")
ax.plot(x / 1e3, implicit[2][0], "C0:", lw=2, label="implicit, 2 x the limit")
ax.set(xlabel="x (km)", ylabel="T anomaly (K)", xlim=(-35, 35))
ax.legend(fontsize=9, frameon=False)
plotting.finish(fig)

# %% [markdown]
# Three steps at fifty times the explicit limit run without complaint and leave
# the peak 7% too high: the red curve against the black. The error falls nearly
# in proportion to the timestep, because backward Euler is first order in time,
# and at twice the limit the curve is on the analytic one to the width of the
# line. The last row of the table falls short of first order because by then
# the error of the spatial differences, which no timestep removes, is nearly
# half of what is left. At the explicit run's own timestep the implicit answer
# is ten times *less* accurate than the explicit one.
#
# So an implicit scheme does not buy accuracy. It buys the freedom to choose
# $\Delta t$ for accuracy, where the explicit scheme has it dictated by the
# grid. That freedom is worth having when the grid is fine and the solution
# changes slowly, which is most of the time in lithosphere and mantle models,
# and it is why the Stokes and energy solvers later in the suite are implicit.

# %% [markdown]
# ## Extend this
#
# * Halve `SAFETY` and re-run the convergence table. Does the *spatial* rate change?
#   Then set it to 1/3, so that $r = 1/6$, and look again: the leading error
#   terms in space and time cancel.
# * Set `OVERSHOOT` to 1.02. Nothing seems to happen: raise `n_bad` until it does. How
#   many steps until the sawtooth shows, and does $|1 - 4r|$ still predict its growth?
# * Raise `T_END` until the anomaly reaches the walls, and watch the "error"
#   against the unbounded solution stop converging. Nothing is wrong with the
#   solver; the two problems are no longer the same.
# * Implement Crank–Nicolson (1947): average the explicit and implicit
#   right-hand sides, and show it is second order in time as well as space.
# * Replace the Gaussian with a step change in temperature, an intrusion against
#   cold country rock, and compare against the erfc solution (Turcotte &
#   Schubert, 2014, section 4.15).
#
# **Next:** T02 takes diffusion into two dimensions, with a cooling sill and a
# rising plume head, and plots the result with pyGMT.
#
# ## References
#
# Charney, J. G., Fjörtoft, R., & von Neumann, J. (1950). Numerical integration
# of the barotropic vorticity equation. *Tellus*, 2(4), 237–254.
# https://doi.org/10.3402/tellusa.v2i4.8607
#
# Crank, J., & Nicolson, P. (1947). A practical method for numerical evaluation
# of solutions of partial differential equations of the heat-conduction type.
# *Mathematical Proceedings of the Cambridge Philosophical Society*, 43(1),
# 50–67. https://doi.org/10.1017/S0305004100023197
#
# Turcotte, D. L., & Schubert, G. (2014). *Geodynamics* (3rd ed.). Cambridge
# University Press. https://doi.org/10.1017/CBO9780511843877
