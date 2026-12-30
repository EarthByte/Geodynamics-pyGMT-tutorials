# %% [markdown]
# # T02 — Diffusion in two dimensions: a cooling sill and a plume head
#
# **Part 1, the numerical ladder.**
#
# T01 established the scheme; this notebook puts it to work on two problems a
# geologist would recognise, and introduces the first pyGMT depth sections of real
# solver output.
#
# The 2-D stability limit is tighter than the 1-D one, because the two directions
# share the budget:
#
# $$\Delta t \le \left[2\kappa\left(\frac{1}{\Delta x^2} + \frac{1}{\Delta z^2}\right)\right]^{-1}$$
#
# ## Learning objectives
#
# 1. Extend the five-point stencil to two dimensions with mixed boundary conditions.
# 2. Estimate a conductive cooling timescale, and check the model against the
#    analytic cooling of a sheet and of a cylinder.
# 3. Assemble an implicit 2-D system and know when it is worth the trouble.
# 4. Draw solver output as a proper depth section.
#
# ## Prerequisites and runtime
#
# * T00, T01.
# * Runs in
#   [the conda environment](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-conda-environment): NumPy, SciPy and pyGMT.
# * **Runtime: about 10 seconds.**

# %%
# === USER CONFIGURATION ===
LX_KM, LZ_KM = 200.0, 100.0
NX, NZ = 201, 101
KAPPA = 1e-6                 # m^2/s
T_SURFACE, T_BASE = 273.0, 1573.0
SILL_DEPTH_KM = 30.0
SILL_THICKNESS_KM = 4.0
SILL_HALF_WIDTH_KM = 40.0
SILL_T = 1500.0              # basaltic intrusion temperature, K
PLUME_DEPTH_KM = 60.0        # centre of the plume head
PLUME_RADIUS_KM = 10.0
PLUME_T = 1750.0             # K
SAFETY = 0.4

# %%
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

sys.path.insert(0, "..")
from geodynkit import plotting
from geodynkit.diffusion import (
    diffusion_stability_dt,
    solve_2d_explicit,
    solve_2d_implicit,
)

KYR = 1e3 * 365.25 * 24 * 3600
x_km = np.linspace(0, LX_KM, NX)
z_km = np.linspace(0, LZ_KM, NZ)
x, z = x_km * 1e3, z_km * 1e3
dx, dz = x[1] - x[0], z[1] - z[0]
X, Z = np.meshgrid(x_km, z_km)
mid = NX // 2                                   # the column through both bodies
geotherm = T_SURFACE + (T_BASE - T_SURFACE) * (Z / LZ_KM)


def emplace(inside, temperature, n=8):
    """The geotherm with a body at `temperature` set into it.

    `inside(x_km, z_km)` says where the body is. A node whose cell the edge of
    the body cuts gets the share of the cell that lies inside, found by
    sampling n x n points across it, so the body has the area asked for and not
    the area of the nodes that happen to fall within it.
    """
    offsets = (np.arange(n) + 0.5) / n - 0.5
    share = np.zeros_like(X)
    for ox in offsets * (x_km[1] - x_km[0]):
        for oz in offsets * (z_km[1] - z_km[0]):
            share += inside(X + ox, Z + oz)
    return geotherm + share / n**2 * (temperature - geotherm)


def cool(T, times_kyr):
    """March T through the listed times; return {time in kyr: field}."""
    snapshots, elapsed = {0.0: T.copy()}, 0.0
    for target in times_kyr:
        nsteps = round((target * KYR - elapsed) / dt)
        T = solve_2d_explicit(T, KAPPA, dx, dz, dt, nsteps, fixed=("top", "bottom"))
        elapsed += nsteps * dt
        snapshots[elapsed / KYR] = T.copy()
    return snapshots


# %% [markdown]
# ## 1. A hot sill in a conductive geotherm
#
# The background is a linear geotherm; the sill is a thin hot sheet emplaced into
# it. Top and bottom are held at fixed temperature; the sides are insulating, so
# heat cannot leak sideways out of the model.
#
# Before running anything, a number to expect: a body of half-thickness $a$
# cools on a timescale of about $a^2/\kappa$ (Turcotte & Schubert, 2014).

# %%
T0 = emplace(lambda xx, zz: (np.abs(zz - SILL_DEPTH_KM) < SILL_THICKNESS_KM / 2)
             & (np.abs(xx - LX_KM / 2) < SILL_HALF_WIDTH_KM), SILL_T)

dt_max = diffusion_stability_dt(KAPPA, dx, dz, safety=1.0)
dt = SAFETY * dt_max
print(f"2-D stability limit: {dt_max / KYR:.3f} kyr   (using {dt / KYR:.3f} kyr)")

a = SILL_THICKNESS_KM * 1e3 / 2
print(f"expected cooling timescale a^2/kappa = {a**2 / KAPPA / KYR:.0f} kyr")

# %%
fig = plotting.field_panel(
    T0, x_km, z_km, kind="temperature",
    label="temperature", unit="K", contours=200,
    stamp="t = 0", width_cm=13.0,
)
fig.show()

# %% [markdown]
# The sill at the moment of emplacement: 1500 K in rock at 660 K, 4 km thick
# and 80 km long, with isotherms of the geotherm every 200 K.
#
# ## 2. Cooling, checked against a sheet
#
# Far from its ends the sill is a sheet, and a sheet of half-thickness $a$,
# hotter than its surroundings by $\Delta T$, cools at its centre as
#
# $$T_{\text{centre}} - T_{\text{geotherm}} = \Delta T\,\operatorname{erf}\!\left(\frac{a}{2\sqrt{\kappa t}}\right)$$
#
# (Carslaw & Jaeger, 1959). The geotherm does not enter: it is a
# steady solution of the same linear equation, so the excess over it cools as it
# would in rock at one temperature. That is something to check the model
# against at every snapshot.

# %%
iz = int(round(SILL_DEPTH_KM / (z_km[1] - z_km[0])))
excess0 = SILL_T - geotherm[iz, mid]
sill = cool(T0, (50.0, 200.0, 800.0))

print(f"{'t (kyr)':>8} {'centre excess, model (K)':>25} {'sheet (K)':>10} {'difference':>11}")
for t_kyr, T in list(sill.items())[1:]:
    model = T[iz, mid] - geotherm[iz, mid]
    sheet = excess0 * erf(a / (2 * np.sqrt(KAPPA * t_kyr * KYR)))
    print(f"{t_kyr:8.1f} {model:25.1f} {sheet:10.1f} {100 * (model / sheet - 1):10.2f}%")
    assert abs(model / sheet - 1) < 0.02, "the sill does not cool as a sheet does"

# %%
t_last = list(sill)[-1]
fig = plotting.field_panel(
    sill[t_last], x_km, z_km, kind="temperature",
    label="temperature", unit="K", contours=200, highlight=1000.0,
    stamp=f"t = {t_last:.0f} kyr", width_cm=13.0,
)
fig.show()

# %% [markdown]
# After 800 kyr of conduction, with the 1000 K isotherm in bold. The sill has
# lost its sharp edges and most of its heat: the centre is 190 K above the
# geotherm, of the 840 K it started with, and the model follows the sheet to
# better than 2% at the first snapshot and better than 0.1% at the last. The
# first is the hardest, because the sill is only four grid spacings thick and
# its edges are still sharp.
#
# Note the timescale: **hundreds of thousands of years for a 4 km sill**, which
# is why conduction alone cannot explain rapid crustal heating. That takes
# advection, which is where the rest of the suite goes.

# %%
fig, ax = plt.subplots(figsize=(6, 4))
for t_kyr, T in sill.items():
    ax.plot(T[:, mid], z_km, label=f"{t_kyr:.0f} kyr")
ax.invert_yaxis()
ax.set(xlabel="temperature (K)", ylabel="depth (km)")
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.3)
plotting.finish(fig)

# %% [markdown]
# Temperature down the column through the middle of the sill at the four times.
# The spike spreads into a bump some 20 km wide while the geotherm above and
# below it stays where it was.
#
# ## 3. A plume head: size sets the clock
#
# Replace the sheet with a cylinder, a plume head 20 km across that has stalled
# at 60 km depth. Its timescale $R^2/\kappa$ is 25 times the sill's, because it
# is five times as far from its centre to its edge. The centre of a cylinder
# cools as
#
# $$T_{\text{centre}} - T_{\text{geotherm}} = \Delta T\left[1 - \exp\!\left(-\frac{R^2}{4\kappa t}\right)\right]$$
#
# (Carslaw & Jaeger, 1959), a different function of the same group
# $R^2/\kappa t$.

# %%
R = PLUME_RADIUS_KM * 1e3
print(f"expected cooling timescale R^2/kappa = {R**2 / KAPPA / KYR / 1e3:.2f} Myr")

iz_p = int(round(PLUME_DEPTH_KM / (z_km[1] - z_km[0])))
excess0_p = PLUME_T - geotherm[iz_p, mid]
plume = cool(emplace(lambda xx, zz: np.hypot(xx - LX_KM / 2, zz - PLUME_DEPTH_KM)
                     < PLUME_RADIUS_KM, PLUME_T), (500.0, 1500.0, 3000.0))

print(f"{'t (Myr)':>8} {'centre excess, model (K)':>25} {'cylinder (K)':>13} {'difference':>11}")
for t_kyr, T in list(plume.items())[1:]:
    model = T[iz_p, mid] - geotherm[iz_p, mid]
    cylinder = excess0_p * (1 - np.exp(-R**2 / (4 * KAPPA * t_kyr * KYR)))
    print(f"{t_kyr / 1e3:8.2f} {model:25.1f} {cylinder:13.1f} {100 * (model / cylinder - 1):10.2f}%")
    assert abs(model / cylinder - 1) < 0.01, "the plume head does not cool as a cylinder does"

times = list(plume)
fig = plotting.field_stack(
    [plume[times[0]], plume[times[-1]]], x_km, z_km, kind="temperature",
    stamps=["a  t = 0", f"b  {times[-1] / 1e3:.1f} Myr"],
    label="temperature", unit="K", width_cm=13.0,
    each=lambda fig, i: fig.grdcontour(
        grid=plotting.to_grid(plume[times[0 if i == 0 else -1]], x_km, z_km),
        levels=200, pen="0.4p,gray25"),
)
fig.show()

# %% [markdown]
# The plume head when it stalls (**a**) and 3 Myr later (**b**), with isotherms
# every 200 K. After 3 Myr, nearly four times as long as the sill was followed,
# the centre is still 160 K above the geotherm, and the model stays within 0.1%
# of the cylinder. Size sets the clock: conduction takes a time that grows
# as the square of the distance the heat has to go.

# %% [markdown]
# ## 4. Explicit or implicit?
#
# The explicit runs above are pinned to the stability limit: 252 steps for the
# sill's 800 kyr. Backward Euler has no such limit, at the price of a sparse
# solve at every step. Take the sill to the same time in 2, 5, 25 and 126
# implicit steps and compare with the explicit answer.

# %%
t_end = t_last * KYR
t0 = time.perf_counter()
solve_2d_explicit(T0, KAPPA, dx, dz, dt, round(t_end / dt), fixed=("top", "bottom"))
wall_explicit = time.perf_counter() - t0

print(f"{'scheme':>9} {'steps':>6} {'dt / limit':>11} {'wall (s)':>9} {'max difference (K)':>19}")
print(f"{'explicit':>9} {round(t_end / dt):6d} {SAFETY:11.1f} {wall_explicit:9.2f} {'reference':>19}")
difference = {}
for nsteps in (2, 5, 25, 126):
    t0 = time.perf_counter()
    T_imp = solve_2d_implicit(T0, KAPPA, dx, dz, t_end / nsteps, nsteps,
                              fixed=("top", "bottom"))
    wall = time.perf_counter() - t0
    difference[nsteps] = np.abs(T_imp - sill[t_last]).max()
    print(f"{'implicit':>9} {nsteps:6d} {t_end / nsteps / dt_max:11.1f} {wall:9.2f} "
          f"{difference[nsteps]:19.2f}")

order = np.log(difference[5] / difference[25]) / np.log(5.0)
assert 0.9 < order < 1.1, f"backward Euler converges at order {order:.2f}"
assert difference[126] < 0.01 * excess0, "the two schemes should agree at a small timestep"

# %% [markdown]
# The implicit scheme is stable at fifty times the limit and 47 K out; the
# difference falls with the timestep, first order as in T01, and at a timestep
# near the explicit one the two schemes agree to a kelvin.
#
# It is also the *slower* of the two here. At this grid size 252 explicit steps
# are a few hundredths of a second of array arithmetic, less than the one
# factorisation the implicit scheme starts with. The balance moves with
# resolution. Halve the grid spacing and the explicit scheme needs four times
# the steps on four times the points, while the implicit scheme still takes
# the timestep the *solution* needs: a sill that changes over 100 kyr does not
# need to be followed in steps of a few hundred years. Implicit wins when the
# grid is fine and the solution is smooth, which is the usual state of a
# lithosphere or mantle model, and the choice of timestep is then made on
# accuracy alone.
#
# ## Extend this
#
# * Change the side boundaries from insulating to fixed-temperature by passing
#   `fixed=("top", "bottom", "left", "right")`. How far from the sides does it matter?
# * Emplace a second sill 10 km below the first, 200 kyr later. Do the thermal
#   aureoles interact?
# * Move the plume head to 85 km depth, 15 km above the base. When does its
#   centre stop cooling as the cylinder does, and why?
# * Halve the grid spacing and repeat section 4. How do the two wall times
#   change?
#
# **Next:** T03 turns the flow on. Advection is where the numerics gets
# treacherous.
#
# ## References
#
# Carslaw, H. S., & Jaeger, J. C. (1959). *Conduction of Heat in Solids* (2nd
# ed.). Oxford University Press.
#
# Turcotte, D. L., & Schubert, G. (2014). *Geodynamics* (3rd ed.). Cambridge
# University Press. https://doi.org/10.1017/CBO9780511843877
