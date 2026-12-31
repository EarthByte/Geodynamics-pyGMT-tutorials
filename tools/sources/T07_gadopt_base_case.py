# %% [markdown]
# # T07 — G-ADOPT: finite elements, and the same plots
#
# **Part 2, research tools.** First notebook that needs the
# container.
#
# Part 1 built everything from scratch on a regular finite-difference grid. That
# was the right way to learn, and it is the wrong way to do research: our solver
# is serial, direct, uniformly resolved and explicit in time.
#
# This notebook switches to **[G-ADOPT](https://gadopt.org)**, a finite-element
# geodynamics code built on Firedrake (Rathgeber et al., 2016; Davies et al.,
# 2022), developed at ANU with ARDC, AuScope and NCI support, and MIT licensed.
# It brings MPI parallelism, nonlinear rheologies, a cylindrical annulus, free
# surfaces, compressibility, and adjoint inversion (Ghelichkhan et al., 2024).
#
# **The plotting layer does not change.** That is the point of this notebook: once
# a finite-element solution has been sampled onto a regular grid, the same
# `field_panel` from T00 draws it. The bridge is about twenty lines.
#
# ## Learning objectives
#
# 1. Run a G-ADOPT model and read its checkpoint.
# 2. Sample a Q2 finite-element field onto a regular grid, the step that makes pyGMT possible.
# 3. Compare a finite-element result with the finite-difference one from T06,
#    in the benchmark's two numbers and point by point.
# 4. Judge when the extra machinery pays for itself.
#
# ## Prerequisites and runtime
#
# * All of Part 1, T06 especially.
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container): Firedrake and G-ADOPT are not in `environment.yml`.
# * **Runtime: about 4 minutes.** G-ADOPT's base case takes most of it: 40×40 cells and
#   1233 steps to a steady state, on one core.

# %%
# === USER CONFIGURATION ===
SAMPLE_N = 161              # regular grid the FE solution is sampled onto, for pyGMT
ARROW_EVERY = 10
FD_RESOLUTIONS = (16, 32, 64)   # grids of the T06 model to compare with

# %%
import pathlib
import subprocess
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import plotting
from geodynkit.convection import BLANKENBACH_1A, ConvectionModel

from firedrake import CheckpointFile, PointEvaluator
import gadopt

print("Firedrake and G-ADOPT are importable: this notebook is running in the container.")

# %% [markdown]
# ## 1. Why finite elements at all
#
# The finite-difference solver in Part 1 puts the same resolution everywhere. In a
# convecting box most of the action is in thin thermal boundary layers, and T06's
# closing figure showed them drawn with a handful of cells while most of the
# grid went on an interior where little happens.
#
# Finite elements can put the elements where the physics is, on a mesh of any
# shape. They also give a clean route to higher-order accuracy: G-ADOPT's base
# case uses **Q2 velocity and Q1 pressure**, the Taylor–Hood pair (Taylor &
# Hood, 1973), which removes the checkerboard pressure of T04 by a different
# argument from the staggered grid's.
#
# ## 2. Run the base case
#
# G-ADOPT writes its tutorials as scripts and installs them with the package.
# We run its base case as it stands and take over at the output. The rest of
# the suite uses G-ADOPT the same way: its solvers as they are, with our own
# scripts around them.

# %%
# The demos are installed next to the code, so the base case is wherever
# G-ADOPT is.
DEMO = pathlib.Path(gadopt.__file__).parent / "demos" / "mantle_convection" / "base_case"
work = pathlib.Path("gadopt_run")
work.mkdir(exist_ok=True)

t0 = time.time()
proc = subprocess.run([sys.executable, str(DEMO / "base_case.py")],
                      cwd=work, capture_output=True, text=True)
wall = time.time() - t0
print(f"exit code {proc.returncode}, wall clock {wall:.1f} s ({wall / 60:.1f} min)")
if proc.returncode != 0:
    raise RuntimeError(f"the base case did not run:\n{proc.stderr[-2000:]}")

# %% [markdown]
# The script solves the problem of T06: a unit box at Ra = 1e4, on 40×40
# quadrilateral elements, with a quadratic temperature field, stepping
# implicitly in time until the temperature stops changing. It writes a
# `params.log` of scalar diagnostics at each step, among them the two numbers
# of the Blankenbach benchmark and the Nusselt number at both boundaries.

# %%
COLUMNS = ("timestep time dt maxchange u_rms u_rms_surf ux_max nu_top nu_base "
           "energy avg_t").split()
log = dict(zip(COLUMNS, np.loadtxt(work / "params.log", skiprows=1).T))
gadopt_nu, gadopt_vrms = log["nu_top"][-1], log["u_rms"][-1]

print(f"{log['time'].size} timesteps recorded, to time {log['time'][-1]:.3f}")
print(f"RMS velocity    {gadopt_vrms:.4f}")
print(f"Nu, top         {gadopt_nu:.4f}")
print(f"Nu, base        {log['nu_base'][-1]:.4f}")
assert abs(log["nu_base"][-1] / gadopt_nu - 1) < 1e-6      # heat in equals heat out

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(log["time"], log["nu_top"])
ax[0].set(xlabel="time", ylabel="Nu")
ax[1].semilogy(log["time"], log["maxchange"])
ax[1].set(xlabel="time", ylabel="change in temperature over a step")
for a in ax:
    a.grid(alpha=0.3)
plotting.letter(ax, ["Nusselt number", "approach to steady state"])
plotting.finish(fig)

# %% [markdown]
# The Nusselt number (**a**) follows the course it took in T06: an overshoot
# as the first plume crosses the box, a few oscillations, a plateau. Panel
# **b** is the size of the change in temperature from one step to the next,
# which the script takes as its measure of steadiness and drives down to
# $10^{-9}$.
#
# ## 3. The bridge: finite elements → regular grid → pyGMT
#
# This is the piece that holds the suite together, and it is short.
#
# A Firedrake `Function` lives on a mesh with Q2 basis functions. GMT cannot
# draw that, and neither can any other raster plotter. It has to be
# **sampled**: lay down a regular lattice of points and ask for the values
# there. A `PointEvaluator` finds the element that holds each point once, and
# then serves every field on that mesh.
#
# Two caveats. Sampling **loses information**: the finite-element solution is
# richer than the lattice it is read onto, and on a mesh refined in places it
# discards the refinement unless the lattice is as fine as the finest element.
# And it takes time, a second or so for a few tens of thousands of points.
# Choose `SAMPLE_N` to match the mesh, not the size of the figure.

# %%
with CheckpointFile(str(work / "Final_State.h5"), "r") as f:
    mesh = f.load_mesh()
    T_fe = f.load_function(mesh, "Temperature")
    z_fe = f.load_function(mesh, "Stokes")
u_fe = z_fe.subfunctions[0]

print(f"temperature space: {T_fe.function_space().ufl_element()}")
print(f"velocity space:    {u_fe.function_space().ufl_element()}")

xs = np.linspace(0.0, 1.0, SAMPLE_N)
ys = np.linspace(0.0, 1.0, SAMPLE_N)
Xs, Ys = np.meshgrid(xs, ys)

t0 = time.time()
lattice = PointEvaluator(mesh, np.column_stack([Xs.ravel(), Ys.ravel()]), tolerance=1e-8)
T_grid = np.asarray(lattice.evaluate(T_fe)).reshape(SAMPLE_N, SAMPLE_N)
U_grid = np.asarray(lattice.evaluate(u_fe)).reshape(SAMPLE_N, SAMPLE_N, 2)
print(f"sampled {Xs.size:,} points in {time.time() - t0:.2f} s")
print(f"temperature from {T_grid.min():.3f} to {T_grid.max():.3f} "
      f"(the boundary conditions are 0 and 1)")
assert abs(T_grid.min()) < 1e-6 and abs(T_grid.max() - 1) < 1e-6

# %% [markdown]
# From here it is identical to Part 1. Note the coordinate convention: G-ADOPT's
# `y` runs *upwards* from 0 at the base, whereas the suite plots depth downwards,
# so we flip.

# %%
depth = 1.0 - ys[::-1]
T_plot = T_grid[::-1, :]
vx_plot = U_grid[::-1, :, 0]
vz_plot = -U_grid[::-1, :, 1]      # +y up becomes +z down

fig = plotting.field_panel(
    T_plot, xs, depth, kind="temperature",
    label="temperature", unit="non-dimensional",
    contours=0.1,
    vx=vx_plot, vz=vz_plot, every=ARROW_EVERY,
    stamp=f"Nu = {gadopt_nu:.3f}",
    xlabel="x", ylabel="depth", width_cm=12.0,
)
fig.show()

# %% [markdown]
# ## 4. Two codes, one problem
#
# Compare with T06: the same Rayleigh number, geometry and boundary
# conditions, in a finite-volume code on a staggered grid that we wrote
# ourselves and a Taylor–Hood finite-element code written by a research group.
# The two share no line of code and no numerical method. First the benchmark's
# two numbers.

# %%
fd = {}
for n in FD_RESOLUTIONS:
    fd[n] = ConvectionModel(nx=n, nz=n, Ra=BLANKENBACH_1A["Ra"])
    fd[n].run(tol=1e-4)

coarse, fine = (np.array([fd[n].nusselt(), fd[n].v_rms()]) for n in FD_RESOLUTIONS[-2:])
extrapolated = fine + (fine - coarse) / 3.0             # second order, as measured in T06
published = np.array([BLANKENBACH_1A["Nu"], BLANKENBACH_1A["v_rms"]])

print(f"{'':>40} {'Nu':>8} {'error':>9} {'v_rms':>9} {'error':>9}")
print(f"{'Blankenbach et al. (1989)':>40} {published[0]:8.4f} {'':>9} {published[1]:9.4f}")
for name, (nu, vrms) in (
    ("G-ADOPT, 40x40 Q2-Q1", (gadopt_nu, gadopt_vrms)),
    (f"T06 model, {FD_RESOLUTIONS[-1]} cells", fine),
    (f"T06 model, extrapolated from {FD_RESOLUTIONS[-2]} and {FD_RESOLUTIONS[-1]}", extrapolated),
):
    print(f"{name:>40} {nu:8.4f} {100 * (nu / published[0] - 1):+8.4f}% "
          f"{vrms:9.4f} {100 * (vrms / published[1] - 1):+8.4f}%")

assert abs(gadopt_vrms / published[1] - 1) < 1e-4 and abs(gadopt_nu / published[0] - 1) < 0.01
assert np.all(np.abs(extrapolated / published - 1) < 2e-4)

# %% [markdown]
# G-ADOPT's RMS velocity matches the benchmark to six figures on a 40×40 mesh.
# Its Nusselt number, a gradient taken at the boundary, is 0.7% high at this
# resolution. The T06 model's best single run is 0.1% out in velocity and 0.2%
# in heat flux, and its extrapolation is within a few parts in a million of
# both.
#
# Two numbers can agree by accident. A stronger test is to compare the
# solutions themselves: sample the finite-element temperature and velocity at
# the cell centres of each T06 grid and look at the difference everywhere.

# %%
print(f"{'cells':>6} {'largest difference in T':>24} {'in speed':>10} {'(fastest flow)':>15}")
worst = []
for n, m in fd.items():
    Xc, Zc = np.meshgrid(m.x, m.z)                       # z is depth, y is height
    here = PointEvaluator(mesh, np.column_stack([Xc.ravel(), 1.0 - Zc.ravel()]),
                          tolerance=1e-8)
    T_there = np.asarray(here.evaluate(T_fe)).reshape(n, n)
    u_there = np.asarray(here.evaluate(u_fe)).reshape(n, n, 2)
    dT = m.T - T_there
    dspeed = np.hypot(m.vxc - u_there[..., 0], m.vzc + u_there[..., 1])
    worst.append(np.abs(dT).max())
    print(f"{n:6d} {worst[-1]:24.4f} {dspeed.max():10.2f} "
          f"{np.hypot(*np.moveaxis(u_there, -1, 0)).max():15.1f}")

assert worst[-1] < 1e-3 and all(a / b > 3 for a, b in zip(worst, worst[1:]))

scale = float(np.abs(dT).max())
fig = plotting.field_panel(
    dT, m.x, m.z, kind="temperature_anomaly",
    label="temperature, T06 model minus G-ADOPT", unit="non-dimensional",
    series=[-scale, scale, scale / 25],
    xlabel="x", ylabel="depth", width_cm=12.0,
)
fig.show()

# %% [markdown]
# On the finest grid the two temperature fields differ by less than a
# thousandth of the temperature drop across the box at every point, and the
# velocities by about one part in a thousand of the fastest flow. The
# difference falls by about four each time the T06 grid is refined while the
# G-ADOPT solution stays as it is, so nearly all of it is the error of the T06
# model, and the finite-element field is the more accurate of the two at these
# resolutions. The map shows where that error sits: against the side walls,
# in the rising plume and the sinking one, just after each has left the
# boundary layer that feeds it.
#
# Two independent discretisations agreeing point by point is stronger evidence
# than either matching a number in a table.
#
# ## 5. So was it worth it?
#
# For *this* problem, no. A steady box at Ra = 1e4 is what the Part 1 code is
# for, and that code needs no container.
#
# The case for G-ADOPT is what the rest of the suite does with it, none of
# which is reasonable to write yourself:
#
# * **MPI**: the same script on one core or several hundred (T08);
# * **visco-plastic rheology**, with the nonlinear solves it needs (T09, T10,
#   T12, T13);
# * **a free surface** that the model's own stresses deform (T11);
# * **a cylindrical annulus**: the curvature of the mantle without the cost of
#   3-D (T14), driven at its surface by a plate reconstruction (T15);
# * **crust that thickens, floats, melts and breaks along old faults** (T17–T19,
#   T21).
#
# And it can be made fast. The base case takes close to three minutes here, for
# 1233 steps; T08 finds a way to solve the same equations more than ten times
# faster.
#
# ## Extend this
#
# * Raise the mesh to 80×80 in a copy of `base_case.py` and time it. How does
#   the cost scale, compared with the direct sparse solve of T04? What happens
#   to the Nusselt number?
# * Sample onto a deliberately coarse lattice (`SAMPLE_N = 21`) and overlay the
#   contours on the fine version. What did the sampling throw away?
# * In section 4, compare with the T06 model at 128 cells, a run of about ten
#   minutes. Does the difference keep falling by four, or does it level off?
#   What would levelling off tell you about the 40×40 finite-element solution?
#
# **Next:** T08 makes this model fast, first with a better solver and then with more
# cores.
#
# ## References
#
# Blankenbach, B., Busse, F., Christensen, U., Cserepes, L., Gunkel, D.,
# Hansen, U., Harder, H., Jarvis, G., Koch, M., Marquart, G., Moore, D., Olson,
# P., Schmeling, H., & Schnaubelt, T. (1989). A benchmark comparison for mantle
# convection codes. *Geophysical Journal International*, 98(1), 23–38.
# https://doi.org/10.1111/j.1365-246X.1989.tb05511.x
#
# Davies, D. R., Kramer, S. C., Ghelichkhan, S., & Gibson, A. (2022). Towards
# automatic finite-element methods for geodynamics via Firedrake.
# *Geoscientific Model Development*, 15, 5127–5166.
# https://doi.org/10.5194/gmd-15-5127-2022
#
# Ghelichkhan, S., Gibson, A., Davies, D. R., Kramer, S. C., & Ham, D. A.
# (2024). Automatic adjoint-based inversion schemes for geodynamics:
# reconstructing the evolution of Earth's mantle in space and time.
# *Geoscientific Model Development*, 17, 5057–5086.
# https://doi.org/10.5194/gmd-17-5057-2024
#
# Rathgeber, F., Ham, D. A., Mitchell, L., Lange, M., Luporini, F., McRae, A.
# T. T., Bercea, G.-T., Markall, G. R., & Kelly, P. H. J. (2016). Firedrake:
# automating the finite element method by composing abstractions. *ACM
# Transactions on Mathematical Software*, 43(3), 24.
# https://doi.org/10.1145/2998441
#
# Taylor, C., & Hood, P. (1973). A numerical solution of the Navier–Stokes
# equations using the finite element technique. *Computers & Fluids*, 1(1),
# 73–100. https://doi.org/10.1016/0045-7930(73)90027-3
