# %% [markdown]
# # T22 — Convection in three dimensions: columns, sheets and drops
#
# **Part 6, the third dimension.**
#
# Every model so far has been a slice. A plume in a slice looks like a stalk with a head,
# but the equations of a slice say that whatever it shows goes on for ever, towards the
# reader and away from him. It is a wall. Slabs are a little like walls. Plumes are not,
# and which of the two a hot or a cold current turns into can only be seen in a model that
# is free to choose.
#
# Three dimensions usually mean a large computer. Here they mean a laptop and NumPy,
# because the notebook gives one thing up: the viscosity may change with depth, but not
# sideways. The flow then falls apart into waves that can be found one by one, and a box of
# 300 000 cells takes a fortieth of a second for a timestep. That is enough to watch cold
# sheets close around hot columns, to see a mantle without a hot floor rain cold drops,
# and to find out what turns the drops into something like slabs.
#
# ## Learning objectives
#
# 1. Explain why a viscosity that depends on depth alone splits a three-dimensional flow
#    into many small problems, and say what the trick costs.
# 2. Check a three-dimensional model against a two-dimensional one and against a benchmark.
# 3. Tell sheets from columns by a number, and say from which boundary each has come.
# 4. Show what heating from within and a stiff lower mantle do to the pattern.
# 5. Say what a vertical slice through a three-dimensional structure can and cannot tell.
#
# ## Prerequisites and runtime
#
# * T06 (convection) and T08 (solvers).
# * Runs in
#   [the conda environment](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-conda-environment): NumPy, SciPy and pyGMT.
# * **Runtime: about 4 minutes** on two cores.

# %%
# === USER CONFIGURATION ===
CELLS, LAYERS = 96, 32    # cells along x and y of the wide boxes, and down
SIDE = 4.0                # length and width of these boxes; their depth is 1, the mantle's 2890 km
RA = 3e5                  # Rayleigh number, with the viscosity of the upper mantle
STIFF, BELOW = 30.0, 0.23     # the lower mantle is this much stiffer, below this depth (660 km)
HEATING = 10.0            # heat made in the volume, enough for ten times the flux of conduction
SEED = 0                  # of the noise that the runs start from

# %%
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib.pyplot as plt
import pygmt
from scipy import ndimage

sys.path.insert(0, "..")
from geodynkit import plotting, stokes
from geodynkit.convection3d import (BUSSE_1A, ConvectionModel3D, LayeredStokes, spectrum_by_depth,
                                    wall_refined_faces)

# %% [markdown]
# ## 1. One wave at a time
#
# Lay a ripple of temperature over a layer, $\cos k_x x\,\cos k_y y$, and ask how the layer
# flows. If every horizontal plane has one viscosity, nothing in the layer can turn this
# ripple into another. The flow is the same ripple, and only its strength at each depth is
# left to find. With a prime for the derivative with depth, the vertical velocity $w$ obeys
#
# $$4\,(\eta w')' - (\eta s)'' - k^2\,\eta s = Ra\,T, \qquad
#   s = w + \frac{w''}{k^2}, \qquad k^2 = k_x^2 + k_y^2 .$$
#
# On a grid that is a matrix with five diagonals. So a timestep takes three moves. A cosine
# transform splits the temperature into its ripples. The column problem is solved for each
# of them; the matrices never change, so they are factorised once, as in T08. A second
# transform puts the flow together again. `geodynkit.convection3d.LayeredStokes` does this on
# the staggered cells of T04, so that what flows into a cell flows out of it, to rounding.
#
# The side walls come with the cosines. They are mirrors: nothing goes through them, and
# they do not drag.
#
# If a field does not vary along $y$, the box is nothing but a slice, and the flow has to be
# that of T04's solver.

# %%
faces = wall_refined_faces(LAYERS)
rng = np.random.default_rng(1)
T = rng.random((LAYERS, 48))
vx, vz, _ = stokes.solve_stokes(stokes.StokesGrid(48, LAYERS, 1.5, 1.0), np.ones(T.shape), -RA * T, gz=1.0)
u, v, w = LayeredStokes(48, 6, faces, 1.5, 0.5).solve(RA * np.repeat(T[:, None, :], 6, axis=1))
apart = max(np.abs(u - vx[:, None, :]).max(), np.abs(w - vz[:, None, :]).max()) / np.abs(vx).max()
print(f"the box and the slice differ by {apart:.0e} of the largest velocity")
assert apart < 1e-10

print(f"\n{'cells':>15} {'unknowns':>11} {'factorise':>10} {'solve':>8}")
for n in (32, 64, 96, 128):
    field = rng.random((LAYERS, n, n))
    began = time.perf_counter()
    flow = LayeredStokes(n, n, faces, SIDE, SIDE)
    marks = [time.perf_counter()]
    for _ in range(5):
        flow.solve(field)
        marks.append(time.perf_counter())
    print(f"{n:>4} x {n:>3} x {LAYERS} {4 * field.size:11,d} {marks[0] - began:8.2f} s {1e3 * min(np.diff(marks)):5.0f} ms")

# %% [markdown]
# Two million unknowns, three velocities and a pressure for each cell, in about a fiftieth of a
# second. T08 needed several times as long for the 49 000 of a small cube, factorised once.
#
# ## 2. A benchmark, and a second answer
#
# Busse et al. (1994) compared the three-dimensional codes of their time, as Blankenbach et al.
# (1989) had compared those for slices. Their first case is steady convection between rigid
# plates at $Ra = 30\,000$, in a box 1.0079 long, 0.6283 wide and 1 high. Eight codes solved it,
# and the best estimate of the Nusselt number is good to 5 in the fourth decimal. Two grids and
# one extrapolation, as in T06:

# %%
B = BUSSE_1A


def small_box(n, along_x, along_y):
    """The box of the benchmark on n layers, started from a ripple along x and one along y."""
    box = ConvectionModel3D(n, round(0.625 * n), n, B["Ra"], B["length"], B["width"], bc="no-slip")
    ripples = (along_x * np.cos(np.pi * box.x / box.length)[None, :]
               + along_y * np.cos(np.pi * box.y / box.width)[:, None])
    box.restart(box.z[:, None, None] + np.sin(np.pi * box.z)[:, None, None] * ripples)
    box.run(tol=1e-3)                          # until no cell warms or cools faster than this
    return box


def at_the_corner(plane, far):
    """The value of a plane at x = 0, and y = 0 or, if `far`, at the other end of y."""
    edge = 1.125 * plane[:, 0] - 0.125 * plane[:, 1]        # a mirror: the field is even about it
    return 1.125 * edge[-1] - 0.125 * edge[-2] if far else 1.125 * edge[0] - 0.125 * edge[1]


def measure(box):
    T, up = box.plane("T", 0.5), -box.plane("vz", 0.5)
    return np.array([box.nusselt(), box.v_rms(), at_the_corner(up, False), at_the_corner(up, True),
                     at_the_corner(T, False), at_the_corner(T, True)])


with ThreadPoolExecutor(2) as pool:            # two runs side by side
    fine, other = pool.map(lambda start: small_box(32, *start), [(0.2, 0.05), (0.05, 0.2)])
coarse = small_box(16, 0.2, 0.05)
extrapolated = measure(fine) + (measure(fine) - measure(coarse)) / 3.0
names = ("Nusselt number", "v_rms", "w at the first corner", "w at the second", "T at the first corner", "T at the second")
published = [B[key] for key in ("Nu", "v_rms", "w_00", "w_0b", "T_00", "T_0b")]
print(f"{'':>22} {'16 layers':>10} {'32 layers':>10} {'extrapolated':>13} {'published':>10} {'apart':>8}")
for name, a, b, best, theirs in zip(names, measure(coarse), measure(fine), extrapolated, published):
    print(f"{name:>22} {a:10.4f} {b:10.4f} {best:13.4f} {theirs:10.4f} {100 * (best / theirs - 1):+7.2f} %")
    assert abs(best / theirs - 1.0) < 0.01
assert abs(extrapolated[0] / published[0] - 1.0) < 1e-3
print(f"\nthe other start: Nusselt number {other.nusselt():.4f}, v_rms {other.v_rms():.4f}")
assert other.nusselt() > 1.01 * fine.nusselt()

# %%
fig = plotting.blocks([fine.T, other.T], fine.x, fine.y, fine.z, lid=0.5, walls=(0, 1), series=[0, 1, 0.02],
                      stamps=["a  ripple along x first", "b  ripple along y first"], columns=2,
                      width_cm=5.5, height_cm=3.6)
fig.show()

# %% [markdown]
# The upper half of both boxes has been taken off. (a) is the benchmark: rock rises along the
# side $x = 0$ and sinks along the opposite one, most strongly at two corners. It is a roll with
# a weaker roll across it. (b) has the same size, the same Rayleigh number, the same everything
# but the start, and it has settled into a roll that lies the other way. Both are
# steady, both solve the equations, and they do not carry the same heat. Frick et al. (1983)
# found up to four such solutions for one box.
#
# In two dimensions the choice was hidden. A slice has decided it before the model runs.
#
# ## 3. Left alone
#
# Now a box four times as wide and long as deep, heated from below, that starts from noise
# and may choose. Two more models run beside it, for sections 4 and 5: NumPy lets go of
# Python's lock while it works on an array, so a thread for each core is all it takes.

# %%
def upper_and_lower(z):
    """Viscosity: 1 in the upper mantle, STIFF in the lower."""
    return np.where(z > BELOW, STIFF, 1.0)


def three_times(z):
    """One viscosity for the whole mantle, between those two."""
    return np.full_like(z, 3.0)


within = dict(heating=HEATING, heat_from_below=False)
CASES = {"below": (0.04, {}), "within": (0.06, dict(viscosity=three_times, **within)),
         "layered": (0.06, dict(viscosity=upper_and_lower, **within))}


def wide_box(case):
    until, options = CASES[case]
    box = ConvectionModel3D(CELLS, CELLS, LAYERS, RA, SIDE, SIDE, refine=4.0, seed=SEED, **options)
    if "heating" in options:                   # start near the temperature that they come to
        box.restart(0.6 + 0.01 * np.random.default_rng(SEED).uniform(-1.0, 1.0, box.T.shape))
    began = time.perf_counter()
    box.run(until=until)
    return box, time.perf_counter() - began


with ThreadPoolExecutor(2) as pool:
    runs = dict(zip(CASES, pool.map(wide_box, CASES)))
box = {case: run[0] for case, run in runs.items()}
print(f"{'':>9} {'steps':>6} {'seconds':>8} {'heat flow, top':>15} {'bottom':>7} {'mean T':>7} {'v_rms':>6}")
for case, (b, seconds) in runs.items():
    print(f"{case:>9} {b.step:6d} {seconds:8.0f} {b.nusselt():15.1f} {b.nusselt('bottom'):7.1f} {b.T.mean():7.2f} {b.v_rms():6.0f}")
    assert -0.02 < b.T.min() and b.T.max() < 1.02
x, y = box["below"].x, box["below"].y

# %%
b = box["below"]
fig = plotting.blocks([b.T], x, y, b.z, lid=0.1, walls=(0, 1), series=[0, 1, 0.02], width_cm=12)
fig.show()

# %% [markdown]
# The top tenth has been lifted off. Cold rock leaves the upper boundary in sheets, and the
# sheets meet and close a net. Hot rock arrives in the middle of its meshes, in columns.
# Bercovici et al. (1989) found the same in a spherical mantle, and Cserepes (1993) in a box
# whose viscosity grows with depth: a net of sinking sheets around separate plumes.
#
# So is cold rock made for sheets and hot rock for columns? Look at three depths.

# %%
DEPTHS = (0.1, 0.5, 0.9)


def pieces(plane, sign):
    """Pieces of a plane that are more than a standard deviation too hot (+1) or too cold (-1).

    Returns how many there are and the length of the longest, in depths of the box.
    """
    apart = sign * (plane - plane.mean()) > plane.std()
    label, count = ndimage.label(apart, structure=np.ones((3, 3)))
    spacing = SIDE / CELLS
    size = ndimage.sum(apart, label, range(1, count + 1)) * spacing**2
    length = [spacing * np.hypot(r.stop - r.start, c.stop - c.start) for r, c in ndimage.find_objects(label)]
    large = [d for d, s in zip(length, size) if s > 0.01]          # leaves out specks
    return len(large), max(large, default=0.0)


print(f"{'':>9} {'depth':>6} {'cold pieces':>12} {'longest':>8} {'hot pieces':>11} {'longest':>8}")
found = {}
for case, b in box.items():
    for depth in DEPTHS:
        found[case, depth] = cold, hot = [pieces(b.plane("T", depth), sign) for sign in (-1, 1)]
        print(f"{case:>9} {depth:6.1f} {cold[0]:12d} {cold[1]:8.1f} {hot[0]:11d} {hot[1]:8.1f}")
corner_to_corner = SIDE * np.sqrt(2)
(cold, hot), (cold_below, hot_below) = found["below", 0.1], found["below", 0.9]
assert cold[1] > 0.75 * corner_to_corner and hot[1] < 0.5 * corner_to_corner
assert hot_below[1] > 0.7 * corner_to_corner and cold_below[1] < 0.5 * corner_to_corner

fig = pygmt.Figure()
pygmt.makecpt(cmap="SCM/roma", series=[0, 1, 0.02], reverse=True)
for i, depth in enumerate(DEPTHS):
    if i:
        fig.shift_origin(xshift="5.4c")
    fig.grdimage(plotting.to_grid(box["below"].plane("T", depth), x, y), region=[0, SIDE, 0, SIDE],
                 projection="X4.9c/4.9c", cmap=True, frame=["WSne" if i == 0 else "wSne", "xa1+lx", "ya1+ly"])
    fig.text(x=0, y=SIDE, text=f"{'abc'[i]}  depth {depth}", justify="LB", offset="0c/0.15c", no_clip=True,
             font="11p,Helvetica-Bold")
fig.shift_origin(xshift="-5.4c")
fig.colorbar(position="JBC+w8c/0.35c+h+o0c/1.3c", frame="xaf+ltemperature")
fig.show()

# %% [markdown]
# Near the top (a) the cold rock is in one piece, from corner to corner, and the hot rock in a
# handful of short ones. Near the bottom (c) it is the other way round. **Rock leaves its own
# boundary in sheets and arrives at the other in columns.** The sheets thin and tear on the way,
# and what is left of them gathers at the points where they met.
#
# In this box hot and cold are mirror images of each other. In the Earth they are not. Three
# things break the symmetry. The mantle is a shell, and its floor has less than a third of the
# area of its top. Slabs are stiff, and stay sheets where the ones here have fallen to pieces.
# And most of the heat does not come from below.
#
# ## 4. A mantle that heats itself
#
# The Earth gives off 47 TW (Davies & Davies, 2010), and some 15 of them come out of the core
# (Frost et al., 2022). Most of the rest is made by radioactive decay on the spot, or left over
# from hotter days. The second model goes all the way: its floor is insulated, and all of its
# heat is made inside.
#
# It has one viscosity, three times that of the first model. The third model is heated in the
# same way, but its viscosity steps up thirtyfold at a depth of 660 km. In the Earth the lower
# mantle is taken to be some 10 to 100 times as viscous as the upper (Liu et al., 2021). The
# two models are chosen to be equally vigorous: they give off about the same heat, are about
# equally hot and equally fast (table above). What is different between them is the doing of
# the step.

# %%
warm = max(box[case].T.max() for case in ("within", "layered"))
fig = plotting.blocks([box[case].T for case in ("within", "layered")], x, y, box["within"].z, lid=0.1,
                      series=[0, warm, 0.02 * warm], stamps=["a  one viscosity", "b  stiff lower mantle"],
                      columns=2, width_cm=5.0, gap_cm=0.4)
fig.show()

# %% [markdown]
# **Without a hot floor there are no plumes.** Hot rock rises everywhere between the cold
# currents, slowly, and no hotter than its surroundings. It is pushed up by what comes down.
# The mantle under mid-ocean ridges is thought to rise like this (Bercovici et al., 1989).
#
# And in (a) there is no net any more. The cold boundary layer lets go in drops, some
# eighteen of them, each a column of its own. A mantle with one viscosity that heated itself
# would have nothing like a slab.
#
# In (b) the slabs are back. One stiff layer below, and the drops have joined up into
# sheets that run from one side of the box to the other.
#
# ## 5. What the stiff layer does
#
# The spectrum puts a number to it. It says how much the temperature varies at each
# wavelength, which the cosine transform of section 1 gives for nothing.

# %%
fig, a = plt.subplots(figsize=(4.9, 2.7))
peak = {}
for case, label, colour in (("within", "one viscosity", "C3"), ("layered", "stiff lower mantle", "C0")):
    b = box[case]
    wavelength, amplitude = spectrum_by_depth(b.T, SIDE, SIDE, bands=14)
    whole = np.sqrt(b.flow.dz @ amplitude**2)              # averaged over the depth of the box
    peak[case] = wavelength[whole.argmax()]
    a.semilogx(wavelength, whole / whole.max(), "o-", color=colour, ms=4, label=label)
    print(f"{label:>19}: strongest near a wavelength of {peak[case]:.1f} depths, or {2890 * peak[case]:5.0f} km")
a.set(xlabel="wavelength (depths of the box)", ylabel="variation of temperature\n(largest = 1)", ylim=(0, 1.08))
a.set_xticks([0.1, 0.2, 0.5, 1, 2, 5], labels=["0.1", "0.2", "0.5", "1", "2", "5"])
a.minorticks_off()
a.grid(alpha=0.3)
a.legend(frameon=False, loc="upper left")
plotting.finish(fig)
assert peak["layered"] > 2.5 * peak["within"]
assert found["within", 0.1][0][0] > 10 and found["layered", 0.1][0][1] > 0.9 * corner_to_corner

# %% [markdown]
# The step in viscosity makes the pattern three times as wide. Bunge et al. (1996, 1997) found
# this in a spherical mantle at a much higher Rayleigh number, with the same factor of thirty: long
# straight downwellings where there had been points, and a "red" spectrum, one that is
# strongest at long wavelengths, as that of the real mantle is in seismic tomography.
#
# Why does it do that? Moving sideways costs next to nothing in the soft layer, so rock can
# travel far before it turns down, and cells grow wide (Lenardic et al., 2006). The Earth has
# a second reason for wide cells: its plates are thousands of kilometres long, whatever the mantle
# under them prefers.
#
# ## 6. What a slice leaves out
#
# Back to the first model, and to where the suite has been until now. Cut it along $y$ in three
# places.

# %%
b = box["below"]
depths = np.linspace(0.0, 1.0, 101)
middle = b.plane("T", 0.5)
hot = middle > middle.mean() + 2 * middle.std()            # what a plume is at mid-depth
through = hot.sum(axis=1)                                   # cells of each slice that are in one
cold = (middle < middle.mean() - middle.std()).sum(axis=1)
cuts = {"through a plume": int(through.argmax()),
        "along a sheet": int(cold.argmax()),
        "through neither": int((through + cold).argmin())}
along = np.linspace(0.0, SIDE, 401)
fig = plotting.field_stack([b.slice(y[j], depths, along) for j in cuts.values()], along, depths,
                           stamps=[f"{letter}  {name}, y = {y[j]:.2f}" for letter, (name, j) in zip("abc", cuts.items())],
                           series=[0, 1, 0.02], xlabel="x", ylabel="depth", stamp_colour="black")
fig.show()
print(f"slices without anything hot at mid-depth: {100 * np.mean(through == 0):.0f} % along x, "
      f"{100 * np.mean(~hot.any(axis=0)):.0f} % along y")
assert np.mean(through == 0) > 0.3

# %% [markdown]
# Three slices of one flow. (a) runs through a plume, and shows it wider than it is, because it
# is not round. (b) shows a cold region that looks as wide as the mantle is deep, and is a thin
# sheet seen from its flat side. (c) shows some faint threads and nothing that one would call a
# plume. That is not a rare misfortune: more than half of all slices through this box miss
# every plume in it.
#
# A cross-section through a tomographic model of the mantle is a slice like these. Before calling
# something in it wide, or absent, turn it by ninety degrees.
#
# ## 7. What was given up
#
# Cold rock is stiffer than warm rock, by many powers of ten, and that is why the Earth
# has plates and slabs that last. Here a cold sheet is as soft as what is around it.
# Let the viscosity follow the temperature and the ripples start to talk to each other: every
# product of viscosity and strain rate mixes them. The columns of section 1 then become one
# system, and T08 has shown what that costs, three to four seconds a step for a cube of twelve
# cells a side. The global model of Davies et al. (2022), driven by plates and with a viscosity that
# follows temperature, depth and strain rate, kept 1344 processors busy for almost four days.
#
# ## Extend this
#
# * Start the first model from other noise (`SEED = 1` to 4), at `RA = 3e5` and at `1e5`. What do
#   all of the runs have in common, and what does not come back? At which of the two do some of
#   them make rolls instead of cells?
# * Put a hot floor back under the layered mantle and halve the heating (`heating=5.0`,
#   `heat_from_below=True`). How many plumes are there now, and how much of the heat do they
#   bring?
# * Put a soft layer into the mantle with one viscosity, ten times softer than the upper mantle
#   and between the depths of 0.05 and 0.12, like an asthenosphere. Does that make sheets as well,
#   and wide cells?
# * Slow the convection down until it stops. Between free-slip plates a layer begins to convect at
#   $Ra = 657.5$ (Rayleigh, 1916). Run a box of 16 by 4 by 32 cells with `length=np.sqrt(2)` and
#   `width=0.4` to a time of 2, at 640 and at 680, and watch `v_rms`.
#
# **Next:** this is the last notebook. The models to go on with are G-ADOPT's own: its
# [tutorials](https://gadopt.org) have convection in a cube and in a sphere.
#
# ## References
#
# Bercovici, D., Schubert, G., & Glatzmaier, G. A. (1989). Three-dimensional spherical models of
# convection in the Earth's mantle. *Science*, 244(4907), 950–955.
# https://doi.org/10.1126/science.244.4907.950
#
# Blankenbach, B., Busse, F., Christensen, U., Cserepes, L., Gunkel, D., Hansen, U., Harder, H.,
# Jarvis, G., Koch, M., Marquart, G., Moore, D., Olson, P., Schmeling, H., & Schnaubelt, T. (1989). A
# benchmark comparison for mantle convection codes. *Geophysical Journal International*, 98(1),
# 23–38. https://doi.org/10.1111/j.1365-246X.1989.tb05511.x
#
# Bunge, H.-P., Richards, M. A., & Baumgardner, J. R. (1996). Effect of depth-dependent viscosity on
# the planform of mantle convection. *Nature*, 379, 436–438. https://doi.org/10.1038/379436a0
#
# Bunge, H.-P., Richards, M. A., & Baumgardner, J. R. (1997). A sensitivity study of three-dimensional
# spherical mantle convection at 10⁸ Rayleigh number: Effects of depth-dependent viscosity, heating
# mode, and an endothermic phase change. *Journal of Geophysical Research*, 102(B6), 11991–12007.
# https://doi.org/10.1029/96JB03806
#
# Busse, F. H., Christensen, U., Clever, R., Cserepes, L., Gable, C., Giannandrea, E., Guillou, L.,
# Houseman, G., Nataf, H.-C., Ogawa, M., Parmentier, M., Sotin, C., & Travis, B. (1994). 3D convection
# at infinite Prandtl number in Cartesian geometry: A benchmark comparison. *Geophysical &
# Astrophysical Fluid Dynamics*, 75(1), 39–59. https://doi.org/10.1080/03091929408203646
#
# Cserepes, L. (1993). Effect of depth-dependent viscosity on the pattern of mantle convection.
# *Geophysical Research Letters*, 20(19), 2091–2094. https://doi.org/10.1029/93GL02063
#
# Davies, D. R., Kramer, S. C., Ghelichkhan, S., & Gibson, A. (2022). Towards automatic
# finite-element methods for geodynamics via Firedrake. *Geoscientific Model Development*, 15(13),
# 5127–5166. https://doi.org/10.5194/gmd-15-5127-2022
#
# Davies, J. H., & Davies, D. R. (2010). Earth's surface heat flux. *Solid Earth*, 1(1), 5–24.
# https://doi.org/10.5194/se-1-5-2010
#
# Frick, H., Busse, F. H., & Clever, R. M. (1983). Steady three-dimensional convection at high Prandtl
# numbers. *Journal of Fluid Mechanics*, 127, 141–153. https://doi.org/10.1017/S0022112083002669
#
# Frost, D. A., Avery, M. S., Buffett, B. A., Chidester, B. A., Deng, J., Dorfman, S. M., Li, Z., Liu, L.,
# Lv, M., & Martin, J. F. (2022). Multidisciplinary constraints on the thermal-chemical boundary between
# Earth's core and mantle. *Geochemistry, Geophysics, Geosystems*, 23(3), e2021GC009764.
# https://doi.org/10.1029/2021GC009764
#
# Lenardic, A., Richards, M. A., & Busse, F. H. (2006). Depth-dependent rheology and the horizontal
# length scale of mantle convection. *Journal of Geophysical Research*, 111, B07404.
# https://doi.org/10.1029/2005JB003639
#
# Liu, H., Gurnis, M., & Leng, W. (2021). Constraints on mantle viscosity from slab dynamics. *Journal
# of Geophysical Research: Solid Earth*, 126(8), e2021JB022329. https://doi.org/10.1029/2021JB022329
#
# Rayleigh, Lord (1916). On convection currents in a horizontal layer of fluid, when the higher
# temperature is on the under side. *Philosophical Magazine*, 32(192), 529–546.
# https://doi.org/10.1080/14786441608635602
