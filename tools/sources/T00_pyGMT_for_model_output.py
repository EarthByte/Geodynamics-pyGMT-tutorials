# %% [markdown]
# # T00 — pyGMT for geodynamic model output
#
# **Part 1, the numerical ladder.** First notebook of the suite.
#
# Most model output is plotted with ParaView, matplotlib or MATLAB. The Generic
# Mapping Tools (Wessel et al., 2019) are known for maps of the real Earth, but
# what makes a good map makes a good picture of a model too: true proportions,
# colour maps made for science and lettering that is fit for print. pyGMT (Tian
# et al., 2026) opens them to Python, the language that the models are written in.
# This notebook sets out the vocabulary: every idiom the rest of the suite
# depends on.
#
# ## Learning objectives
#
# By the end you will be able to:
#
# 1. turn a NumPy array from any solver into something GMT will draw;
# 2. set up a Cartesian depth section with **depth increasing downwards**;
# 3. overlay contours, velocity arrows and streamlines;
# 4. choose a defensible colour map;
# 5. explain where pyGMT is the wrong tool, and use matplotlib there instead;
# 6. finish a figure the way every notebook here does: no title, lettered
#    panels, and lettering that has been checked for size and collisions.
#
# ## Prerequisites and runtime
#
# * NumPy and basic Python. No geodynamics is needed yet: the fields here are analytic.
# * Runs in
#   [the conda environment](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-conda-environment): NumPy, SciPy and pyGMT.
# * **Runtime: about 10 seconds.**

# %%
# === USER CONFIGURATION ===
BOX_X_KM = 1000.0     # model box width
BOX_Z_KM = 400.0      # model box depth
NX, NZ = 201, 81      # grid for the synthetic field
ARROW_EVERY = 12      # decimation stride for velocity arrows
FIG_WIDTH_CM = 15.0

# %%
import sys
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import pygmt

sys.path.insert(0, "..")
import geodynkit
from geodynkit import plotting

print(f"python   {sys.version.split()[0]}")
print(f"numpy    {np.__version__}")
print(f"xarray   {xr.__version__}")
print(f"pygmt    {pygmt.__version__}")
print(f"geodynkit {geodynkit.__version__}")

# %% [markdown]
# ## 1. A synthetic model output
#
# Everything in this notebook works on plain NumPy arrays, so it applies to
# output from *any* solver. We use an analytic field here so the notebook has no
# dependencies beyond NumPy.
#
# The convention throughout the suite is that arrays are shaped `(nz, nx)`, `x`
# is horizontal distance, and **`z` is depth, positive downwards**. Velocities
# share that frame, so `vz > 0` means sinking.
#
# The flow is a row of four convection cells taken from a stream function,
# $\psi = A\sin(kx)\sin(\pi z/H)$ with $v_x = \partial\psi/\partial z$ and
# $v_z = -\partial\psi/\partial x$, so it has no divergence and nothing crosses
# the edges of the box. It rises where the temperature field is warm, at the two
# walls and in the middle, as a convecting layer would.

# %%
x = np.linspace(0.0, BOX_X_KM, NX)
z = np.linspace(0.0, BOX_Z_KM, NZ)     # depth, 0 at the surface
X, Z = np.meshgrid(x, z)

# A conductive geotherm plus a convective perturbation.
T = (273.0 + 1350.0 * (Z / BOX_Z_KM)
     + 120.0 * np.cos(2 * np.pi * X / 500.0) * np.sin(np.pi * Z / BOX_Z_KM))

# Convection cells from a stream function, in cm/yr: up where it is warm.
k, m = 2 * np.pi / 500.0, np.pi / BOX_Z_KM      # horizontal and vertical wavenumbers
A = 2.0 / k                                     # fastest flow 2 cm/yr
vx = A * m * np.sin(k * X) * np.cos(m * Z)
vz = -A * k * np.cos(k * X) * np.sin(m * Z)

# Check both claims on the grid. The two terms of the divergence cancel to the
# accuracy of a centred difference, a part in a thousand at this spacing.
dvx_dx = np.gradient(vx, x, axis=1, edge_order=2)
dvz_dz = np.gradient(vz, z, axis=0, edge_order=2)
residual = np.abs(dvx_dx + dvz_dz).max() / np.abs(dvx_dx).max()
assert residual < 5e-3, "the flow has a divergence"
assert max(np.abs(vz[[0, -1]]).max(), np.abs(vx[:, [0, -1]]).max()) < 1e-12, \
    "flow crosses an edge of the box"

print(f"T:  {T.shape}, {T.min():.0f}–{T.max():.0f} K")
print(f"|v| max: {np.hypot(vx, vz).max():.2f} cm/yr")
print(f"divergence / velocity gradient: {residual:.1e}")

# %% [markdown]
# ## 2. NumPy → xarray → GMT
#
# GMT will not take a bare NumPy array. It wants an `xarray.DataArray` with
# coordinates, and it is particular in three ways:
#
# 1. **exactly two dimensions**: slice a 3-D array first;
# 2. **dimension order `(rows, cols)` = `(y, x)`**, the one people get wrong;
# 3. **both coordinate vectors evenly spaced.** If your mesh is stretched or
#    graded, GMT silently substitutes a uniform increment and only emits a
#    `RuntimeWarning`, so resample first.
#
# Dimension *names* are free. `lat`/`lon` are not required, which is what makes
# Cartesian box models work at all.
#
# `geodynkit.plotting.to_grid` does the conversion and raises on uneven spacing
# rather than letting GMT guess.

# %%
temp = plotting.to_grid(T, x, z, name="temperature")
print(temp.dims, temp.shape)
print("registration:", temp.gmt.registration, " gtype:", temp.gmt.gtype)

# A stretched grid is refused rather than silently redrawn on a uniform one.
z_stretched = BOX_Z_KM * (np.linspace(0, 1, NZ) ** 1.5)
try:
    plotting.to_grid(T, x, z_stretched)
except ValueError as err:
    print("\nrefused, correctly:", err)
else:
    raise AssertionError("to_grid accepted an unevenly spaced grid")

# %% [markdown]
# ## 3. Depth increasing downwards
#
# The idiom every depth section needs is not obvious from the pyGMT
# documentation: **a negative height in the projection reverses the axis.**
#
# ```
# projection = "X15c/-6c"     # 15 cm wide, 6 cm tall, y increasing DOWNWARDS
# ```
#
# The height is chosen to preserve true aspect ratio: for a 1000 × 400 km box at
# 15 cm wide, the height must be 6 cm.

# %%
region, projection = plotting.box_projection(BOX_X_KM, BOX_Z_KM, FIG_WIDTH_CM)
print(f"region     = {region}")
print(f"projection = {projection}   (negative height -> depth downwards)")

# %% [markdown]
# ## 4. Colour maps
#
# Fabio Crameri's scientific colour maps (Crameri et al., 2020) ship with GMT
# under the `SCM/` section, with no extra package needed; matplotlib needs
# `cmcrameri`. They are perceptually uniform and readable with a colour-vision
# deficiency, which the rainbow maps they replace are not.
#
# `SCM/roma` runs **red → blue with increasing value**, so temperature wants
# `reverse=True` to put hot at the red end. Reversed, the figure looks fine and
# says the opposite of what was meant.
#
# The suite's defaults are collected in `plotting.SCM`:

# %%
for field, (cmap, rev) in plotting.SCM.items():
    print(f"  {field:22s} {cmap:14s} reverse={rev}")

# %% [markdown]
# ## 5. Velocity arrows, and which way they point
#
# There is **no `pygmt.Figure.grdvector`**. No grid-in, arrows-out one-liner
# exists, so we decimate in NumPy and call `Figure.plot(style="v...")`.
#
# A vector for `style="v"` is an angle, anticlockwise from the x-axis, and a
# length. Three things need care.
#
# **The length is a *plot* length in centimetres, never a data length.** Hard-code
# a scale and you get invisible arrows for one field and absurd ones for the next.
# `plotting.quiver` derives the scale from the data so the longest arrow is a
# fixed size on the page.
#
# **The sign convention.** With a reversed y-axis, is the angle measured on the
# page or in the frame of the data? The natural reading of "plot-space angle"
# says you should negate `vz`. That is wrong: GMT measures the angle in the
# data's frame and honours the axis flip, so `atan2(vz, vx)` with `vz` positive
# downwards is right as it stands.
#
# **A vector shorter than its own head is drawn without one**, which leaves a
# tick that could point either way. The `+n` modifier shrinks the head with the
# vector instead.
#
# GMT can also take the components themselves, with the `+z` modifier and a
# scale. Given a scale in centimetres, GMT 6.5 draws those vectors 2.54 times
# too short, so `plotting.quiver` converts to angle and length itself.
#
# The check on the sign is a uniform *downward* flow, drawn below. The arrows
# must point down the page.

# %%
xt = np.array([200.0, 500.0, 800.0])
zt = np.array([100.0, 100.0, 100.0])

fig = pygmt.Figure()
fig.basemap(region=region, projection=projection, frame=plotting.box_frame())
down = np.degrees(np.arctan2(1.0, 0.0))        # vx = 0, vz = +1 (downwards): 90 degrees
fig.plot(x=xt, y=zt, style="v0.4c+e+a40+gred",
         direction=[np.full(3, down), np.full(3, 2.0)],   # each 2 cm long
         pen="1.5p,red")
fig.show()

# %% [markdown]
# ## 6. Putting it together
#
# `plotting.field_panel` assembles the standard panel: raster, contours, a
# highlighted isotherm, velocity arrows and a colourbar. Its
# `interpolation="n"` is nearest neighbour, so the figure shows the model's
# cells and not a smoothed image of them. The stamp in the corner says which
# state of the model this is; nothing in the figure says what the figure is,
# because that is the job of the text beside it.

# %%
fig = plotting.field_panel(
    T, x, z,
    kind="temperature",
    label="temperature", unit="K",
    contours=200,
    highlight=1573.0,          # a lithosphere-asthenosphere proxy isotherm
    vx=vx, vz=vz, every=ARROW_EVERY,
    stamp="t = 12.4 Myr",
    width_cm=FIG_WIDTH_CM,
)
fig.show()

# %% [markdown]
# Temperature in colour with contours every 200 K, the 1573 K isotherm in bold
# as a stand-in for the base of the lithosphere, and the flow as arrows. Read it
# against the equations: the upwelling limbs, at the walls and in the middle,
# are the warm ones, the 1573 K isotherm shallows above them, and the flow at
# the surface runs from each upwelling to the cold downwelling beside it, at 250
# and 750 km. Arrows that disagreed with the
# temperature pattern would mean the sign convention was wrong, which is what
# the check in section 5 is for.

# %% [markdown]
# ## 7. Streamlines
#
# **GMT has no streamline module.** The workaround usually suggested is to
# contour a `grdgradient` aspect angle, which contours a scalar where a vector
# was wanted. We integrate in Python instead and plot the polylines, here in
# white over the temperature field.

# %%
fig = pygmt.Figure()
pygmt.makecpt(cmap="SCM/roma", series=[T.min(), T.max(), 25], reverse=True)
fig.grdimage(grid=temp, region=region, projection=projection, cmap=True)
n_seg = plotting.streamlines(fig, x, z, vx, vz, density=1.2, pen="0.6p,white")
fig.basemap(frame=plotting.box_frame())     # last, so no streamline covers the frame
fig.colorbar(position="JBC+w12c/0.4c+h+o0c/1.4c", frame=["xaf+ltemperature", "y+lK"])
fig.show()
print(f"{n_seg} streamline segments, integrated in Python")

# %% [markdown]
# ## 8. Where pyGMT is the wrong tool
#
# pyGMT is excellent for fields, sections and animations: publication-grade
# typography, Crameri colour maps built in, and the same vocabulary as
# command-line GMT. It is awkward for scalar diagnostics. Log axes, twin axes
# and insets are all possible, but the `-B` syntax fights you.
#
# **The policy for this suite: fields and sections in pyGMT, scalar diagnostics
# in matplotlib** (Hunter, 2007). Both libraries are in `environment.yml` for
# that reason, and the EarthByte GPlately-pyGMT suite does the same.
#
# The figure below is the kind matplotlib is for: profiles down three columns of
# the model, and a viscosity that spans five orders of magnitude and needs a
# logarithmic axis. The viscosity is an illustration, a decade for every 150 K
# with a ceiling of 10$^{25}$ Pa s.
#
# It also shows how every line plot in the suite is finished.
#
# * **No title.** What a figure shows is said in the text beside it, as a
#   journal's caption would say it. The artwork keeps the labels that identify
#   the data.
# * **Lettered panels.** `plotting.letter(ax)` puts **a**, **b**, ... above the
#   top-left corner of each panel, so the text can refer to them.
# * **Colours that everybody can tell apart.** About one man in twelve does not tell
#   red from green as others do. To some of them matplotlib's green is the same as
#   its red, to others the same as its orange. `geodynkit.plotting` replaces the
#   colours of its lines by five that stay apart for all readers.
# * **Checked lettering.** `plotting.finish(fig)` lays the figure out and then
#   refuses to show it if any lettering is under 7 pt, sits on top of other
#   lettering or has a curve running through it. All three are easy to produce and
#   easy to miss by eye.

# %%
columns = {"through an upwelling": (500.0, "C3"), "horizontal mean": (None, "k"),
           "through a downwelling": (250.0, "C0")}

fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
for name, (where, colour) in columns.items():
    profile = T.mean(axis=1) if where is None else T[:, np.argmin(np.abs(x - where))]
    viscosity = np.minimum(1e21 * 10.0 ** (-(profile - 1573.0) / 150.0), 1e25)
    ax[0].plot(profile, z, color=colour, label=name)
    ax[1].semilogx(viscosity, z, color=colour)
ax[0].invert_yaxis()
ax[0].set(xlabel="temperature (K)", ylabel="depth (km)")
ax[1].set(xlabel="viscosity (Pa s)")
ax[0].legend(fontsize=9, frameon=False)
for a in ax:
    a.grid(alpha=0.3)
plotting.letter(ax)
plotting.finish(fig)

# %% [markdown]
# Panel **a** has the three geotherms, 120 K apart at mid-depth where the
# perturbation is largest; panel **b** turns them into viscosity, where the same
# 120 K is most of a decade.
#
# Other limitations of pyGMT that later notebooks meet:
#
# | Limitation | What to do |
# |---|---|
# | No `grdvector` wrapper | decimate + `plot(style="v")`, as above |
# | No streamlines | integrate in Python (section 7) |
# | No `contourf` | `grdimage` with a discrete CPT + `grdcontour` overlay |
# | No unstructured/FEM mesh rendering | resample to a regular grid first — notebook T07 does this for a real finite-element solution |
# | Graded meshes rejected | resample; `to_grid` will tell you |
# | Large marker swarms are slow | subsample, or bin to a grid |

# %% [markdown]
# ## 9. Animations
#
# **Do not use the GMT `movie` module.** It takes its main script in sh, bash,
# csh or bat and not in Python, and it needs FFmpeg or GraphicsMagick on
# `PATH`, which ends platform independence.
#
# Loop in Python, save PNG frames, stitch with imageio or ffmpeg. Frame
# generation parallelises with `multiprocessing`. Use **processes, not
# threads**: a GMT session belongs to its process. The film at the top of the
# [README](../README.md) is made in this way, and
# [`tools/film.py`](../tools/film.py) is a script that you can copy.

# %%
import os
import time

t0 = time.time()
frames = []
for k, phase in enumerate(np.linspace(0, np.pi, 3)):
    Tk = (273.0 + 1350.0 * (Z / BOX_Z_KM)
          + 120.0 * np.cos(2 * np.pi * X / 500.0 + phase)
          * np.sin(np.pi * Z / BOX_Z_KM))
    f = plotting.field_panel(Tk, x, z, label="temperature", unit="K",
                             stamp=f"t = {k * 5.0:.1f} Myr", width_cm=12.0)
    fname = f"_frame_{k:04d}.png"
    f.savefig(fname, dpi=120)
    frames.append(fname)

print(f"{len(frames)} frames in {time.time() - t0:.2f} s "
      f"({(time.time() - t0) / len(frames):.2f} s per figure)")
print("stitch with: imageio.mimsave('run.mp4', [imageio.imread(f) for f in frames], fps=12)")

# %%
for f in frames:
    os.remove(f)

# %% [markdown]
# ## Extend this
#
# * Swap `SCM/roma` for `SCM/vik` and plot the temperature *anomaly* (T minus its
#   horizontal mean) instead of absolute temperature. Which is more informative?
# * Add a second panel with `Figure.subplot` showing the strain-rate second
#   invariant beside temperature.
# * Time `field_panel` as a function of grid size. At what resolution does figure
#   generation start to matter next to the solve?
#
# **Next:** T01 introduces the first solver, 1-D heat conduction, and the
# difference between a scheme being accurate and being stable.
#
# ## References
#
# Crameri, F., Shephard, G. E., & Heron, P. J. (2020). The misuse of colour in
# science communication. *Nature Communications*, 11, 5444.
# https://doi.org/10.1038/s41467-020-19160-7
#
# Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. *Computing in
# Science & Engineering*, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55
#
# Tian, D., Fröhlich, Y., Leong, W. J., Grund, M., Schlitzer, W., Jones, M.,
# Uieda, L., & Luis, J. F. (2026). PyGMT: bridging Python and the Generic
# Mapping Tools for geospatial visualization and analysis. *Geochemistry,
# Geophysics, Geosystems*, 27(7), e2026GC013105.
# https://doi.org/10.1029/2026GC013105
#
# Wessel, P., Luis, J. F., Uieda, L., Scharroo, R., Wobbe, F., Smith, W. H. F., &
# Tian, D. (2019). The Generic Mapping Tools version 6. *Geochemistry, Geophysics,
# Geosystems*, 20, 5556–5564. https://doi.org/10.1029/2019GC008515
