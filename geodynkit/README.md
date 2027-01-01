# geodynkit

The code behind the notebooks: solvers, the strength of rock, exact answers and pyGMT panels, in NumPy and SciPy. It is
written to be read next to the equations, and small enough for that. The models that need a research code are in
[`tools/`](../tools/README.md).

## Use it for your own work

There is nothing to install beyond [the conda environment](../README.md#the-conda-environment). Tell Python where the
repository is, and import what you need:

```python
import sys
sys.path.insert(0, "..")                          # the folder that holds geodynkit

from geodynkit import plotting
from geodynkit.convection import ConvectionModel

model = ConvectionModel(nx=32, nz=32, Ra=1e4)     # a box that is heated from below
model.run()                                       # until it no longer changes
print(f"Nu = {model.nusselt():.2f}, v_rms = {model.v_rms():.1f}")

figure = plotting.field_panel(model.T, model.x, model.z, label="temperature", xlabel="x", ylabel="z")
figure.savefig("convection.png")
```

This prints `Nu = 4.85, v_rms = 42.7`. The benchmark has 4.88 and 42.9, and [T06](../Notebooks/T06_thermal_convection_blankenbach.ipynb)
shows how to get there.

Some things hold everywhere:

* fields are arrays with depth first, `(nz, nx)`, and `(nz, ny, nx)` in three dimensions;
* `z` is depth, positive downwards, and a positive `vz` goes down;
* units are SI unless a name says otherwise, as `depth_km` does. The convection models have none;
* each function explains itself: `help(plotting.field_panel)`.

You may use the code under the BSD 3-Clause licence. Please cite the suite, and the papers that a function names when you
use its numbers.

## What is in it

<!-- written by tools/check_manifest.py -->

### [`diffusion`](diffusion.py)

Heat conduction: 1-D and 2-D, explicit and implicit. In [T01](../Notebooks/T01_heat_conduction_and_stability.ipynb) and [T02](../Notebooks/T02_two_dimensional_diffusion.ipynb).

* `diffusion_stability_dt`: Largest stable timestep for an explicit (FTCS) diffusion scheme.
* `solve_1d_explicit`: Explicit FTCS solution of dT/dt = kappa d2T/dx2.
* `solve_1d_implicit`: Backward-Euler solution of the same equation, stable at any timestep.
* `gaussian_analytic_1d`: How a Gaussian spreads by diffusion: the exact answer for T01.
* `solve_2d_explicit`: Explicit FTCS in 2-D.
* `solve_2d_implicit`: Backward Euler in 2-D, assembled as a sparse system.

### [`advection`](advection.py)

Advection schemes, and the numerical diffusion they smuggle in. In [T03](../Notebooks/T03_advection_schemes.ipynb).

* `courant_dt`: Timestep from a target Courant number: `dt = cfl * dx / |v|max`.
* `advect_1d`: Advect a 1-D field at constant velocity `v` on a periodic domain.
* `advect_2d_semilagrangian`: One semi-Lagrangian advection step of a 2-D field.

### [`stokes`](stokes.py)

2-D incompressible Stokes flow with variable viscosity, on a staggered grid. In [T04](../Notebooks/T04_stokes_flow_and_verification.ipynb), [T05](../Notebooks/T05_markers_and_the_falling_block.ipynb) and [T22](../Notebooks/T22_three_dimensions.ipynb).

* `StokesGrid`: Geometry and index bookkeeping for the staggered grid. It has `ivx`, `ivz`, `ip`, `unpack`.
* `centre_to_corner`: Average a cell-centred field (nz, nx) onto corners (nz+1, nx+1).
* `StokesOperator`: The Stokes matrix for one viscosity field, assembled and factorised once. It has `solve`.
* `solve_stokes`: Assemble and solve the variable-viscosity Stokes system once.
* `velocity_to_centres`: Interpolate staggered velocities onto cell centres, for plotting.
* `strain_rate_second_invariant`: Second invariant of the strain-rate tensor at cell centres.
* `manufactured_solution`: Analytic Stokes solution and the body force that produces it.

### [`markers`](markers.py)

Marker-in-cell (particle-in-cell) transport. In [T05](../Notebooks/T05_markers_and_the_falling_block.ipynb).

* `MarkerSet`: A swarm of Lagrangian markers carrying material properties. It has `regular`, `set_phase_where`, `property_map`, `advect`.
* `markers_to_grid`: Project marker values onto cell centres by bilinear (area) weighting.
* `grid_to_markers`: Bilinear interpolation of a cell-centred field onto marker positions.

### [`convection`](convection.py)

Thermal convection: Stokes coupled to the energy equation. In [T06](../Notebooks/T06_thermal_convection_blankenbach.ipynb) and [T07](../Notebooks/T07_gadopt_base_case.ipynb).

* `heat_fluxes`: Heat flux through every cell face: advection plus conduction.
* `ConvectionModel`: Non-dimensional 2-D thermal convection in a box of unit depth. It has `initial_temperature`, `solve_flow`, `stable_timestep`, `timestep`, `run`, `nusselt`, `v_rms`.
* `nusselt_number`: Nusselt number: the mean conductive heat flux through a boundary.
* `rms_velocity`: Root-mean-square velocity over the box, from the staggered velocities.

### [`convection3d`](convection3d.py)

Thermal convection in three dimensions. In [T22](../Notebooks/T22_three_dimensions.ipynb).

* `wall_refined_faces`: Depths of the `nz + 1` cell faces, from 0 to 1.
* `LayeredStokes`: Stokes flow in a box whose viscosity depends on depth alone. It has `solve`, `on_faces`.
* `ConvectionModel3D`: Non-dimensional thermal convection in a three-dimensional box of unit depth. It has `restart`, `solve_flow`, `trend`, `stable_timestep`, `timestep`, `run`, `nusselt`, `v_rms`, `plane`, `slice`.
* `spectrum_by_depth`: How strongly the temperature varies at each wavelength, layer by layer.

### [`lithosphere`](lithosphere.py)

A lithosphere made of layers: how hot it is, and how strong. In [T10](../Notebooks/T10_rifting.ipynb), [T11](../Notebooks/T11_free_surface.ipynb), [T12](../Notebooks/T12_mode_selection.ipynb), [T13](../Notebooks/T13_shortening.ipynb) and 5 more notebooks.

* `laboratory_prefactor`: The prefactor of a published flow law, in the form the models use.
* `Layer`: One lithospheric layer: geometry, density, flow law and yield parameters.
* `geotherm`: Steady-state conductive geotherm through a layered column.
* `heat_flow_for_base_temperature`: Surface heat flow that puts `T_base` at the bottom of `column`.
* `heat_flow_for_moho_temperature`: Surface heat flow that puts `T_moho` (K) at the base of the crust.
* `plate_geotherm`: Geotherm of a lithosphere defined by its Moho temperature.
* `scaled_column`: The default column with the crust rescaled to `crust_km` in total.
* `lithostatic_pressure`: Lithostatic pressure (Pa) at depth, integrating layer densities.
* `dislocation_creep_viscosity`: Effective viscosity (Pa s) for dislocation creep.
* `strain_weakening_factor`: Linear plastic strain weakening, after Naliboff & Buiter (2015).
* `drucker_prager_yield_stress`: Drucker-Prager yield stress (Pa), with optional strain weakening.
* `effective_viscosity`: Viscosity actually used by the solver: the weaker of creep and yielding.
* `strength_envelope`: Differential stress a lithosphere supports at each depth, pulled or pushed.
* `breaking_layers`: How much (km) of each layer of a column breaks before it flows.
* `columns_in_a_row`: The push that shortens a plate, and how much of it each column takes up.
* `half_width`: Width (km) of the part of a profile that takes up half its deformation.

### [`column`](column.py)

A one-dimensional thermal column: conduction, radiogenic heating and melting. In [T16](../Notebooks/T16_thickened_crust_thermal_clock.ipynb), [T19](../Notebooks/T19_melt_and_thick_crust.ipynb) and [T21](../Notebooks/T21_rift_inversion.ipynb).

* `ColumnHistory`: What `evolve_column` returns.
* `cell_centres`: Depths (m) of the centres of `n` equal cells spanning `depth_km`.
* `layer_values`: The value of a layer attribute at each depth `z` (m).
* `thicken`: The same column with every layer `factor` times thicker.
* `steady_geotherm`: Steady conductive geotherm with the temperature fixed at both ends.
* `evolve_column`: March a thermal column forward in time.
* `incubate`: Thicken a lithospheric column and follow it while it warms.
* `channel`: How much rock a layer lets through per unit of pressure gradient, m3/(Pa s).

### [`melting`](melting.py)

Partial melting of the crust, and what it does to viscosity, density and heat. In [T16](../Notebooks/T16_thickened_crust_thermal_clock.ipynb) and [T19](../Notebooks/T19_melt_and_thick_crust.ipynb).

* `MeltModel`: A melting model: solidus, liquidus, melt function and the three feedbacks. It has `T_solidus`, `T_liquidus`, `supersolidus`, `fraction`, `dfraction_dT`, `dfraction_dP`, `viscosity_factor`, `density_factor`, `effective_heat_capacity`, `secant_heat_capacity`.
* `temperature_window_viscosity`: Melt weakening as a temperature window, after Beaumont et al. (2004).
* `heating_time`: Seconds for uniform heat production to warm a rock from T_a to T_b.
* `mushy_zone_lambda`: Similarity constant of a melting front that advances into a half-space.
* `mushy_zone_temperature`: Temperature of the two-zone similarity solution (see `mushy_zone_lambda`).
* `stefan_lambda`: Similarity constant of the classical one-phase Stefan problem.

### [`flexure`](flexure.py)

A plate on a fluid, bent by what it carries and by what pushes it. In [T17](../Notebooks/T17_isostasy.ipynb) and [T18](../Notebooks/T18_cold_and_hot_orogens.ipynb).

* `rigidity`: Flexural rigidity (N m) of an elastic plate of this thickness (km).
* `elastic_thickness`: Thickness (km) of the elastic plate with rigidity `D`: its "effective elastic thickness", whatever the plate is really made of.
* `stack`: Elastic thickness (km) of a stack of sheets that slide on each other.
* `critical_push`: The horizontal force (N/m) at which a plate folds of its own accord.
* `deflection`: How far (km, positive downwards) a load (Pa) bends a plate of rigidity D.
* `thickening`: What a model has added to each layer of its crust: (km along x, density) pairs.
* `surface_of`: Height (km) of the surface of a plate whose layers have been thickened.
* `fit_plate`: The plate whose surface comes closest to `surface_km`.

### [`sandbox`](sandbox.py)

Sand in front of a wall: how steep a wedge has to be, and a model that builds one. In [T20](../Notebooks/T20_critical_taper.ipynb).

* `critical_slope`: Surface slope (degrees) of a wedge that is about to fail everywhere.
* `triangle`: Slope (degrees) and length of the triangle that stands for a relief.
* `Sandbox`: A layer of sand on a sheet that is pulled under a wall. It has `hold`, `settle`, `push`, `mean_speed`, `run`, `velocity`.
* `Stage`: What a picture of a `Sandbox` needs, at one time. It has `layers`, `strain_rate`.
* `experiment`: Build a `Sandbox` with these options and pull its sheet until the time `until`.
* `rides`: Push a wedge that has been piled up by hand.

### [`annulus`](annulus.py)

Exact answers for an annulus, with which T14 tests its model. In [T14](../Notebooks/T14_annulus.ipynb) and [T15](../Notebooks/T15_plate_driven_annulus.ipynb).

* `conduction`: Temperature at radius `r` when heat is conducted and nothing moves.
* `conductive_flow`: Heat flow per unit length through the circle of radius `r` in that state.
* `driven_flow`: The flow that the temperature cos(n theta) / r drives, as a function of `(r, theta)`.

### [`plates`](plates.py)

A section through a plate reconstruction, and the units that take it into a model. In [T15](../Notebooks/T15_plate_driven_annulus.ipynb).

* `model_velocity`: A velocity in units of kappa / L: 1 cm/yr is 916.
* `model_time`: A time in units of L^2 / kappa, which is 265 billion years.
* `rayleigh`: Rayleigh number of a mantle with the properties above and this viscosity (Pa s).
* `great_circle`: Points at angles `theta_deg` along the great circle around `pole` (latitude, longitude).
* `load`: The rotations and the topologies of a reconstruction, from every such file under `folder`.
* `section`: Plates and their velocities (cm/yr) along a great circle, at each of `ages` (Ma).
* `boundaries`: Where plates part or meet along a `section`, faster than `least` cm/yr.
* `outlines`: The plate boundaries at `age` (Ma) as a list of lines, each an `(n, 2)` array of lon and lat.

### [`plotting`](plotting.py)

pyGMT plotting helpers for geodynamic model output. In every notebook.

* `name_the_format`: Hand GMT no empty string when a figure is taken up, which on Windows can end the session.
* `set_headless`: Stop pyGMT trying to open an external PDF viewer.
* `FigureTextError`: Raised by `check_text` for lettering that is too small, or that something else crosses.
* `check_text`: Check the lettering of a matplotlib figure, and raise if it is not legible.
* `letter`: Letter the panels of a matplotlib figure: **a**, **b**, ... above each panel's top-left corner.
* `finish`: Lay a matplotlib figure out, check its lettering, and show it.
* `bar_fonts`: Fonts, for `pygmt.config`, that a colour bar of this length needs to have letters of these sizes in points.
* `to_grid`: Wrap a `(nz, nx)` array as a GMT-ready Cartesian `xarray.DataArray`.
* `box_projection`: Return `(region, projection)` for a true-aspect box section.
* `box_frame`: Readable wrapper around GMT's `-B` syntax.
* `quiver`: Plot a decimated velocity field as Cartesian arrows.
* `streamlines`: Draw streamlines on a panel.
* `field_panel`: One panel of a field: colours, contours, arrows and a colour bar.
* `field_stack`: Several fields of one kind, one above the other, on one colour scale.
* `blocks`: Three-dimensional fields as blocks seen from above, on one colour scale.
* `annulus_panels`: Annuli side by side, on one colour scale, in GMT's polar projection.

### [`explore`](explore.py)

Figures with sliders, for a lecture and for trying things out.

* `strength_figure`: The geotherm and the strength envelope of a plate.
* `strength`: Sliders for the strength of a plate.
* `bending_figure`: A mountain range on an elastic plate that floats on the mantle.
* `bending`: Sliders for a plate that is bent by a mountain range and pushed.
* `wedge_figure`: A mountain front that is about to break everywhere (Dahlen, 1984).
* `wedge`: Sliders for a mountain front.

### [`launch`](launch.py)

Run the models in `tools/` from a notebook, several of them side by side. In [T09](../Notebooks/T09_visco_plastic_localisation.ipynb), [T10](../Notebooks/T10_rifting.ipynb), [T11](../Notebooks/T11_free_surface.ipynb), [T12](../Notebooks/T12_mode_selection.ipynb) and 8 more notebooks.

* `command_line`: Options as a command line: `dt_max=4e-3` becomes `--dt-max 0.004`.
* `launch`: Run one model and return its results, its fields and its record.
* `launch_all`: Run several models side by side.
* `workers`: A pool of processes for calculations in NumPy that take seconds or more.

### [`checks`](checks.py)

What a notebook does when one of its checks fails.

* `as_published`: Whether every cell that has been run is one of the suite, to the letter.
* `watch`: Let the checks of this notebook report what no longer holds, once something has been changed.

<!-- to here -->
