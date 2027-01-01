# How the notebooks are made

The notebooks are numbered in the order in which they build on each other, and the
[README of the suite](../README.md) lists them with their runtimes.

The `.ipynb` files here are generated. Their sources are plain Python files in
[`tools/sources/`](../tools/sources/), with the cells marked by `# %%`, and they are stored
with their output so that every figure shows on GitHub. To change a notebook, edit its source,
and then, in the root of the repository:

```bash
python3 tools/build_notebooks.py T04               # run it and write the notebook
python3 tools/build_notebooks.py T04 --text-only   # only the text has changed: keep the output
python3 tools/check_manifest.py --fix              # titles and runtimes in the README
python3 -m pytest tests/test_sources.py            # the conventions below
```

## What each one adds, and what it is tested against

| Notebook | Adds | Tested against |
|---|---|---|
| `T00_pyGMT_for_model_output` | the plots of the suite: depth sections, arrows, streamlines, colour maps, animations | a field whose values and arrows are known |
| `T01_heat_conduction_and_stability` | conduction in one dimension, explicit and implicit | the spreading of a Gaussian |
| `T02_two_dimensional_diffusion` | a second dimension, and mixed boundary conditions | the cooling of a sheet and of a cylinder |
| `T03_advection_schemes` | four ways of moving a shape | the shape itself, after one trip round |
| `T04_stokes_flow_and_verification` | slow viscous flow on a staggered grid | a manufactured solution, with constant and variable viscosity |
| `T05_markers_and_the_falling_block` | markers that carry material | a stiff block, which has to move as a rigid body |
| `T06_thermal_convection_blankenbach` | flow and heat together | the benchmark of Blankenbach et al. (1989) |
| `T07_gadopt_base_case` | finite elements, and the way from them to pyGMT | T06's solution of the same problem, point by point |
| `T08_parallel_scaling` | solvers and processors, timed | three solvers that have to give the same flow |
| `T09_visco_plastic_localisation` | rock that breaks | the theory of the dip of shear bands, and finer meshes |
| `T10_rifting` | time: layers that move, strain that accumulates and weakens | a control without weakening, and finer meshes |
| `T11_free_surface` | a surface that moves, and a base to float on | a model at rest, whose pressure is known |
| `T12_mode_selection` | an evolving geotherm, and rifts that choose their place | the strength envelope, a second random start and a finer mesh |
| `T13_shortening` | the other direction, and the force on the walls | the force on a plate that breaks under its own weight |
| `T14_annulus` | a domain without side walls | exact solutions for heat and for flow in an annulus |
| `T15_plate_driven_annulus` | plate velocities from a reconstruction | a half-space that cools, and the speed of real slabs |
| `T16_thickened_crust_thermal_clock` | melting and latent heat, in one column | an exact solution for a melting front, and the energy budget |
| `T17_isostasy` | roots, and a plate that bends | the relaxation of a load, a floating slab and an elastic plate |
| `T18_cold_and_hot_orogens` | the temperature of the plate as the control | force and stiffness predicted from the geotherm |
| `T19_melt_and_thick_crust` | melt in the flow, and a plateau that starts afloat | the column of T16, lubrication theory and the relief of Tibet |
| `T20_critical_taper` | friction alone, and a finite-element solver to look into | the exact critical wedge, and the budget of an eroding one |
| `T21_rift_inversion` | a model that starts where another one ended, and eight models that answer three questions | a row of strength envelopes under one push, and four rifts that became mountains |
| `T22_three_dimensions` | a third dimension, and the shapes that it allows | the solver of T04, and the benchmark of Busse et al. (1994) |

## What all of them have in common

1. **A head** that says what the notebook is about, what you will be able to do afterwards, what it
   needs and how long it takes.
2. **`# === USER CONFIGURATION ===`**, the numbers that are worth changing, before any other code.
3. **Checks.** What the text claims is asserted in the code, and a notebook stops where a check
   fails. Numbers in the text are printed by a cell above them, or come from a script and its record
   in `tools/`. The checks belong to the notebook as it is published. Once a reader has changed something,
   a check that fails is reported, and the notebook goes on ([`geodynkit/checks.py`](../geodynkit/checks.py)).
4. **Figures without titles.** What a figure shows is said in the text; the artwork has panel letters
   and the names of the data. Line plots pass through `plotting.finish`, which refuses lettering
   that is too small to print, lies on other text or has a curve running through it. Their colours stay
   apart for readers who confuse red with green.
5. **Extend this**, a list of exercises. Each of them has been tried, and
   [`course/ANSWERS.md`](../course/ANSWERS.md) says what came out.
6. **References**, with a link for each, and a pointer to the next notebook.

Runtimes are measured on two cores of a cloud machine, in a container that has not run a model
before, as a new session is. The first run of each kind of model spends up to half a minute on
compiling.
