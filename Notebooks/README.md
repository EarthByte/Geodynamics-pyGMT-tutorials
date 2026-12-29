# Notebook clusters

The notebooks are flat and numbered, so the sort order *is* the curriculum.
Grouping is declared here rather than with directories — cheap to reorganise, and
it never breaks a relative data path or a Binder link.

These `.ipynb` files are **generated** from the sources in `tools/sources/` and
committed with their outputs, so every figure renders on GitHub without anyone
installing anything. Edit the `.py` source, then:

```bash
python tools/build_notebooks.py T04     # rebuild and re-execute one
python tools/build_notebooks.py         # rebuild everything
```

---

## Cluster A — Foundations

| Notebook | What it establishes | Runtime |
|---|---|---|
| `T00_pyGMT_for_model_output` | The plotting vocabulary the whole suite uses: NumPy → xarray → GMT, depth-downwards sections, arrows, streamlines, colour maps, animations, and where pyGMT is the wrong tool | ~10 s |

## Cluster B — The numerical ladder

Pure NumPy and SciPy. No installation beyond `environment.yml`; runs on Colab.
Each rung adds one process, and each ends with a verification against something
external.

| Notebook | Adds | Verified against | Runtime |
|---|---|---|---|
| `T01_heat_conduction_and_stability` | 1-D diffusion, explicit and implicit | analytic Gaussian spreading | ~3 s |
| `T02_two_dimensional_diffusion` | 2-D diffusion, mixed boundary conditions | conductive timescale a²/κ | ~3 s |
| `T03_advection_schemes` | four advection schemes | exact translation after one revolution | ~3 s |
| `T04_stokes_flow_and_verification` | variable-viscosity Stokes | manufactured solution, 2nd order | ~4 s |
| `T05_markers_and_the_falling_block` | marker-in-cell transport | rigid-body motion of a stiff block | ~5 s |
| `T06_thermal_convection_blankenbach` | Stokes coupled to energy | **Blankenbach et al. (1989) case 1a** | ~4.5 min |

From here on the notebooks need the container (Firedrake + G-ADOPT + pyGMT +
pyGPlates, no conda).

## Cluster C — Research-grade tools

| Notebook | Adds | Checked against | Runtime |
|---|---|---|---|
| `T07_gadopt_base_case` | finite elements, and the FE → regular grid → pyGMT bridge | T06's finite-difference solution of the same convection problem | **2 min** |
| `T08_parallel_scaling` | MPI: one fixed amount of work on a growing number of processes | the run-to-run spread of repeated timings, which a single timing hides | **1 min** |

## Cluster D — Lithospheric deformation

One driver, `tools/gadopt_rift_case.py`, grows through these five notebooks.

| Notebook | Adds | Checked against | Runtime |
|---|---|---|---|
| `T09_visco_plastic_localisation` | a yield stress: Drucker–Prager plasticity, Picard then Newton | the dip of the shear band against Coulomb, Roscoe and Arthur angles | **~3 min** |
| `T10_rifting` | time: advected layers, accumulated plastic strain, strain weakening | the invariant a conservative level set obeys, enforced at every step | **11 min** |
| `T11_free_surface` | a deformable surface, and the buoyancy it needs | two deliberately wrong runs, each with a signature to recognise | **15 min** |
| `T12_mode_selection` | an evolving geotherm; narrow against wide rifting | a width metric tested on synthetic fields before it is trusted | **12 min** |
| `T13_shortening` | the other sign: the same model driven together | the direction the surface moves, predicted from mass conservation | **8 min** |

## Cluster E — Mantle scale

| Notebook | Adds | Checked against | Runtime |
|---|---|---|---|
| `T14_annulus` | a periodic annulus, unequal boundaries, a rotational nullspace | the ratio of the two Nusselt numbers, which must equal r_max / r_min | **8 min** |
| `T15_plate_driven_annulus` | surface velocities from the Müller et al. (2022) reconstruction, read with pyGPlates | the cell Péclet number, computed before the energy equation is trusted | **7 min** |

## Cluster F — Orogens

T16 is NumPy only. From T17 on, one driver, `tools/gadopt_orogen_case.py`,
builds on the rift driver of Cluster D.

| Notebook | Adds | Checked against | Runtime |
|---|---|---|---|
| `T16_thickened_crust_thermal_clock` | melting: a melt fraction, latent heat, and the time thick crust takes to get hot | a similarity solution for a melting front, and the enthalpy budget | **35 s** |
| `T17_isostasy` | a base the lithosphere floats on, so that mountains have roots | a relaxing load's decay time; the Airy fraction of a slab laid on the column | **14 min** |
| `T18_cold_and_hot_orogens` | the Moho temperature as the control: four lithospheres, one convergence | the mean height of the surface, which the temperature cannot change | **23 min** |
| `T19_melt_and_thick_crust` | melt in the flow model, and a plateau that starts afloat | the column of T16 for melt and latent heat; what a closed, floating box conserves | **13 min** |

---

## Per-notebook conventions

Every notebook carries, in this order:

1. a **three-part header** — cluster and motivation, learning objectives, then
   prerequisites *and a stated runtime*;
2. a `# === USER CONFIGURATION ===` block exposing every tunable as a named
   constant, immediately after the imports;
3. a **verification** step — an analytic solution, a published benchmark, or an
   invariant that must hold exactly;
4. a closing **"Extend this"** section with follow-on questions;
5. a one-line pointer to the next notebook.

Runtimes are measured on a 2-core cloud container, which is a pessimistic proxy
for a laptop. From T07 on, each is the time of a container that has not run a
model before, as a new session is: the first run of each kind spends up to
half a minute compiling. CI enforces them: `--nbmake-timeout=300` for Cluster A and B.
