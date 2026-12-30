# Geodynamics-pyGMT tutorials

An open, reproducible tutorial suite of Jupyter notebooks for **numerical geodynamic
modelling**, with every model output visualised using
[pyGMT](https://www.pygmt.org). A sibling to
[GPlately-pyGMT-tutorials](https://github.com/EarthByte/GPlately-pyGMT-tutorials),
following the same philosophy: a teaching ladder from undergraduate primer to
research-grade workflow, with executed outputs preserved so every figure renders
on GitHub without installing anything.

**Design constraint, enforced by CI:** no notebook takes longer than 30–60 minutes
on a modern laptop. Most take under a minute.

---

## Why this exists

As of August 2026, no repository anywhere combines a geodynamic solver with pyGMT
plotting. The geodynamics community plots with ParaView, matplotlib or MATLAB;
the pyGMT community plots observational data.

The need for a shared, modular geodynamics teaching-notebook library is
well recognised — the Computational Infrastructure for Geodynamics (CIG)
community has set out a thoughtful design for exactly this, including a
per-notebook template of concepts and equations, an analytical treatment, and a
numerical one. Building out that content is a large collective effort still in
progress. This suite is one contribution towards it, and borrows gratefully from
that design.

## The ladder

Notebooks are numbered so that the sort order *is* the curriculum, and the
dimensional escalation is encoded in the number. Runtimes are measured, not
estimated, and are stated in every notebook header.

### Part 1 — no installation required
These run on Google Colab, in JupyterLite, or anywhere with NumPy and SciPy.
Only the plotting needs pyGMT.

| # | Notebook | Runtime |
|---|---|---|
| 00 | Environment check, and pyGMT idioms for model output | seconds |
| 01 | 1-D advection and heat conduction: explicit, implicit, and why stability is not accuracy | seconds |
| 02 | 2-D diffusion: a cooling sill and a rising plume head | seconds |
| 03 | Advection schemes and the numerical diffusion they smuggle in | seconds |
| 04 | 2-D Stokes flow, and verifying it against a manufactured solution | ~1 min |
| 05 | Markers, a falling block, and why viscosity averaging matters | ~1 min |
| 06 | Thermal convection and the Blankenbach benchmark | ~5 min |

### Part 2 — needs the container
These use [G-ADOPT](https://gadopt.org) (Firedrake) and run in the project's
Docker image or on a BinderHub.

| # | Notebook | Runtime |
|---|---|---|
| 07 | G-ADOPT: finite elements, and the same plots | **2 min (measured)** |
| 08 | Parallelism, measured rather than assumed | **1 min (measured)** |

### Part 3 — lithospheric deformation

The mantle-scale ladder above is only half the picture. Lithospheric extension
and shortening exercise a different part of the physics: visco-plastic strain
localisation, a free surface, and large finite strain.

| # | Notebook | Runtime |
|---|---|---|
| 09 | Visco-plasticity and shear bands: what localises, and what only looks like it | **about 3 min (measured)** |
| 10 | A rift, and the point at which it stops being one | **11 min (measured)** |
| 11 | A free surface: letting the rift subside, and two traps on the way | **15 min (measured)** |
| 12 | What you seed is what you get: mode selection, and three things that do not help | **12 min (measured)** |
| 13 | The other sign: mountains, and why extension is the harder direction | **8 min (measured)** |

Part 3 is complete. A lithospheric deformation model with advected layered
materials, accumulated plastic strain, strain weakening, a solved geotherm and a
deformable surface, in **both** extension and shortening, with invariants that
stop it when the material description stops meaning anything.

The edge of Part 3 is the **level-set representational ceiling**. On a 4 km
mesh the description of the layers fails at 9% extension where deformation has
localised (T13) and a little past 20% where it has not (T12), and that is what
blocks both of Part 3's unreached targets — rifting modes (T12) and critical
taper (T13). It is a resolution problem, not a physics one.

> **On narrow versus wide rifting.** T12 set out to reproduce Buck's (1991) mode
> diagram and does not, which is the notebook's subject rather than a gap in it.
> Four attempts failed, each informatively: a centred seed produces a narrow rift
> at *every* crustal thickness because it imposes a nucleation site; distributed
> noise below the weakening onset of 0.5 switches the feedback loop off entirely;
> raising the extension rate cannot buy finite strain because U₀ cancels out of
> the non-dimensionalisation; and pushing the timestep to reach 30% stretching
> hits the level-set representational ceiling a little past 20% in crust of
> 35 km or more. The measurements are in the notebook, and the sweeps behind its
> tables are rerun by `tools/t12_sweeps.py`.

> **On adaptive refinement.** T11 was intended to cover mesh adaptivity as well.
> It does not, and says so: `adapt` drives Mmg through PETSc, the Firedrake image's
> PETSc is built without `--download-mmg` or `--download-parmmg`, `animate` is not
> installed, and Mmg adapts simplex meshes only while this suite uses
> quadrilaterals. Enabling it means rebuilding PETSc and Firedrake from source on
> two architectures. A statically graded mesh was tried instead and made things
> worse — abort at step 18 rather than 40, at twice the cost per step. The
> measurements are in the notebook.

**This turns out to be far cheaper than expected.** G-ADOPT already ships a
kinematically-driven, visco-plastic lithospheric model — it is simply not
labelled as one. The `Drucker_Prager` demo implements
[Spiegelman, May & Wilson (2016)](https://doi.org/10.1002/2015GC006228): a
120 x 30 km box, driven at 5 mm/yr, with pressure-dependent Drucker-Prager
yielding and a free upper surface:

```python
boundary.left:   {'ux':  1}      # driven inward
boundary.right:  {'ux': -1}      #   -> shortening
boundary.bottom: {'uy':  0}      # top free
```

That is a lithospheric **shortening** model, filed under mantle convection and
framed as a tutorial on nonlinear solver strategy. **Extension is the same model
with those two signs flipped.** The rheology is user-supplied UFL rather than
library-internal, so any lithospheric rheology - temperature-dependent creep,
strain softening, layered crust - is writable in the notebook itself.

**Built, in T09.** `tools/gadopt_lithosphere_case.py` runs both modes from one
script — the sign of the boundary velocity is the only difference. At 128x64,
shortening converges in 18 Picard iterations (~8 s) and extension in 34 (~16 s),
both then polished by Newton in ~2 s. Conjugate shear bands form from the seed
notch in both, and extension is the harder problem in every sense: twice the
Picard iterations, and a stronger, narrower band.

The notebook's real subject is which diagnostics survive mesh refinement, because
in a localisation problem most of them do not. Across nx = 64 to 256 the peak
strain rate wanders non-monotonically (2.93, 3.62, 6.12, 4.93 in shortening)
while the median is stable to three digits and the band dip converges to 41.8°
and 45.1°. The dip is checkable against theory: with dilatancy angle zero the
kinematic (Roscoe) prediction is 45°, the stress-based Coulomb prediction is 30°,
and the model picks Roscoe.

The Spiegelman case is **instantaneous** — one nonlinear solve, no advection, no
evolving topography, no temperature, no strain weakening. A research-grade rift
model needs all of those. Every ingredient exists in G-ADOPT already; what does
not exist is the combination. **T10 assembles the first three of these** and the
model localises: a symmetric conjugate pair beneath the axis, a multi-strand
fault array through the brittle crust, in-seed strain 14x the surroundings, and
peak strain growing well past the seeded maximum.

It then stops being valid after about forty steps, for two independent and
derivable reasons — a flat lid that imports 200 m of rock per step, and a lower
crust that necks down to 3.5 mesh cells — which is what T11 is for. Both limits
are worked out in the notebook rather than discovered by accident, and the run
now aborts itself when the conservative level set leaves [0, 1] rather than
producing four hundred steps of nonsense.

| Requirement | G-ADOPT capability | Status |
|---|---|---|
| Layered crust + mantle lithosphere | `conditional()` on depth, or level sets | **built, in T10** |
| Temperature-dependent viscosity | dislocation creep on a prescribed geotherm | **built, in T10**; the geotherm does not yet evolve |
| Material advection through large strain | `LevelSetSolver`, `material_field`, `material_entrainment` | **built, in T10** |
| Evolving topography | `free_surface_equation`, incl. with multi-material | **built, in T11** |
| Plastic strain weakening | `GenericTransportSolver` to advect accumulated strain | **built, in T10** |
| Refined shear zones | `animate` RiemannianMetric + `adapt`, re-adapting every N steps | **not available in this container — see the note above** |

So the work is assembly and geological judgement, not solver development. What we
write ourselves is the scaffolding — layered crust and mantle lithosphere, a weak
seed, defensible rheological parameters, a strain-weakening law — not the
machinery. Worth mining ASPECT's `continental_extension` cookbook and the
archived UWGeodynamics rifting tutorials for **model design**; not for code.

Following the GemPy tutorials' "units of three" grammar, each rung adds exactly
one structural complication rather than several at once.

### Part 4 — mantle scale

| # | Notebook | Runtime |
|---|---|---|
| 14 | The annulus: no side walls, unequal boundaries, and a nullspace | **8 min (measured)** |
| 15 | Driving the mantle with plate reconstructions | **7 min (measured)** |

T14 leaves the box behind. Three things change at once: the domain is periodic so
the side walls stop being a fiction; the two boundaries have different areas; and
a closed annulus can rotate as a rigid body, so the Stokes operator gains a
**rotational nullspace** that has to be declared. It ends with a verification
that needs no reference solution — at steady state the fluxes balance but the
Nusselt numbers cannot, and their ratio must equal r_max/r_min. Measured 1.810
against 1.820, to half a percent.

T15 replaces the free-slip surface with **velocities from the Müller et al.
(2022) 1 Ga reconstruction**, read with pyGPlates along a great circle. The
surface stops being a boundary condition you invent. Both are in the container,
which carries pyGPlates and the reconstruction so the notebooks need no network.

> **On the annulus tolerance.** G-ADOPT's demo settings (128×32, Ra = 1e5,
> steady-state tolerance 1e-7) exceeded 50 minutes serial on a 2-core container
> and project past an hour and a half. T14 runs 64×16 to a tolerance of 1e-5,
> which reaches steady state in 1053 steps and about 7 minutes — and gets the
> Nusselt ratio right to half a percent, so for that quantity the hundredfold
> tighter tolerance buys nothing.

### Part 5 — orogens

Part 3 ended with a mountain belt on a floor that could not move, where every
kilometre of thickening appeared at the surface. Part 5 lets the lithosphere
float, and then asks what kind of belt a given lithosphere makes: cold or hot,
strong or partly molten.

| # | Notebook | Runtime |
|---|---|---|
| 16 | Thickened crust and the thermal clock: when an orogen gets hot enough to melt | **35 s (measured)** |
| 17 | Mountains have roots: isostasy as a boundary condition | **14 min (measured)** |
| 18 | Cold and hot orogens: the same convergence at four Moho temperatures | **23 min (measured)** |
| 19 | Melt, and what it does to thick crust | **13 min (measured)** |

T16 needs no flow solver: conduction, heat production and melting in one
dimension, in NumPy, with the crustal melting model the later notebooks use
(`geodynkit.melting`). Latent heat is tested against a similarity solution for a
melting front, which both integration schemes reach to within half a percent,
and against an enthalpy budget, which the secant scheme closes to one part in a
hundred thousand. What comes out is a clock. Doubled crust of ordinary heat
production does not melt in 80 Myr while its mantle root is in place; take the
root away and five of six published columns do, the most radiogenic after
24 Myr.

T17 opens the base of the box. Buoyancy is written against the layered column
the model starts from and the bottom boundary condition is removed, and that is
Airy isostasy. Each boundary is checked alone before a mountain is built on
them: a relaxing cosine load returns a surface load density of 2700.7 kg/m³ for
rock of 2700, and a slab laid on the floating column settles to 0.184 of its
thickness against Airy's 0.182. The second test also decides the time stepping.
With the surface advanced implicitly and the interfaces explicitly, the scheme
converges only if the surface is weighted more than ρ_m/2ρ_c = 0.61 towards the
new time level, and the driver refuses anything less. The belt that results is
6 km high on a root three times as deep, between two foreland basins and two
forebulges that nothing was added to produce.

T18 changes one number, the temperature at the Moho, and puts the same 32 km
of convergence into four lithospheres. Before any solver runs, the geotherm
and the strength profile say what to expect: at 450 °C the plate is 126 km
thick and supports 45 TN/m, most of it in the mantle; at 850 °C it is 58 km
thick and supports 9, none of it in the mantle. The coldest plate shortens
across a broad zone over a root 11 km deep. The two in the middle break along
a single dipping shear zone. The hottest thickens its crust into a narrow
upright keel 20 km deep, under a summit half as high, which stands below the
height at which its own column would float. One thing the temperature cannot
change is the mean height of the surface, set by how much crust went in: it
varies by 3% across runs whose summits differ by 65%, and that is the
notebook's check. The four runs are then read against the regime diagram of
Toussaint, Burov & Jolivet (2004).

T19 puts melt into the flow model: a melt fraction from temperature and total
pressure, and a viscosity, a density and a heat capacity that respond to it. A
column in which nothing moves reproduces the column solver of T16 to 0.4 K,
through a 64 K warming of which latent heat holds back 19 K. The model is then
a plateau that starts afloat, 6.5 km high on crust thickened fifty million
years before, between walls that stand still, run under three rules for what
melt does to viscosity. With weakening, the lower crust under the plateau's
edge sets off at 4 or at 18 cm/yr. Two million years later it has levelled the
plateau's root, lowered its top by 150 to 270 m and built the flank of the root
into a front 3 to 9 km further out, and the margin at the surface is where it
would have been with no melt at all, because the weak layer ends where the melt
ends. A diffusion law for channel flow, given the model's own weak layer,
predicts a margin 280 km wide; the model's is 17 km. The runs conserve crust to
a part in a thousand and stay afloat, on average, to two metres.

One driver, `tools/gadopt_orogen_case.py`, serves T17 to T19. It imports the
rift driver's solver instead of copying it, and the notebooks start their runs
side by side, one process each.

## Installation

### Part 1 only
```bash
conda env create -f environment.yml
conda activate geodyn-pygmt
jupyter lab
```
`pip install pygmt` is **not** sufficient — pyGMT is a wrapper around the GMT C
library, which pip will not install for you. Use conda/mamba, or the container.

`environment.yml` keeps out ipykernel 7.0 to 7.3. Those releases can leave a
newly started kernel idle with its first cell unread: the cell shows `[*]` and
never finishes, until the kernel is restarted. In an older environment,
`conda env update -f environment.yml` replaces the kernel.

### Everything, including G-ADOPT
```bash
docker build -f Dockerfile -t geodyn-pygmt .
docker run --rm -p 8888:8888 geodyn-pygmt jupyter lab --ip=0.0.0.0
```
The image is built on `firedrakeproject/firedrake-vanilla-default`, which is
Ubuntu 24.04 — whose apt GMT is 6.5.0, exactly pyGMT's minimum. That means
Firedrake, G-ADOPT and pyGMT coexist in one image with **no conda at all**.

Every Python package the image adds to that base is pinned in
`image-constraints.txt`, so a build made today holds the same versions the
notebooks were run against. G-ADOPT is the pin that matters most: each G-ADOPT
release needs the Firedrake release of the same number, and the base image
fixes Firedrake. One package of the base image is replaced: its ipykernel 7.2.0
is one of the releases that can lose a kernel's first cell, and the image runs
6.31.0.

`tools/image-checks/check_image.sh <image>` checks an image, built locally or
pulled: the whole stack imports in one interpreter, the image is fit to start
on a BinderHub, it carries no stray CA certificates, and its packages are the
pinned ones. Followed by JupyterHub versions (`check_image.sh <image> 6.3.0
5.6.0`), it also starts the image's notebook server behind a real Hub of each
version, logs in through it, loads JupyterLab's scripts and runs a cell in each
of 151 kernels, started one after another.

### Publishing the image

Don't push an image built on a laptop. Tag a release and let CI do it, from the
command line or by publishing a release with that tag on GitHub:

```bash
git tag vX.Y.Z && git push origin vX.Y.Z
```

`.github/workflows/publish-image.yml` then builds `linux/amd64` and `linux/arm64`
on **native** runners (so Apple Silicon gets a native image rather than an
emulated one), runs `tools/image-checks/check_image.sh` on each architecture's
image, and only then publishes `ghcr.io/earthbyte/geodyn-pygmt:X.Y.Z`. A tag
that exists is therefore an image that passed; a failed check leaves the
registry's tags where they were. The workflow needs `packages: write`, which it
requests, and for the `EarthByte` org to allow Actions to publish packages.

The checks include a launch: the image's own `jupyterhub-singleuser` is started
behind a real JupyterHub — the Hub version the image holds and the newest of
the previous major series — logged in to through the Hub, and made to run a
cell. That is what a BinderHub with a login does, without the BinderHub. Each
launch then starts 150 more kernels and sends each a cell as it starts, 300
starts for each image: a kernel that loses a request does so in about one start
in a hundred, which a single try seldom shows and 300 show 19 times in 20.

One check is that the image does not set `SSL_CERT_FILE`,
`REQUESTS_CA_BUNDLE` or `PIP_CERT`. That is not paranoia: anyone building behind
a TLS-intercepting proxy — a university network, a corporate VPN, a cloud
sandbox — can silently bake their own CA into the image and make every student
who pulls it trust that certificate authority. A clean CI runner avoids it; the
check proves it.

The same build and checks run, without publishing a tag, on every pull request
that changes the image, so an image is proven before its release is tagged.

The image tag is named in `.binder/Dockerfile`, which is what a BinderHub runs,
and in the commands of `tools/LONG-RUN.md` and `tools/plot_rift.py`. A release
moves them all to the new tag in the pull request that precedes it;
`tests/test_image.py` fails when they disagree. Once the image is published,
`.binder/Dockerfile` resolves and the BinderHub launcher works.

## Verification

Every solver in `geodynkit/` is verified against something external, and the
verification is part of the teaching material rather than hidden in a test suite:

| Solver | Verified against | Result |
|---|---|---|
| 2-D Stokes | Manufactured solution from a stream function | **2nd-order convergence in velocity and pressure** |
| 2-D Stokes | Hydrostatic case (uniform density and viscosity) | spurious velocity at machine zero |
| MPI scaling | Repeated timings, median of 3 | 1.17x at 13,764 dofs, 1.33x at 54,148 dofs on 2 cores — efficiency 59% and 66% |
| Thermal convection | Blankenbach et al. (1989) case 1a | Richardson extrapolation from n=24, 48 gives v_rms **42.85** vs published **42.865** |
| G-ADOPT (independent code) | Blankenbach case 1a | Nu **4.9187**, v_rms **42.865** — agrees with our extrapolation |
| Diffusion | Analytic spreading of a Gaussian | 2nd order in space |
| Marker projection | Viscosity averaging comparison | arithmetic, geometric and harmonic agree exactly at unit contrast |
| 1-D conduction with melting | Similarity solution for a melting front; enthalpy budget | front position within **0.5%**; budget closed to **1e-5** by the secant scheme |
| Free surface in the lithosphere drivers | Analytic decay time of a cosine load (Kramer et al. 2012) | decay time **0.9997** of analytic; load density **2700.7** for rock of 2700 kg/m³ |
| Open, isostatic base | Airy fraction of a slab laid on a floating column | **0.184** against 0.182 |
| Melt in the flow model | The 1-D column with melting, in a model where nothing moves; conservation in a closed, floating box | temperature within **0.4 K** through a 64 K warming, of which latent heat holds back 19 K; crust area to **0.1%**, mean surface within **2 m** of the mean floating height |

Run them all with `pytest`.

## Licence

Following the [CFDPython](https://github.com/barbagroup/CFDPython) precedent, the
two kinds of content in a teaching notebook are licensed separately:

* **Code** (`geodynkit/`, code cells) — BSD 3-Clause, matching pyGMT. See `LICENSE`.
* **Prose and figures** (markdown cells, documentation) — CC BY 4.0. See `LICENSE-TEXT`.

## Acknowledgements

The numerical ladder in Part 1 follows the structure of
[GeoModBox.jl](https://github.com/GeoSci-FFM/GeoModBox.jl) (Lukas Fuchs, Goethe
Universität Frankfurt, MIT), reimplemented in Python. Part 2 wraps the demo
notebooks of [G-ADOPT](https://github.com/g-adopt/g-adopt) (ANU / ARDC / AuScope,
MIT). Benchmark values are from Blankenbach et al. (1989). Colour maps are Fabio
Crameri's scientific colour maps, which ship with GMT.
