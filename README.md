# Geodynamics-pyGMT tutorials

Twenty-three Jupyter notebooks that teach numerical geodynamic modelling, from heat conduction in one
dimension to rifts, mountain belts and convection in three. Every model is drawn with
[pyGMT](https://www.pygmt.org). The suite is a sibling of
[GPlately-pyGMT-tutorials](https://github.com/EarthByte/GPlately-pyGMT-tutorials), which does the same for plate
reconstructions ([Müller et al., 2026](https://doi.org/10.1029/2026GC013377)).

<p align="center">
  <a href="Notebooks/T20_critical_taper.ipynb"><img src="images/T20.gif" width="715" alt="A film of two layers of sand that are pushed against a wall: the dry one builds a long wedge out of folds, and the one in the rain stays short and brings up its deepest sand"></a><br>
  <sub>Sand on a sheet that is pulled under a wall, from <a href="Notebooks/T20_critical_taper.ipynb">T20</a>. Rain falls on the lower one. Lengths are in thicknesses of the layer.</sub>
</p>
<p align="center">
  <a href="Notebooks/T22_three_dimensions.ipynb"><img src="images/T22.png" height="200" alt="A convecting box in three dimensions: a net of cold sheets around hot columns"></a>
  <a href="Notebooks/T15_plate_driven_annulus.ipynb"><img src="images/T15.png" height="200" alt="A slice through the mantle at six times, with slabs sinking from its surface"></a>
  <a href="Notebooks/T12_mode_selection.ipynb"><img src="images/T12.png" height="200" alt="Strain rate in four stretched lithospheres: narrow rifts in the cold ones, spread deformation in the hot ones"></a>
</p>
<p align="center">
  <a href="Notebooks/T19_melt_and_thick_crust.ipynb"><img src="images/T19.png" height="160" alt="Relief of eastern Tibet, and profiles across its margins beside two models"></a>
  <a href="Notebooks/T06_thermal_convection_blankenbach.ipynb"><img src="images/T06.png" height="160" alt="Temperature and flow in a convecting box"></a>
  <a href="Notebooks/T09_visco_plastic_localisation.ipynb"><img src="images/T09.png" height="160" alt="Shear bands in shortening and in extension, with arrows for the flow"></a>
</p>

* **It runs on a laptop.** The models are chosen to be fast. The longest notebook takes a quarter
  of an hour on two cores, and nineteen of the twenty-three take six minutes or less, the one in three
  dimensions among them.
* **It is checked.** Every notebook tests its model against something from outside: an exact
  solution, a published benchmark or a conservation law. The checks are part of the lesson, and a
  notebook stops if one fails.
* **It has a book.** [*Modelling the Solid Earth*](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/releases/latest/download/Modelling-the-Solid-Earth.pdf) has a
  chapter for each notebook, for readers who have never seen a geodynamic model: the question, the ideas behind the model, one at a
  time and with drawings, and what to try. A last chapter shows how to make a model of your own.
* **It is ready for a class.** The folder [`course`](course/README.md) has a course of two hours, a plan for a semester, a
  script that tells you whether a laptop is ready, and the answers to all exercises.
* **It can be read without installing anything.** The notebooks are stored with their output, so
  GitHub shows every figure.

<p align="center">
  <a href="https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/releases/latest/download/Modelling-the-Solid-Earth.pdf"><img src="images/book.png" width="715" alt="Three pages of the book: the cover with a convecting box, the beginning of the chapter on mountain fronts, and a map and a diagram of the plates that drive a mantle"></a>
</p>

## The notebooks

The numbers give the order. Each notebook adds one thing to those before it, says what it needs, and
ends with exercises that have been tried. Runtimes are measured on two cores of a small cloud
machine, which a laptop should beat.

### Part 1: the numerical ladder

One process at a time, with solvers written in NumPy and short enough to read:
[`geodynkit`](geodynkit/README.md) holds them all.

| | Notebook | Runtime |
|---|---|---|
| 00 | [pyGMT for geodynamic model output](Notebooks/T00_pyGMT_for_model_output.ipynb) | 10 s |
| 01 | [Heat conduction, and why stability is not accuracy](Notebooks/T01_heat_conduction_and_stability.ipynb) | 10 s |
| 02 | [Diffusion in two dimensions: a cooling sill and a plume head](Notebooks/T02_two_dimensional_diffusion.ipynb) | 10 s |
| 03 | [Advection, and the diffusion you did not ask for](Notebooks/T03_advection_schemes.ipynb) | 10 s |
| 04 | [2-D Stokes flow, and how to know it is right](Notebooks/T04_stokes_flow_and_verification.ipynb) | 10 s |
| 05 | [Markers, a falling block, and why averaging matters](Notebooks/T05_markers_and_the_falling_block.ipynb) | 15 s |
| 06 | [Thermal convection and the Blankenbach benchmark](Notebooks/T06_thermal_convection_blankenbach.ipynb) | 1 min |

### Part 2: research tools

The same convection problem with [G-ADOPT](https://gadopt.org), a finite-element code for
geodynamics built on Firedrake. Notebooks that use it need [the container](#the-container), and those are
all that follow except T16, T20 and T22.

| | Notebook | Runtime |
|---|---|---|
| 07 | [G-ADOPT: finite elements, and the same plots](Notebooks/T07_gadopt_base_case.ipynb) | 4 min |
| 08 | [Faster models: the solver first, the cores second](Notebooks/T08_parallel_scaling.ipynb) | 6 min |

### Part 3: the lithosphere

Rock that breaks, remembers where it broke, and carries topography.

| | Notebook | Runtime |
|---|---|---|
| 09 | [Visco-plasticity and shear bands: what localises, and what sets its width](Notebooks/T09_visco_plastic_localisation.ipynb) | 5 min |
| 10 | [A rift that makes itself: strain weakening and what it needs](Notebooks/T10_rifting.ipynb) | 4 min |
| 11 | [A surface that moves, and something to float on](Notebooks/T11_free_surface.ipynb) | 3 min |
| 12 | [One rift or many: what the heat in a continent decides](Notebooks/T12_mode_selection.ipynb) | 14 min |
| 13 | [Push instead of pull: why mountains are harder to make than rifts](Notebooks/T13_shortening.ipynb) | 5 min |

### Part 4: the mantle

A slice through the whole mantle, without side walls, and then with plates on top of it.

| | Notebook | Runtime |
|---|---|---|
| 14 | [The annulus: a mantle without side walls](Notebooks/T14_annulus.ipynb) | 8 min |
| 15 | [Plates that drive a mantle: 250 million years in one slice](Notebooks/T15_plate_driven_annulus.ipynb) | 5 min |

### Part 5: mountain belts

What thick crust does with its heat and its weight, what sand can say about a mountain front, and why
mountains stand on old rifts. T16 and T20 need no container.

| | Notebook | Runtime |
|---|---|---|
| 16 | [Thickened crust and the thermal clock: when a mountain belt gets hot enough to melt](Notebooks/T16_thickened_crust_thermal_clock.ipynb) | 1 min |
| 17 | [What holds a mountain belt up: roots, and a plate that bends](Notebooks/T17_isostasy.ipynb) | 4 min |
| 18 | [Cold and hot mountains: what the temperature of a plate makes of them](Notebooks/T18_cold_and_hot_orogens.ipynb) | 8 min |
| 19 | [A plateau that flows: what melt does, and what the lowland allows](Notebooks/T19_melt_and_thick_crust.ipynb) | 15 min |
| 20 | [Sand in front of a bulldozer: the slope that a mountain front chooses](Notebooks/T20_critical_taper.ipynb) | 3 min |
| 21 | [Mountains on an old rift: heat says how hard, faults say where](Notebooks/T21_rift_inversion.ipynb) | 5 min |

### Part 6: the third dimension

What a slice cannot show: which currents are sheets and which are columns. It needs no container.

| | Notebook | Runtime |
|---|---|---|
| 22 | [Convection in three dimensions: columns, sheets and drops](Notebooks/T22_three_dimensions.ipynb) | 4 min |

### What builds on what

Each arrow leads from a notebook to one that takes up its ideas. All of them run by themselves, so nothing keeps you from starting in
the middle. The blue ones run in the conda environment, the orange ones in the container.

<!-- written by tools/check_manifest.py -->
```mermaid
%%{init: {"flowchart": {"nodeSpacing": 26, "rankSpacing": 28, "padding": 9}}}%%
flowchart TB
    T00["T00 to T06<br>the ladder"]
    T07["T07<br>G-ADOPT"]
    T09["T09<br>shear bands"]
    T14["T14, T15<br>the mantle and<br>its plates"]
    T08["T08<br>speed"]
    T10["T10 to T13<br>rifts and<br>mountains"]
    T20["T20<br>sand"]
    T22["T22<br>3-D"]
    T16["T16<br>heat, melt"]
    T17["T17<br>roots"]
    T21["T21<br>old rifts"]
    T19["T19<br>a plateau"]
    T18["T18<br>cold and hot"]
    T00 --> T07
    T07 --> T09 & T14 & T08
    T09 --> T10 & T20
    T08 --> T22
    T10 --> T16 & T17
    T16 --> T21 & T19
    T17 --> T19 & T18
    classDef conda fill:#dcebf7,stroke:#2b6ca3,color:#10314f
    classDef container fill:#fbe9d7,stroke:#b8722c,color:#4a2a0a
    class T00,T20,T22,T16 conda
    class T07,T09,T14,T08,T10,T17,T21,T19,T18 container
```
<!-- to here -->

### Ways through

* **One lecture and a practical:** T00, then T06. Convection, a benchmark and the plots, in a plain
  Python environment.
* **A course on numerical methods:** T01 to T06, one a week, then T07 and T08 to see what a
  research code does differently.
* **Tectonics:** T04 for the equations, T09 to T13 for shear bands, rifts and mountain belts,
  T16 to T19 for heat, roots and plateaus, T20 for the front of a mountain belt, T21 for what is left
  of the rift below it.
* **Mantle dynamics:** T06, T07, T14, T15 and T22.

### In a class

[`course/README.md`](course/README.md) is a course of two hours that you can take over as it is, with a guide to the installation
and notes for every step. It also has a plan for a semester. Beside it are

* [`course/WORDS.md`](course/WORDS.md), the words that geologists and modellers use, and the units;
* [`course/explore.ipynb`](course/explore.ipynb), three figures with sliders: the strength of a plate, a plate that bends, and
  the slope of a mountain front;
* [`course/ANSWERS.md`](course/ANSWERS.md), what comes out of the exercises at the end of the notebooks.

For a course of your own: the notebooks are stored with their output, so a lecture can show any figure without running
anything. For a practical, let everybody run the notebook as it is, then change one number in the cell called
`USER CONFIGURATION` and say beforehand what will happen.

The checks of a notebook belong to its original numbers. After a change, one that fails no longer stops the notebook: a
line below the cell says which it was, and the notebook goes on. Why it fails is a good question to ask.

## Running them

Clone the repository first, or download it as a zip file from GitHub:

```bash
git clone https://github.com/EarthByte/Geodynamics-pyGMT-tutorials.git
cd Geodynamics-pyGMT-tutorials
```

### The conda environment

Enough for Part 1, T16, T20 and T22, on Linux, macOS and Windows:

```bash
conda env create -f environment.yml
conda activate geodyn-pygmt
jupyter lab
```

If you have never used conda, [`course/SETUP.md`](course/SETUP.md) goes through it step by step. `python course/setup_check.py`
tells you in about a minute whether everything works.

pyGMT is a wrapper around the GMT library, which conda installs with it and pip does not. So
`pip install pygmt` alone is not enough.

`environment.yml` keeps out ipykernel 7.0 to 7.3. Those releases can leave a newly started kernel
idle with its first cell unread: the cell shows `[*]` and never finishes until the kernel is
restarted. In an older environment, `conda env update -f environment.yml` replaces the kernel.

### The container

Everything runs in one image, `ghcr.io/earthbyte/geodyn-pygmt`, for Intel and ARM processors. With
[Docker](https://docs.docker.com/get-docker/) installed, type this in the folder of the repository:

```bash
docker run --rm -p 8888:8888 -v "$PWD":/work -w /work \
  ghcr.io/earthbyte/geodyn-pygmt:0.10.0 jupyter lab --ip=0.0.0.0
```

and open the link that it prints, the one that starts with `http://127.0.0.1:8888`. The first start
downloads about 2.4 GB. On Windows put the command on one line, and in the command prompt write `%cd%`
for `$PWD`. On Linux, if `id -u` prints anything but 1000, add
`--user "$(id -u):$(id -g)" -e HOME=/tmp` after `--rm`, so that the notebooks can write to the folder.

On a [BinderHub](https://binderhub.readthedocs.io) with enough memory the suite runs without any
installation. Australian researchers and students can use the one of the
[Nectar Research Cloud](https://binderhub.rc.nectar.org.au/v2/gh/EarthByte/Geodynamics-pyGMT-tutorials/main?urlpath=lab/tree/Notebooks).

### From the command line

The models of the container notebooks are scripts, which also run on their own, finer, longer and on
several processors. [`tools/README.md`](tools/README.md) says how.

## What the models are tested against

| Model | Tested against | How well they agree | |
|---|---|---|---|
| Heat conduction | the spreading of a Gaussian | error falls with the square of the cell size | T01 |
| Stokes flow | manufactured solutions, with constant viscosity and with one that varies a millionfold | velocity and pressure: the same | T04 |
| Convection in a box | benchmark 1a of Blankenbach et al. (1989) | Nusselt number and velocity to 3 parts in a million, extrapolated from two grids | T06 |
| The same in G-ADOPT | the benchmark, and the model of T06 | velocity to 1 part in a million, Nusselt number to 0.7 %; temperatures to 0.0006 of the contrast | T07 |
| Convection in three dimensions | the benchmark of Busse et al. (1994), and T04's solver | Nusselt number to 0.03 %, extrapolated from two grids; a slice to rounding | T22 |
| Lithosphere at rest | the weight of the rock above each point | pressure to 3 MPa in 3 GPa | T11 |
| Force on a plate | the strength of rock that breaks under its own weight | 52.3 against 51.6 TN/m, pushed | T13 |
| Convection in an annulus | exact solutions for heat and for flow | third order in the cell size | T14 |
| Mantle driven by plates | a half-space that cools | heat flow within 5 % from 10 to 180 Myr | T15 |
| Rock that melts | an exact solution for the melting front | front to 0.5 % or better, energy to 3 parts in 100 000 | T16 |
| Free surface | the relaxation of a cosine load | time to 0.03 % | T17 |
| Floating base | the height at which a slab floats | 0.183 of its thickness against 0.182 | T17 |
| A wedge of sand | the slope at which it starts to slide, solved exactly by Dahlen (1984) | within 2 % on five bases | T20 |
| Melt in the flow model | the column of T16 | temperature to 0.4 K in a rise of 64 K | T19 |
| A stretched plate that cools | the column of T16 | temperature to 4 K while it falls by 60 K and more | tests |
| Any lithosphere on two processes | the same model on one | every field to 1 part in 100 000 | tests |

`python -m pytest` runs these checks and more. The tests of the finite-element models need the
container. Every change is tried on Linux, macOS and Windows, and a change to a model executes all
notebooks that use it.

## What is where

| | |
|---|---|
| [`Notebooks/`](Notebooks/) | the notebooks, executed |
| [`book/`](book/README.md) | the book: its text, its drawings and how it is built |
| [`course/`](course/README.md) | a course of two hours, a plan for a semester, words and units explained, figures with sliders, and the answers to the exercises |
| [`geodynkit/`](geodynkit/README.md) | solvers, rheology, exact solutions and the pyGMT panels, and how to use them for work of your own |
| [`tools/`](tools/README.md) | the finite-element models as scripts, and what builds the notebooks |
| [`tools/sources/`](tools/sources/) | the notebooks as plain Python: edit these, not the `.ipynb` files |
| [`tests/`](tests/) | the checks |
| [`PUBLISHING.md`](PUBLISHING.md) | how the container image is made and released |

[`Notebooks/README.md`](Notebooks/README.md) describes how a notebook is built and what all of them
have in common. [`CONTRIBUTING.md`](CONTRIBUTING.md) says how to ask, report and take part.

## Authors and citation

R. Dietmar Müller (The University of Sydney), D. Rhodri Davies, Sia Ghelichkhan and Hamish Brown (Australian National
University). When you cite the suite, name the version that you used. *Cite this repository*, at the right of its page on
GitHub, has the reference in APA and in BibTeX, made from [`CITATION.cff`](CITATION.cff). [`CONTRIBUTORS.md`](CONTRIBUTORS.md)
names everyone who has added something.

## Licence

Code (`geodynkit/`, `tools/`, code cells) is under the BSD 3-Clause licence, as is pyGMT; see
[`LICENSE`](LICENSE). Text and figures are under CC BY 4.0; see [`LICENSE-TEXT`](LICENSE-TEXT). The
division follows [CFDPython](https://github.com/barbagroup/CFDPython).

## Acknowledgements

The ladder of Part 1 follows the exercises of
[GeoModBox.jl](https://github.com/GeoSci-FFM/GeoModBox.jl) by Lukas Fuchs (Goethe-Universität
Frankfurt), written anew in Python. All that needs the container stands on
[G-ADOPT](https://github.com/g-adopt/g-adopt) and [Firedrake](https://www.firedrakeproject.org); T07
runs a demo of G-ADOPT as it is, and the models of T09 and T14 start from two others. The
sections of a notebook owe much to the
[roadmap for education resources](https://geodynamics.org/resources/2084/download/Education_resources_roadmap-v20240408.pdf)
of the Computational Infrastructure for Geodynamics. Plates come from the reconstruction of Müller et
al. (2022) through pyGPlates, the relief of T19 from ETOPO1, and the colours are Fabio Crameri's
scientific colour maps, which ship with GMT. Each notebook lists the papers that it uses.
