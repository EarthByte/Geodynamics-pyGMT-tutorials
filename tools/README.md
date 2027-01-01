# The models from the command line

From T07 on the notebooks run their models as scripts, and those scripts work just as
well from a terminal. That is the way to go for a run that is longer, finer or one of
many. They need the container; everything below is typed in the root of the repository.

| Script | Model | Notebooks |
|---|---|---|
| `gadopt_lithosphere_case.py` | two visco-plastic layers at one instant: shear bands | T09 |
| `gadopt_rift_case.py` | three layers that stretch, yield and weaken | T10, T11 |
| `gadopt_orogen_case.py` | the same layers afloat, pushed or pulled, with a plateau or melting crust on request | T12, T13, T17–T19, T21 |
| `gadopt_annulus_case.py` | convection in an annulus, with or without plates | T14, T15 |
| `gadopt_scaling_case.py` | the time that a timestep takes | T08 |
| `plot_model.py` | pictures of what the models wrote | |

`--help` lists the options of each, with what they mean.

## One run

```bash
docker run --rm -v "$PWD":/work -w /work ghcr.io/earthbyte/geodyn-pygmt:0.10.0 \
  python3 tools/gadopt_orogen_case.py --mode extension --width-km 400 --nx 128 --ny 32 \
    --dt-max 5e-3 --steps 200 --time-myr 8 --out rift.npz --history rift.json

docker run --rm -v "$PWD":/work -w /work ghcr.io/earthbyte/geodyn-pygmt:0.10.0 \
  python3 tools/plot_model.py rift.npz --show strain_rate
```

This is the rift of T13. The first command prints one line for each timestep and ends with
a line that starts with `RESULT`, a summary in JSON. It leaves two files:

* **`rift.npz`**, the fields at the end on a regular grid, four points to a cell in each
  direction, with depth increasing down the rows. `x_km` and `depth_km` are the axes.
  `temperature` is in kelvin, `density` in kg/m³, `viscosity` in Pa s, `strain_rate` in 1/s,
  the pressures in Pa. `vx` and `vz` are in units of the velocity of the walls.
  `topography_km`, `upper_km` and `moho_km` run along the box: the height of the surface and
  the depths of the base of the upper crust and of the crust. States along the way are in the
  file too if the run was told to `--keep` them.
* **`rift.json`**, one record for each timestep: time, iterations, force on the walls,
  extremes of the topography, width of the deforming zone.

From Python the same thing is one call, which also reads the files back:

```python
from geodynkit.launch import launch
run = launch("tools/gadopt_orogen_case.py", "rift", mode="extension", width_km=400,
             nx=128, ny=32, dt_max=5e-3, steps=200, time_myr=8)
run.fields["moho_km"], run.steps[-1]["time_myr"], run.result["seconds"]
```

`launch_all` runs several models side by side.

## One run after another

A model can go on from where another one stopped, and the walls may then move the other way:

```bash
python3 tools/gadopt_orogen_case.py --mode extension --time-myr 6 --fill-to-km -1 \
  --save-state rift_state.npz --out rift.npz
python3 tools/gadopt_orogen_case.py --mode shortening --time-myr 6 \
  --start rift_state.npz --wait-myr 100 --heal --out mountains.npz
```

`--save-state` keeps the height of the surface, the layers, the temperature and the plastic strain, at full
resolution. `--start` takes them over, on the same mesh and with the same `--crust-km`. Before the walls move,
`--wait-myr` lets the plate conduct heat for as long as it says, and `--heal` makes broken rock as good as
new. `--fill-to-km` fills whatever lies below that height with sediment, after every step. T21 is made of
such runs. The state that a run has started from is in its output too, as `start_temperature`, `start_moho_km`
and so on.

## Finer and longer

Three things go together.

* **Cells** should be about square: `--nx` over `--ny` like width over depth.
* **Shear zones** are as wide as the plastic damper makes them, about 10 km for its default of
  3·10²¹ Pa s and in proportion to it. A finer mesh alone resolves the same zones better. For
  narrower ones, lower `--damper` with the size of the cells, and keep the zones wider than two
  cells.
* **Deformation** is velocity times time. `--time-myr` says where to stop; the timestep is
  `--dt-max` or what the Courant condition allows, whichever is shorter.

The rift above, after 8 Myr, on a small cloud machine:

| Cells | Damper | Time on one process, on two | Deepest basin | Thinnest crust | Half of the stretching within |
|---|---|---|---|---|---|
| 128 × 32 | 3·10²¹ Pa s | 3.1 min, 2.8 min | 9.7 km | 14.5 km | 15.1 km |
| 256 × 64 | 3·10²¹ Pa s | 14.1 min, 10.3 min | 9.7 km | 14.7 km | 15.0 km |
| 256 × 64 | 1.5·10²¹ Pa s | –, 11.2 min | 9.0 km | 14.2 km | 8.5 km |

The finer mesh finds the same rift. The lower damper finds one that is half as wide.

## On several processors

```bash
mpiexec -n 2 python3 tools/gadopt_orogen_case.py ...
```

Dividing a model changes nothing in its result, and `tests/test_drivers.py` holds the scripts to
that. What it gains depends on the size, as the table shows and T08 explains: a small model is
hardly faster on two processes than on one, while two small models side by side finish in the
time of one. So divide a model when it is large, and run them side by side when they are many.

## What a run says about itself

* `steps_not_converged` counts the steps in which the iteration for the flow ended before it had
  converged. More iterations (`--max-iters`) help, or a shorter timestep.
* `level_set_excursion` is how far the level sets that mark the layers have strayed outside the
  range from 0 to 1. A run stops by itself at 0.05, with its last state saved and the reason in
  `failure`. It happens where a layer has been drawn out to the thickness of a cell or two, and a
  finer mesh takes the model further.
* A number is worth quoting when it no longer changes with the mesh and the timestep. Halve
  both, separately, before trusting one.

## The notebooks and their data

The `.ipynb` files in `Notebooks/` are made from the sources in `tools/sources/`:

```bash
python3 tools/build_notebooks.py T13               # run it and write the notebook
python3 tools/build_notebooks.py T13 --text-only   # only the text has changed: keep the outputs
```

With `GEODYN_REUSE=1` in the environment a notebook reads back the models it has run before, as
long as neither their options nor the code have changed. That saves the time of the models while
one works on a figure.

`build_book.py` makes the book, and `add_reference.py` adds to its list of references. [`book/README.md`](../book/README.md) says
how they are used.

Two notebooks read data that a script here has prepared: `t12_sweeps.py` runs the models behind the
map of T12 and writes `t12_sweeps.json`, and `eastern_tibet.py` cuts the relief that T19 uses from
a public grid and writes `eastern_tibet.nc`.
