#!/usr/bin/env python3
"""Does this computer have what the course needs?

Run it at home, a few days before the course, in a terminal in which the environment
`geodyn-pygmt` is active:

    python course/setup_check.py

It looks for the packages, solves a small model, draws it with pyGMT, starts several
processes and runs the first notebook from top to bottom. That takes about a minute. The
last line says READY or NOT READY.

It also works in the container, where it says that all notebooks can be run.
"""

import importlib
import importlib.util
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1]
PICTURE = SUITE / "course" / "setup_check.png"
PACKAGES = ("numpy", "scipy", "xarray", "pandas", "matplotlib", "pygmt", "netCDF4", "imageio",
            "ipywidgets", "ipykernel", "jupyterlab")
NEEDS_CONTAINER = "T07 to T15, T17 to T19 and T21"


def python():
    if sys.version_info < (3, 12):
        raise RuntimeError("the notebooks need Python 3.12 or later")
    return f"{platform.python_version()} on {platform.system()} ({platform.machine()})"


def package(name):
    module = importlib.import_module(name)
    version = getattr(module, "__version__", "")
    if name == "ipykernel" and version.startswith(("7.0.", "7.1.", "7.2.", "7.3.")):
        raise RuntimeError(f"{version} can leave a notebook hanging. Update the environment: "
                           "conda env update -f environment.yml")
    return version


def gmt():
    from pygmt.clib import Session

    with Session() as session:
        return session.info["version"]


def small_model():
    """Convection on 32 by 32 cells (T06), for 200 steps."""
    from geodynkit.convection import ConvectionModel

    began = time.perf_counter()
    model = ConvectionModel(nx=32, nz=32, Ra=1e4)
    model.run(tol=0.0, max_steps=200)
    if not 0.4 < model.T.mean() < 0.6:
        raise RuntimeError(f"its mean temperature is {model.T.mean():.2f} and should be about one half")
    return f"200 steps in {time.perf_counter() - began:.1f} s"


def picture():
    from geodynkit import plotting
    from geodynkit.convection import ConvectionModel

    model = ConvectionModel(nx=24, nz=24, Ra=1e4)
    model.run(tol=0.0, max_steps=400)
    fig = plotting.field_panel(model.T, model.x, model.z, kind="temperature", label="temperature",
                               xlabel="x", ylabel="depth", series=[0, 1, 0.02], width_cm=10.0)
    PICTURE.unlink(missing_ok=True)
    fig.savefig(PICTURE)
    return f"{PICTURE.relative_to(SUITE)}: open it, you should see hot rock rising on one side"


def processes():
    """Two processes at a time, as T20 uses them."""
    from geodynkit import launch, sandbox

    with launch.workers(2) as pool:
        slopes = list(pool.map(sandbox.critical_slope, [30.0, 30.0], [10.0, 20.0]))
    if slopes != [sandbox.critical_slope(30.0, 10.0), sandbox.critical_slope(30.0, 20.0)]:
        raise RuntimeError("they return other numbers than one process does")
    return f"{os.cpu_count()} processors"


def notebook():
    """The first notebook, from top to bottom, in a kernel of its own."""
    source = next((SUITE / "Notebooks").glob("T00_*.ipynb"))
    with tempfile.TemporaryDirectory() as folder:
        began = time.perf_counter()
        done = subprocess.run(
            [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--output-dir", folder,
             "--ExecutePreprocessor.timeout=300", str(source)],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode:
            raise RuntimeError((done.stderr.strip().splitlines() or ["it ended without a message"])[-1])
    return f"{time.perf_counter() - began:.0f} s"


def check(label, test, *args):
    """Run one test, print a line about it, and say whether it was passed."""
    try:
        said, passed = test(*args), True
    except Exception as problem:
        said, passed = f"{type(problem).__name__}: {problem}", False
    print(f"  {'OK  ' if passed else 'FAIL'}  {label:<20} {said}", flush=True)
    return passed


def main():
    sys.path.insert(0, str(SUITE))
    print(f"Setup check for the course, in {SUITE}\n")
    passed = [check("Python", python)]
    passed += [check(name, package, name) for name in PACKAGES]
    passed += [check("GMT", gmt), check("a small model", small_model), check("a picture", picture),
               check("several processes", processes), check("a whole notebook", notebook)]

    print()
    if importlib.util.find_spec("gadopt"):
        print("G-ADOPT is here as well, so every notebook of the suite can be run.")
    else:
        print(f"G-ADOPT is not here. Only {NEEDS_CONTAINER} need it, in the container.")
    if all(passed):
        print("\nREADY: everything that the course needs works on this computer.")
    else:
        print("\nNOT READY. Look for the lines with FAIL, and in course/SETUP.md under 'If something fails'.\n"
              "Then run this check again. If you are stuck, send its output to whoever teaches the course.")
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
