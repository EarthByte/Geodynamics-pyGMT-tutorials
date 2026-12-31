"""
What the container notebooks take from outside the repository has to be there.

T07 runs a demo that G-ADOPT installs with its package, and T15 reads a plate
reconstruction that the image carries. CI has no container and does not
execute those notebooks, so a G-ADOPT release or an image that moved either
one would go unnoticed until a student ran them. These tests say so at once.
They are skipped where G-ADOPT is not installed.
"""

import glob
import importlib.util
import os
import pathlib

import pytest

GADOPT = importlib.util.find_spec("gadopt")      # located, not imported
container_only = pytest.mark.skipif(GADOPT is None, reason="needs the container")


@container_only
def test_the_base_case_t07_runs_is_installed_with_gadopt():
    demo = pathlib.Path(GADOPT.origin).parent / "demos" / "mantle_convection" / "base_case"
    assert (demo / "base_case.py").is_file(), f"no base case in {demo}"


@container_only
def test_the_reconstruction_t15_reads_is_in_the_image():
    plate_dir = os.environ.get("GEODYN_PLATE_DIR", "/opt/plate-model")
    rotations = glob.glob(f"{plate_dir}/**/*.rot", recursive=True)
    topologies = (glob.glob(f"{plate_dir}/**/*.gpml", recursive=True)
                  + glob.glob(f"{plate_dir}/**/*.gpmlz", recursive=True))
    assert rotations, f"no rotation file under {plate_dir}"
    assert topologies, f"no topology file under {plate_dir}"
