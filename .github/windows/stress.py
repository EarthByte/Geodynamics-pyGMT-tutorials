"""Draw the figures of the notebooks over and over until something breaks or the time is up.

    python .github/windows/stress.py MINUTES [LAYERS]

Prints one line per figure to a file of its own, so that what a dead process had done is on record.
"""
import faulthandler
import os
import sys
import time

faulthandler.enable()
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), ".."))
import numpy as np
import pygmt

from geodynkit import plotting

CALLS = {"modules": 0, "sessions": 0}
_call, _create = pygmt.clib.Session.call_module, pygmt.clib.Session.create


def call_module(self, module, args):
    CALLS["modules"] += 1
    CALLS["last"] = module
    return _call(self, module, args)


def create(self, name):
    CALLS["sessions"] += 1
    return _create(self, name)


pygmt.clib.Session.call_module, pygmt.clib.Session.create = call_module, create


def activate(self):
    """As pyGMT does it, but with a format that GMT does not take for an empty string."""
    with pygmt.clib.Session() as lib:
        lib.call_module(module="figure", args=[self._name, "-zpdf"])


if os.environ.get("SPARE") == "1":
    pygmt.Figure._activate_figure = activate


def draw(n, show=False):
    nx, nz = (96, 48) if n % 2 else (200, 100)
    x, z = (np.arange(nx) + 0.5) / nz, (np.arange(nz) + 0.5) / nz
    X, Z = np.meshgrid(x, z)
    f = np.sin(3 * X + n) * np.cos(5 * Z)
    if n % 3:
        fig = plotting.field_panel(f, x, z, kind="velocity", label="speed", vx=np.cos(3 * X), vz=np.sin(3 * Z),
                                   every=8, contours=0.25, xlabel="x", ylabel="z", depth_down=False, width_cm=14.0)
    else:
        fig = plotting.field_stack([f, f ** 2, -f], x, z, stamps=["one", "two", "three"], label="field",
                                   xlabel="x", ylabel="z")
    if show:
        fig.show()
    else:
        fig._repr_png_()


def loop(minutes, show=False):
    record = open(f"stress_{os.getpid()}.txt", "w", buffering=1)
    start, n = time.time(), 0
    while time.time() - start < 60 * minutes:
        try:
            draw(n, show)
        except OSError as error:
            record.write(f"BROKEN at figure {n}: {error} in {CALLS}\n")
            print(f"BROKEN at figure {n}: {error} in {CALLS}", flush=True)
            raise
        n += 1
        record.write(f"{n} figures, {CALLS['sessions']} sessions, {time.time() - start:.0f} s\n")
    record.write("SOUND\n")
    print(f"SOUND: {n} figures, {CALLS}", flush=True)


if __name__ == "__main__":
    loop(float(sys.argv[1]))
