#!/usr/bin/env python3
"""
A film of two wedges of sand, one of them in the rain. It is the moving picture at the top of the README.

It is also an example to copy, and it works the way T00 describes. The model runs once and keeps many of
its stages. Then every stage is drawn as a picture, by several processes at a time, and in the end the
pictures are put together.

    python tools/film.py                       # images/T20.gif, two to three minutes on two cores
    python tools/film.py wedges.mp4            # the same as a video, for a talk
"""

import argparse
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from geodynkit import launch, sandbox  # noqa: E402

SAND = dict(friction=30, base=15, length=36, cells=(144, 8))
RAIN = 0.1
LENGTH, TOP, SCALE = 30.0, 3.8, 0.55    # what the film shows, in thicknesses of the layer, and centimetres for each
LIGHT, DARK, BLUE = (236, 209, 156), (170, 112, 66), (78, 108, 132)
LAYERS = [LIGHT, DARK, LIGHT, DARK, BLUE, DARK, LIGHT, DARK]                    # from the base up
FAILING = [tuple(int(0.45 * c) for c in colour) for colour in LAYERS]           # the same where the sand fails


def draw(stages, path):
    """One picture: both wedges at the same time."""
    import pygmt
    import xarray as xr

    fig = pygmt.Figure()
    # The layers have the numbers 0 to 1. Where the sand fails, 1 is added, and that gives the darker colour.
    pygmt.makecpt(cmap=",".join("/".join(map(str, colour)) for colour in LAYERS + FAILING), series=[0, 2, 0.125])
    x, y = np.arange(0, LENGTH + 0.01, 0.04), np.arange(0, TOP + 0.01, 0.04)
    for i, (stage, word) in enumerate(zip(stages, ("dry", "in the rain"))):
        if i:
            fig.shift_origin(yshift=f"-{TOP * SCALE + 0.25}c")
        shown = stage.layers(x, y) + (stage.strain_rate(x, y) > 0.3)
        fig.grdimage(xr.DataArray(shown, coords={"y": y, "x": x}, dims=("y", "x")), region=[0, LENGTH, 0, TOP],
                     projection=f"X{LENGTH * SCALE}c/{TOP * SCALE}c", cmap=True, nan_transparent=True)
        fig.plot(x=stage.x, y=stage.height, pen="0.7p,black")
        fig.basemap(frame=["WSne" if i else "Wsne", "xa5f1", "ya1"])
        fig.text(x=LENGTH, y=TOP, text=f"{word}, pulled by {stage.time:4.1f}", justify="RT",
                 offset="-0.2c/-0.12c", font="11p,Helvetica-Bold")
    fig.savefig(path, dpi=130)
    return path


def make(film, until=40.0, pictures=100):
    """Pull the sheet by ``until`` thicknesses of the layer, and write the film with so many ``pictures``."""
    from PIL import Image

    times = tuple(np.linspace(0, until, pictures + 1)[1:])
    with tempfile.TemporaryDirectory() as folder, launch.workers() as pool:
        runs = [pool.submit(sandbox.experiment, until, stages=times, rain=rain, **SAND) for rain in (0.0, RAIN)]
        pairs = zip(*(run.result().stages for run in runs))
        pages = [pool.submit(draw, pair, f"{folder}/{i:04d}.png") for i, pair in enumerate(pairs)]
        frames = [Image.open(page.result()).convert("RGB") for page in pages]

    if film.suffix == ".gif":
        # All pictures share the colours of the last one. That keeps the file small, and nothing flickers.
        colours = frames[-1].quantize(48, dither=Image.Dither.NONE)
        frames = [frame.quantize(palette=colours, dither=Image.Dither.NONE) for frame in frames]
        frames[0].save(film, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                       duration=[90] * (len(frames) - 1) + [2500])              # milliseconds
    else:
        import imageio.v3 as iio
        # Video formats want a width and a height that are multiples of 16.
        width, height = (16 * (side // 16) for side in frames[0].size)
        iio.imwrite(film, np.stack([np.asarray(frame)[:height, :width] for frame in frames]), fps=12)
    print(f"{film}: {len(frames)} pictures of {frames[0].width} by {frames[0].height}, {film.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("film", nargs="?", default=ROOT / "images" / "T20.gif", type=pathlib.Path)
    parser.add_argument("--until", type=float, default=40.0, help="how far the sheet is pulled, in thicknesses of the layer")
    parser.add_argument("--pictures", type=int, default=100)
    make(**vars(parser.parse_args()))
