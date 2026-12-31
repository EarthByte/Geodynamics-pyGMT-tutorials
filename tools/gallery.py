#!/usr/bin/env python3
"""
The pictures at the top of the README, taken from the notebooks.

Each is one figure of an executed notebook, scaled down. Run this after a
notebook in the list has been rebuilt:

    python3 tools/gallery.py

The moving picture above them comes from film.py. explore.png, on the pages of
the course, is a screenshot of JupyterLab.
"""

import base64
import io
import json
import pathlib

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
#: notebook: (which of its figures, counted from 1; height of the picture in pixels)
PICTURES = {"T22": (2, 500), "T15": (3, 500), "T12": (2, 500),
            "T19": (6, 400), "T06": (2, 400), "T09": (1, 400)}


def figures(notebook):
    """The figures of an executed notebook, in order."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        for output in cell.get("outputs", []):
            png = output.get("data", {}).get("image/png")
            if png:
                yield Image.open(io.BytesIO(base64.b64decode("".join(png))))


def main():
    folder = ROOT / "images"
    folder.mkdir(exist_ok=True)
    for name, (number, height) in PICTURES.items():
        notebook = next((ROOT / "Notebooks").glob(f"{name}_*.ipynb"))
        picture = list(figures(notebook))[number - 1].convert("RGB")
        picture = picture.resize((round(picture.width * height / picture.height), height), Image.LANCZOS)
        out = folder / f"{name}.png"
        picture.quantize(256, dither=Image.Dither.NONE).save(out, optimize=True)
        print(f"{out.relative_to(ROOT)}: {picture.width} by {picture.height}, {out.stat().st_size // 1024} kB")


if __name__ == "__main__":
    main()
