"""The film at the top of the README, in short."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pygmt")
ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name", ["short.gif", "short.mp4"])
def test_a_short_film(tmp_path, name):
    film = tmp_path / name
    subprocess.run([sys.executable, str(ROOT / "tools" / "film.py"), str(film), "--until", "1", "--pictures", "3"],
                   check=True, cwd=tmp_path, timeout=600)
    if film.suffix == ".gif":
        from PIL import Image

        picture = Image.open(film)
        frames = [np.asarray((picture.seek(i), picture.convert("RGB"))[1]) for i in range(picture.n_frames)]
    else:
        import imageio.v3 as iio

        frames = list(iio.imread(film))
    assert len(frames) == 3
    # The sand moves: the pictures differ, and only in a part of them.
    changed = np.any(np.abs(frames[0].astype(int) - frames[2]) > 40, axis=-1).mean()
    assert 0.001 < changed < 0.3
