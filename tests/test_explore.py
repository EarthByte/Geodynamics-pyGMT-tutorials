"""
The figures with sliders: the numbers under them are those of the notebooks, and the lettering stays legible
wherever the sliders stand.
"""

import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from geodynkit import explore, plotting  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def numbers(draw, **values):
    fig, found = draw(**values)
    plt.close(fig)
    return found


@pytest.mark.parametrize("moho, force, plate", [(450, 98.1, 126), (550, 47.2, 97), (700, 13.9, 73), (850, 6.2, 58)])
def test_a_plate_is_as_strong_as_in_T18(moho, force, plate):
    found = numbers(explore.strength_figure, moho=moho)
    assert abs(found["force"] / force - 1) < 0.02 and abs(found["plate"] - plate) < 1


def test_what_makes_a_plate_weaker():
    force = {name: numbers(explore.strength_figure, **values)["force"] for name, values in {
        "": {}, "hotter": {"moho": 650}, "pulled": {"way": "pulled"}, "weak": {"faults": "weak"}, "slower": {"speed": 0.1}}.items()}
    assert all(value < force[""] for name, value in force.items() if name)


@pytest.mark.parametrize("fault, dip, slope", [(9.5, 2.5, 1.6), (12.0, 3.0, 2.2)])
def test_a_mountain_front_is_as_steep_as_in_T20(fault, dip, slope):
    assert abs(numbers(explore.wedge_figure, rock=30, fault=fault, dip=dip)["slope"] - slope) < 0.05


def test_a_plate_bends_and_floats():
    wide, stiff = numbers(explore.bending_figure, width=600), numbers(explore.bending_figure, elastic=100, width=60)
    assert abs(wide["middle"] / wide["afloat"] - 1) < 0.1                    # a wide range floats
    assert stiff["middle"] > 4 * stiff["afloat"]                             # a stiff plate carries a narrow one
    pushed = numbers(explore.bending_figure, push=90)
    assert pushed["middle"] < 0 < pushed["high"] and abs(pushed["pushed"] / pushed["folds"] - 0.9) < 1e-9


EVERYWHERE = {
    explore.strength_figure: dict(moho=(400, 550, 900), crust=(25, 60), way=("pushed", "pulled"), faults=("sound", "weak"), speed=(0.1, 10.0)),
    explore.bending_figure: dict(elastic=(5, 25, 100), width=(20, 200, 600), height=(1.0, 8.0), push=(0, 95)),
    explore.wedge_figure: dict(rock=(15, 30, 45), fault=(1, 12, 20), dip=(0, 3, 10)),
}


@pytest.mark.parametrize("draw", EVERYWHERE, ids=lambda f: f.__name__)
def test_the_lettering_is_legible_wherever_the_sliders_stand(draw):
    seen = 0
    for values in itertools.product(*EVERYWHERE[draw].values()):
        settings = dict(zip(EVERYWHERE[draw], values))
        if settings.get("fault", 0) >= settings.get("rock", 90):
            with pytest.raises(ValueError, match="does not slip"):
                draw(**settings)
            continue
        fig, _ = draw(**settings)
        fig.tight_layout()
        plotting.check_text(fig)
        plt.close(fig)
        seen += 1
    assert seen > 15


@pytest.mark.parametrize("name, says", [("strength", "It takes 47.0 TN/m to shorten this plate"), ("bending", "fold by itself under 112 TN/m"),
                                        ("wedge", "The fault has 63 % of the friction")])
def test_the_sliders_open_at_what_the_page_says(name, says, monkeypatch, capsys):
    widgets = pytest.importorskip("ipywidgets")
    monkeypatch.setattr(widgets, "interactive_output", lambda show, controls: show(**{key: c.value for key, c in controls.items()}))
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    getattr(explore, name)()
    assert says in capsys.readouterr().out


def test_the_stored_notebook_is_that_of_its_source(tmp_path):
    pytest.importorskip("nbformat")
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        from build_notebooks import build
    finally:
        sys.path.pop(0)
    stored = json.loads((ROOT / "course" / "explore.ipynb").read_text(encoding="utf-8"))
    wanted = build(ROOT / "tools" / "sources" / "explore.py")
    assert ["".join(c["source"]) for c in stored["cells"]] == [c["source"] for c in wanted["cells"]]
    assert not any(c.get("outputs") for c in stored["cells"])
