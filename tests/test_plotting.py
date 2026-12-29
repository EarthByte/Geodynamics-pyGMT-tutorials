"""
Tests for the figure checks and the stacked panels in ``geodynkit.plotting``.

``check_text`` is a guard, so each test asks the question that matters for a
guard: does it stay quiet on a good figure, and does it speak up on a bad one?
``field_stack`` draws with pyGMT and is tested where pyGMT is installed.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from geodynkit import plotting  # noqa: E402


def _two_panels():
    x = np.linspace(0.0, 100.0, 50)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(x, np.sqrt(x), label="conductive")
    ax[0].plot(x, 0.1 * x, label="advective")
    ax[0].set(xlabel="distance (km)", ylabel="temperature (K)")
    ax[0].legend(fontsize=9)
    ax[1].semilogx(1e18 * (1.0 + x**4), x)
    ax[1].set(xlabel="viscosity (Pa s)", ylabel="depth (km)")
    ax[1].invert_yaxis()
    fig.tight_layout()
    return fig, ax


def test_check_text_accepts_a_clean_figure():
    fig, _ = _two_panels()
    assert plotting.check_text(fig) > 10        # it did look at the tick labels
    plt.close(fig)


def test_check_text_catches_overlapping_labels():
    fig, ax = _two_panels()
    ax[0].text(50.0, 5.0, "solidus", fontsize=10)
    ax[0].text(52.0, 5.0, "liquidus", fontsize=10)
    with pytest.raises(plotting.FigureTextError, match="overlaps"):
        plotting.check_text(fig)
    plt.close(fig)


def test_check_text_catches_crowded_tick_labels():
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1])
    ax.set_xticks(np.linspace(0.0, 1.0, 41))
    fig.tight_layout()
    with pytest.raises(plotting.FigureTextError, match="tick label"):
        plotting.check_text(fig)
    plt.close(fig)


def test_check_text_judges_size_as_printed():
    fig, ax = _two_panels()
    plotting.check_text(fig, min_points=7.0)                    # 9 pt as drawn
    with pytest.raises(plotting.FigureTextError, match="below 7 pt"):
        # 27.9 cm wide on screen, reproduced in a 9 cm column: 9 pt becomes 2.9 pt
        plotting.check_text(fig, min_points=7.0, print_width_cm=9.0)
    plt.close(fig)


def test_check_text_ignores_labels_that_are_not_drawn():
    fig, ax = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for a in ax:
        a.plot([0, 1], [0, 1])
        a.set_xlabel("x")
    ax[0].set_ylabel("y")
    ax[1].text(0.5, 0.5, "hidden", visible=False)
    ax[1].text(0.5, 0.5, "shown")
    fig.tight_layout()
    assert plotting.check_text(fig) > 0
    plt.close(fig)



def test_field_stack_draws_one_panel_per_field(tmp_path):
    pygmt = pytest.importorskip("pygmt")
    x = np.linspace(0.0, 400.0, 81)
    z = np.linspace(0.0, 100.0, 21)
    X, Z = np.meshgrid(x, z)
    fields = [np.sin(X / 60.0 + k) * Z for k in range(3)]

    seen = []
    fig = plotting.field_stack(fields, x, z, stamps=["a  first", "b  second", "c  third"],
                               kind="temperature", label="a field", unit="K",
                               each=lambda fig, i: seen.append(i), width_cm=12.0)

    assert isinstance(fig, pygmt.Figure)
    assert seen == [0, 1, 2]                    # once per panel, top to bottom

    # Each further panel adds its own height and one gap to the page, and
    # nothing else: the colourbar and the distance axis are drawn once.
    dpi, width_cm, gap_cm = 50, 12.0, 0.35
    panel_cm = width_cm * z.max() / x.max()
    one, three = tmp_path / "one.png", tmp_path / "three.png"
    plotting.field_stack(fields[:1], x, z, width_cm=width_cm,
                         gap_cm=gap_cm).savefig(one, dpi=dpi)
    fig.savefig(three, dpi=dpi)
    added = plt.imread(three).shape[0] - plt.imread(one).shape[0]
    assert added == pytest.approx(2 * (panel_cm + gap_cm) / 2.54 * dpi, abs=3)
