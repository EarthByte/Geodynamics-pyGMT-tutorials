"""
Tests for the figure checks and the panels in ``geodynkit.plotting``.

``check_text`` is a guard, so each test asks the question that matters for a
guard: does it stay quiet on a good figure, and does it speak up on a bad one?
The panels draw with pyGMT and are tested where pyGMT is installed.
"""

import os
import pathlib
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from geodynkit import plotting  # noqa: E402


def _two_panels():
    x = np.linspace(0.0, 100.0, 50)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0))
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


def _label_at(y, **how):
    """A panel with a line that falls from 10 to 0, a gap in it, and a label at the height ``y``."""
    x = np.linspace(0.0, 10.0, 21)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(x, np.where((x > 7) & (x < 8), np.nan, 10 - x))
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.text(4.5, y, "solidus", fontsize=10, va="center", **how)
    fig.tight_layout()
    return fig, ax


def test_check_text_catches_a_curve_through_a_label():
    fig, ax = _label_at(5.0)
    with pytest.raises(plotting.FigureTextError, match="annotation 'solidus' has a curve"):
        plotting.check_text(fig)
    ax.texts[0].set_position((1.0, 2.0))                 # the same label beside the curve
    plotting.check_text(fig)
    ax.lines[0].set_visible(False)
    ax.texts[0].set_position((4.5, 5.0))                 # and on a curve that nobody sees
    plotting.check_text(fig)
    plt.close(fig)


def test_check_text_catches_a_line_along_the_tops_of_the_letters():
    fig, ax = _label_at(5.0)
    ax.lines[0].remove()
    fig.canvas.draw()
    box = ax.texts[0].get_window_extent()
    for share, crossed in ((0.88, True), (1.3, False)):
        height = ax.transData.inverted().transform((0, box.y0 + share * box.height))[1]
        line = ax.axhline(height)
        if crossed:
            with pytest.raises(plotting.FigureTextError, match="running through it"):
                plotting.check_text(fig)
        else:
            plotting.check_text(fig)
        line.remove()
    plt.close(fig)


def test_check_text_catches_a_curve_through_the_key_of_a_legend():
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([0, 1], [-0.9, -0.9], label="model")
    ax.set(xlim=(0, 1), ylim=(-1, 1))
    ax.legend(loc="center", frameon=False)
    plotting.check_text(fig)                             # nothing is in the way yet
    key = ax.get_legend().legend_handles[0].get_window_extent()
    ax.axvline(ax.transData.inverted().transform((0.5 * (key.x0 + key.x1), 0))[0], color="k")
    with pytest.raises(plotting.FigureTextError, match="legend entry 'model' has a curve"):
        plotting.check_text(fig)
    plt.close(fig)


def test_check_text_catches_points_and_curves_under_a_legend():
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([0, 1], [0, 1], label="model")
    ax.legend(loc="center", frameon=False)
    with pytest.raises(plotting.FigureTextError, match="legend entry 'model' has a curve"):
        plotting.check_text(fig)
    plt.close(fig)
    for draw in ("plot", "scatter"):
        fig, ax = plt.subplots(figsize=(5, 3))
        style = {"ls": "none", "marker": "o"} if draw == "plot" else {}
        getattr(ax, draw)([0.1, 0.505, 0.9], [0.1, 0.5, 0.9], **style)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.text(0.5, 0.5, "liquidus", va="center", ha="center")
        with pytest.raises(plotting.FigureTextError, match="a point running through it"):
            plotting.check_text(fig)
        plt.close(fig)


def test_check_text_lets_text_with_a_plate_or_a_halo_through():
    from matplotlib import patheffects

    for how in ({"bbox": {"fc": "white", "ec": "none"}}, {"path_effects": [patheffects.withStroke(linewidth=3, foreground="w")]}):
        fig, _ = _label_at(5.0, **how)
        plotting.check_text(fig)
        plt.close(fig)
    fig, _ = _label_at(5.0, bbox={"fc": "none", "ec": "k"})        # a frame alone does not help
    with pytest.raises(plotting.FigureTextError):
        plotting.check_text(fig)
    plt.close(fig)


# What readers with the three kinds of colour blindness see, from Machado et al. (2009),
# https://doi.org/10.1109/TVCG.2009.113: matrices for linear RGB, at full severity.
SEEN = {
    "everybody else": np.eye(3),
    "no red cones": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "no green cones": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
}


def _closest(colours, reader):
    """The smallest distance between two of the colours in CIELAB."""
    rgb = np.array([matplotlib.colors.to_rgb(c) for c in colours])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    linear = np.clip(linear @ np.transpose(SEEN[reader]), 0, 1)
    xyz = linear @ np.transpose([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    f = np.cbrt(np.maximum(xyz / [0.9505, 1.0, 1.089], 0.008856))
    lab = np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)
    return min(np.linalg.norm(a - b) for i, a in enumerate(lab) for b in lab[i + 1:])


@pytest.mark.parametrize("reader", SEEN)
def test_the_line_colours_stay_apart_for_every_reader(reader):
    given = [entry["color"] for entry in plt.rcParams["axes.prop_cycle"]]
    assert given == list(plotting.LINES)
    assert _closest(given, reader) > 25


def test_the_colours_that_matplotlib_comes_with_would_not_do():
    five = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
    assert min(_closest(five, reader) for reader in SEEN) < 10


def test_check_text_judges_size_as_printed():
    fig, ax = _two_panels()
    plotting.check_text(fig, min_points=7.0)                    # 9 pt as drawn
    with pytest.raises(plotting.FigureTextError, match="below 7 pt"):
        # 27.9 cm wide on screen, reproduced in a 9 cm column: 9 pt becomes 2.9 pt
        plotting.check_text(fig, min_points=7.0, print_width_cm=9.0)
    plt.close(fig)


def test_check_text_ignores_ticks_beyond_a_logarithmic_axis():
    fig, ax = plt.subplots(figsize=(5, 2))
    ax.semilogy([0, 1], [1e-9, 1e-2])
    ax.set_ylim(3e-10, 3e-2)                            # matplotlib keeps a label at 1e-12, below the figure
    fig.tight_layout()
    fig.canvas.draw()
    assert min(tick.get_loc() for tick in ax.yaxis.get_major_ticks()) < 3e-10
    plotting.check_text(fig)
    plt.close(fig)


def test_check_text_ignores_labels_that_are_not_drawn():
    fig, ax = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for a in ax:
        a.plot([0, 1], [0, 1])
        a.set_xlabel("x")
    ax[0].set_ylabel("y")
    ax[1].text(0.6, 0.2, "hidden", visible=False)
    ax[1].text(0.6, 0.2, "shown")
    fig.tight_layout()
    assert plotting.check_text(fig) > 0
    plt.close(fig)


def test_check_text_refuses_a_title_and_accepts_panel_letters():
    fig, ax = _two_panels()
    plotting.letter(ax, ["geotherm", "viscosity"])
    fig.tight_layout()
    assert ax[0].get_title(loc="left") == r"$\mathbf{a}$  geotherm"
    assert ax[1].get_title(loc="left") == r"$\mathbf{b}$  viscosity"
    plotting.check_text(fig)                    # panel letters are not titles

    ax[0].set_title("Profiles")
    with pytest.raises(plotting.FigureTextError, match="title 'Profiles"):
        plotting.check_text(fig)
    plotting.check_text(fig, allow_title=True)
    ax[0].set_title("")
    fig.suptitle("Two profiles")
    with pytest.raises(plotting.FigureTextError, match="title 'Two profiles'"):
        plotting.check_text(fig)
    plt.close(fig)


def test_check_text_catches_lettering_that_is_cut_off():
    fig, ax = plt.subplots(figsize=(4, 2))
    ax.plot([0, 1], [0, 1])
    ax.set_ylabel("height of the surface / thickness of the slab")          # longer than the figure is high
    fig.tight_layout()
    with pytest.raises(plotting.FigureTextError, match="runs out of the figure"):
        plotting.check_text(fig)
    ax.set_ylabel("height of the surface\n/ thickness of the slab")
    fig.tight_layout()
    plotting.check_text(fig)
    plt.close(fig)


def test_check_text_catches_a_legend_that_is_wider_than_its_panel():
    def figure(**legend):
        fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.6))
        for name in ("with a weak zone", "without one"):
            axes[0].plot([0, 1], [0, 0], label=name)
        axes[0].set_ylim(-0.1, 1)
        axes[0].legend(frameon=False, **legend)
        fig.tight_layout()
        return fig

    with pytest.raises(plotting.FigureTextError, match="'without one' stands on the frame of a panel"):
        plotting.check_text(figure(ncols=2, loc="upper left"))
    plotting.check_text(figure(loc="upper left"))                                       # one above the other, they fit
    plotting.check_text(figure(ncols=1, loc="upper center", bbox_to_anchor=(0.5, -0.2)))   # and so they do outside
    plt.close("all")


def test_check_text_lets_a_plate_stand_on_a_frame():
    fig, ax = plt.subplots(figsize=(4, 2.6))
    ax.plot([0, 1], [0, 1])
    ax.set_xlim(0, 1)
    fig.tight_layout()
    label = ax.text(1.0, 0.4, "today", ha="center")
    with pytest.raises(plotting.FigureTextError, match="'today' stands on the frame"):
        plotting.check_text(fig)
    label.set_bbox(dict(facecolor="white", edgecolor="none"))
    plotting.check_text(fig)
    ax.spines["right"].set_visible(False)
    label.set_bbox(None)
    plotting.check_text(fig)
    plt.close(fig)


def test_check_text_looks_at_nothing_that_belongs_to_a_hidden_frame():
    fig, ax = plt.subplots(figsize=(4, 2))
    ax.plot([0, 1], [0, 1])
    ax.set_position([0, 0, 1, 1])                       # its ticks would stand outside
    with pytest.raises(plotting.FigureTextError, match="tick label"):
        plotting.check_text(fig)
    ax.set_axis_off()
    assert plotting.check_text(fig) == 0
    plt.close(fig)


def test_the_key_of_a_scatter_plot_ends_with_its_legend():
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.scatter([0.1, 0.5, 0.95], [0.1, 0.2, 0.9], label="model")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    plotting.check_text(fig)                             # the last point is as high as the legend, and far from it
    plt.close(fig)


def test_letter_takes_one_panel_a_list_or_a_grid():
    fig, ax = plt.subplots(2, 2)
    plotting.letter(ax)
    assert [a.get_title(loc="left") for a in ax.ravel()] == [
        rf"$\mathbf{{{c}}}$" for c in "abcd"]
    plotting.letter(ax[0, 0], ["only"], start="c")
    assert ax[0, 0].get_title(loc="left") == r"$\mathbf{c}$  only"
    with pytest.raises(ValueError, match="4 panels and 2 notes"):
        plotting.letter(ax, ["one", "two"])
    plt.close(fig)


def test_finish_checks_before_it_shows(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(True))
    fig, ax = _two_panels()
    plotting.finish(fig)
    assert shown == [True]
    ax[1].set_title("A title")
    with pytest.raises(plotting.FigureTextError):
        plotting.finish(fig)
    assert shown == [True]                      # refused before it was shown
    plt.close(fig)


def test_finish_refuses_a_figure_wider_than_a_page():
    fig, _ = plt.subplots(figsize=(plotting.PAGE + 0.5, 3))
    with pytest.raises(ValueError, match="wider than a page"):
        plotting.finish(fig)
    plt.close(fig)


def test_fonts_of_a_colour_bar_make_up_for_its_length():
    assert plotting.bar_fonts(15, 8, 9) == dict(FONT_ANNOT_PRIMARY="8.0p", FONT_LABEL="9.0p")
    assert plotting.bar_fonts(3.75, 8, 9) == dict(FONT_ANNOT_PRIMARY="16.0p", FONT_LABEL="18.0p")


def test_panels_refuse_a_label_that_runs_off():
    pytest.importorskip("pygmt")
    x = np.linspace(0.0, 400.0, 41)
    z = np.linspace(0.0, 100.0, 11)
    field = np.add.outer(z, x)
    assert plotting.box_frame() == ["WSne", "xaf+ldistance (km)", "yaf+ldepth (km)"]
    plotting.field_panel(field, x, z, stamp="t = 2 Myr", width_cm=10.0)
    with pytest.raises(plotting.FigureTextError, match="stamp"):
        plotting.field_panel(field, x, z, width_cm=6.0,
                             stamp="a stamp far too long for a panel six centimetres wide")
    with pytest.raises(plotting.FigureTextError, match="colour-bar label"):
        plotting.field_panel(field, x, z, width_cm=6.0,
                             label="log@-10@- of a quantity with a very long name indeed")


def _tip(fig, tmp_path, dpi=200):
    """Where a blue arrow's tip lies from the red dot at its tail: (cm right, cm up)."""
    path = tmp_path / "arrow.png"
    fig.savefig(path, dpi=dpi)
    im = plt.imread(path)[..., :3]
    red = (im[..., 0] > 0.7) & (im[..., 1] < 0.4) & (im[..., 2] < 0.4)
    blue = (im[..., 2] > 0.7) & (im[..., 0] < 0.4) & (im[..., 1] < 0.4)
    ty, tx = (v.mean() for v in np.where(red))
    ys, xs = np.where(blue)
    far = np.argmax(np.hypot(xs - tx, ys - ty))
    return (xs[far] - tx) * 2.54 / dpi, (ty - ys[far]) * 2.54 / dpi


@pytest.mark.parametrize("vx, vz, right, up", [
    (1.0, 0.0, 0.7, 0.0),          # along x
    (0.0, 1.0, 0.0, -0.7),         # vz > 0 is downwards on a depth section
    (-1.0, -1.0, -0.495, 0.495),   # up and to the left, and still 0.7 cm long
])
def test_quiver_draws_the_longest_arrow_at_the_stated_length(tmp_path, vx, vz, right, up):
    """Measured on the drawn figure, because GMT's units and its angle on a
    reversed axis are what the helper exists to get right."""
    pygmt = pytest.importorskip("pygmt")
    x = np.linspace(0.0, 1000.0, 11)
    z = np.linspace(0.0, 400.0, 5)
    u = np.zeros((5, 11))
    w = np.zeros((5, 11))
    u[2, 5], w[2, 5] = vx, vz
    fig = pygmt.Figure()
    fig.basemap(region=[0, 1000, 0, 400], projection="X15c/-6c", frame=["wsne"])
    assert plotting.quiver(fig, x, z, u, w, every=1, target_cm=0.7,
                           fill="blue", pen="0.7p,blue") == pytest.approx(np.hypot(vx, vz))
    fig.plot(x=[500.0], y=[200.0], style="c0.06c", fill="red")
    assert _tip(fig, tmp_path) == pytest.approx((right, up), abs=0.04)


def test_quiver_keeps_a_head_on_a_short_arrow(tmp_path):
    """A quarter of the longest arrow still shows which way it points: the
    widest part of it is at the far end, not a bare tick."""
    pygmt = pytest.importorskip("pygmt")
    x = np.linspace(0.0, 1000.0, 11)
    z = np.linspace(0.0, 400.0, 5)
    u = np.zeros((5, 11))
    u[1, 2], u[3, 7] = 1.0, 0.25
    fig = pygmt.Figure()
    fig.basemap(region=[0, 1000, 0, 400], projection="X15c/-6c", frame=["wsne"])
    plotting.quiver(fig, x, z, u, np.zeros_like(u), every=1, target_cm=0.7,
                    fill="blue", pen="0.7p,blue")      # the short one: 0.175 cm, under the 0.2 cm head
    path = tmp_path / "heads.png"
    fig.savefig(path, dpi=600)
    im = plt.imread(path)[..., :3]
    blue = (im[..., 2] > 0.6) & (im[..., 0] < 0.5) & (im[..., 1] < 0.5)
    short = blue[blue.shape[0] // 2:]                 # the lower arrow is the short one
    columns = np.where(short.any(axis=0))[0]
    thickness = short[:, columns].sum(axis=0)
    shaft, head = thickness[: len(columns) // 3].max(), thickness[len(columns) // 2:].max()
    assert head >= 2 * shaft, f"shaft {shaft} px, head {head} px: no arrowhead"


def test_annulus_arrows_point_where_the_flow_goes(tmp_path):
    pygmt = pytest.importorskip("pygmt")
    for theta, (ur, ut), right, up in ((90.0, (1.0, 0.0), 0.0, 0.5),     # radial, at the top
                                       (0.0, (0.0, 1.0), 0.0, 0.5),      # anticlockwise, at the right
                                       (90.0, (0.0, 1.0), -0.5, 0.0)):   # anticlockwise, at the top
        th = np.radians(theta)
        angle, length, _ = plotting._arrows(
            np.array([ur * np.cos(th) - ut * np.sin(th)]),
            np.array([ur * np.sin(th) + ut * np.cos(th)]), 0.5)
        fig = pygmt.Figure()
        fig.basemap(region=[0, 360, 1.22, 2.22], projection="P10c", frame=["xa90", "ya0.5"])
        with pygmt.config(PROJ_LENGTH_UNIT="c"):
            fig.plot(x=[theta], y=[1.7], style="v0.15c+e+a40+gblue+n0.25c",
                     direction=[angle, length], pen="0.4p,blue")
        fig.plot(x=[theta], y=[1.7], style="c0.06c", fill="red")
        assert _tip(fig, tmp_path) == pytest.approx((right, up), abs=0.04)


def test_streamlines_leave_matplotlib_as_they_found_it():
    """The integration borrows matplotlib; it must not switch the backend or
    leave a figure behind, or the next line plot in the notebook never shows."""
    class Page:
        def __init__(self):
            self.lines = []

        def plot(self, x, y, pen):
            self.lines.append((np.asarray(x), np.asarray(y)))

    x = np.linspace(0.0, 1000.0, 51)
    z = np.linspace(0.0, 400.0, 21)
    X, Z = np.meshgrid(x, z)
    k, m = 2 * np.pi / 500.0, np.pi / 400.0
    vx = -np.cos(k * X) * np.cos(m * Z) * m
    vz = -np.sin(k * X) * np.sin(m * Z) * k

    backend, open_figures = matplotlib.get_backend(), plt.get_fignums()
    page = Page()
    n = plotting.streamlines(page, x, z, vx, vz, density=1.0)
    assert n > 10 and 0 < len(page.lines) <= n
    assert all(xs.min() >= 0.0 and xs.max() <= 1000.0 for xs, _ in page.lines)
    assert matplotlib.get_backend() == backend
    assert plt.get_fignums() == open_figures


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


def test_a_format_with_a_name_changes_nothing_in_the_pictures(tmp_path):
    """Two figures, drawn in turns, with pyGMT as it is and with the format spelled out."""
    pytest.importorskip("pygmt")
    script = """
import sys
import pygmt
from geodynkit import plotting
calls, call = [], pygmt.clib.Session.call_module
pygmt.clib.Session.call_module = lambda self, module, args: calls.append((module, args)) or call(self, module, args)
if sys.argv[1] == "named":
    plotting.name_the_format()
    plotting.name_the_format()                       # twice is once
one, two = pygmt.Figure(), pygmt.Figure()
for fig in (one, two, one):
    fig.basemap(region=[0, 1, 0, 1], projection="X4c", frame=True)
    fig.text(x=0.5, y=0.5, text="here")
one.savefig("one.png", dpi=80), two.savefig("two.png", dpi=80)
print(sorted({args[1] for module, args in calls if module == "figure"}))
"""
    root, found = str(pathlib.Path(__file__).resolve().parent.parent), {}
    for way in ("plain", "named"):
        (tmp_path / way).mkdir()
        done = subprocess.run([sys.executable, "-c", script, way], cwd=tmp_path / way, capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": root})
        assert done.returncode == 0, done.stderr[-2000:]
        found[way] = done.stdout.strip()
        assert sorted(f.name for f in (tmp_path / way).iterdir()) == ["one.png", "two.png"]
    assert found == dict(plain="['-']", named="['-zpdf']")
    for name in ("one.png", "two.png"):
        assert np.array_equal(plt.imread(tmp_path / "plain" / name), plt.imread(tmp_path / "named" / name))


def test_field_stack_with_two_panels_in_a_row(tmp_path):
    """Four panels in two rows take the room of two in height, and no more in width."""
    pytest.importorskip("pygmt")
    x, z = np.linspace(0.0, 200.0, 41), np.linspace(0.0, 50.0, 11)
    fields = [np.outer(z, np.cos(x / 30.0 + k)) for k in range(4)]
    size = {}
    for name, some, across in (("tall", fields[:2], 1), ("square", fields, 2)):
        fig = plotting.field_stack(some, x, z, label="f", across=across, width_cm=12.0 if across == 1 else 24.9)
        fig.savefig(tmp_path / f"{name}.png", dpi=50)
        size[name] = plt.imread(tmp_path / f"{name}.png").shape
    assert size["square"][0] == pytest.approx(size["tall"][0], abs=10)       # GMT letters a wide page larger
    assert size["square"][1] - size["tall"][1] == pytest.approx(12.9 / 2.54 * 50, abs=6)
    with pytest.raises(ValueError, match="do not fill"):
        plotting.field_stack(fields[:3], x, z, across=2)


def test_panels_span_the_box_for_nodes_and_for_cell_centres():
    """A 500 km box is drawn to 500 km whichever way the field is sampled.

    Node coordinates end at the box's edge. Cell centres end half a cell
    short of it, and the frame used to end there with them.
    """
    pytest.importorskip("pygmt")
    nodes = np.linspace(0.0, 500.0, 26)
    centres = (np.arange(25) + 0.5) * 20.0
    for coords in (nodes, centres):
        field = np.add.outer(coords, coords)
        fig = plotting.field_panel(field, coords, coords, label="f")
        assert np.allclose(fig.region, [0.0, 500.0, 0.0, 500.0])
        fig = plotting.field_stack([field, field], coords, coords, label="f")
        assert np.allclose(fig.region, [0.0, 500.0, 0.0, 500.0])


def test_no_panel_takes_a_title():
    """What a figure shows is said in the text beside it."""
    import inspect

    for name in plotting.__all__:
        thing = getattr(plotting, name)
        if inspect.isfunction(thing):
            assert "title" not in inspect.signature(thing).parameters, name
