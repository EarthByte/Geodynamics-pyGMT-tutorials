"""
pyGMT plotting helpers for geodynamic model output.

Verified against pyGMT 0.19.0 / GMT 6.5.0. Every idiom here was executed, not
inferred from documentation — including the two that are easy to get wrong
(see ``quiver`` and ``box_projection``).

Conventions: fields are ``(nz, nx)``; ``x`` is distance, ``z`` is depth
positive downwards; ``vz > 0`` is downwards.

Figures carry no titles. What a figure shows is said in the text beside it, as
a journal's caption would; the artwork keeps panel letters and the labels that
identify the data (a run's name, a time, a parameter value). Line plots go
through :func:`finish`, which refuses a title, lettering under 7 pt and text
set on top of other text.
"""

import sys

import numpy as np
import xarray as xr

from . import checks

__all__ = [
    "to_grid",
    "box_projection",
    "box_frame",
    "field_panel",
    "field_stack",
    "blocks",
    "quiver",
    "streamlines",
    "annulus_panels",
    "bar_fonts",
    "name_the_format",
    "set_headless",
    "check_text",
    "letter",
    "finish",
    "FigureTextError",
    "SCM",
]

#: Sensible Crameri scientific colour maps for common geodynamic fields.
#: These ship with GMT under the ``SCM/`` section — no extra package needed.
#: Note ``roma`` runs red -> blue with *increasing* value, so temperature
#: wants ``reverse=True`` to put hot at the red end.
SCM = {
    "temperature": ("SCM/roma", True),
    "temperature_anomaly": ("SCM/vik", False),
    "viscosity": ("SCM/lajolla", False),
    "strain_rate": ("SCM/batlow", False),
    "density": ("SCM/broc", False),
    "composition": ("SCM/batlow", False),
    "velocity": ("SCM/batlow", False),
}


def name_the_format():
    """Hand GMT no empty string when a figure is taken up, which on Windows can end the session.

    Whatever pyGMT draws begins with the GMT module ``figure``, called with the
    name of the figure and "-" for "no format, the figure stays with pyGMT". To
    GMT that dash is an option without a value. It replaces the spaces in the
    value all the same, and its function for this (``gmt_strrepc``, GMT 6.5 to
    6.7) steps over the end of an empty string and carries on in the memory
    behind it, up to the next zero. On Linux and macOS there is one close by. On
    Windows it now and then changes the bookkeeping of the heap, and the kernel
    dies, once in a few hundred figures.

    An option that has a value does not get there. "-zpdf" means the same as "-"
    in every other respect: pictures come out identical and no file is left
    behind. On Windows this is done when the package is imported.
    """
    from pygmt.clib import Session

    call = Session.call_module
    if getattr(call, "names_the_format", False):
        return

    def call_module(self, module, args):
        if module == "figure" and isinstance(args, list) and args[1:] == ["-"]:
            args = [args[0], "-zpdf"]
        return call(self, module, args)

    call_module.names_the_format = True
    Session.call_module = call_module


if sys.platform == "win32":
    try:
        name_the_format()
    except ImportError:               # the solvers work without pyGMT
        pass


def set_headless():
    """Stop pyGMT trying to open an external PDF viewer.

    Inside Jupyter ``fig.show()`` renders an inline PNG and works headless
    already. In a plain ``.py`` driver it shells out to the OS viewer and will
    hang on a headless machine — call this first in any script.
    """
    import pygmt

    pygmt.set_display(method="none")


# --------------------------------------------------------------------------
# Line plots: the size at which they are read, and colours that everybody can tell apart
# --------------------------------------------------------------------------
# A page of a paper or of the tutorial book is 17 cm wide. The figures are drawn at the size they have
# there, PAGE inches wide at most, so that letters of 7.5 and 8 points are as large as those of a journal.
PAGE = 6.7
SIZES = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
         "legend.title_fontsize": 7.5, "legend.handlelength": 1.7, "legend.labelspacing": 0.35, "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
         "lines.linewidth": 1.2, "lines.markersize": 4, "figure.dpi": 150}

# Blue, orange, green, red and violet, which matplotlib hands out as C0 to C4. About one man in
# twelve cannot tell red from green as others do. To them two of matplotlib's own five colours look
# the same: green and red, or green and orange, or blue and violet. These five stay apart for all
# (tests/test_plotting.py measures it).
LINES = ("#1b4e8c", "#ee9a1a", "#0b7a63", "#b81c14", "#cc55ee")


def _use_style():
    try:
        import matplotlib
        from cycler import cycler
    except ImportError:            # only the figures need matplotlib
        return
    matplotlib.rcParams.update(SIZES)
    matplotlib.rcParams["axes.prop_cycle"] = cycler(color=LINES)
    if "ipykernel" in sys.modules:                     # in a notebook, with twice the pixels
        from matplotlib_inline.backend_inline import set_matplotlib_formats

        set_matplotlib_formats("retina")


_use_style()


# --------------------------------------------------------------------------
# ... and a check that the lettering is legible
# --------------------------------------------------------------------------
class FigureTextError(ValueError):
    """Raised by :func:`check_text` for lettering that is too small, or that something else crosses."""


def _lettering(fig):
    """Every piece of text matplotlib will actually draw in ``fig``."""
    found = []

    def add(text, what):
        if text is not None and text.get_visible() and text.get_text().strip():
            found.append((what, text))

    def add_legend(legend):
        if legend is not None and legend.get_visible():
            add(legend.get_title(), "legend title")
            for entry in legend.get_texts():
                add(entry, "legend entry")

    for text in fig.texts:
        add(text, "figure text")
    for legend in fig.legends:
        add_legend(legend)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        add(ax.title, "title")
        add(getattr(ax, "_left_title", None), "panel label")
        add(getattr(ax, "_right_title", None), "panel label")
        for axis, name in ((ax.xaxis, "x"), (ax.yaxis, "y")) if ax.axison else ():
            add(axis.label, f"{name}-axis label")
            add(axis.get_offset_text(), f"{name}-axis offset")
            ticks = list(axis.get_major_ticks()) + list(axis.get_minor_ticks())
            with np.errstate(all="ignore"):              # a logarithmic axis has no place for zero
                lo, hi, *places = axis.get_transform().transform(np.array(
                    [*sorted(axis.get_view_interval()), *(tick.get_loc() for tick in ticks)], dtype=float))
            slack = 1e-6 * (hi - lo)
            for tick, place in zip(ticks, places):
                # A tick outside the view keeps its label object but is not drawn.
                if lo - slack <= place <= hi + slack:
                    add(tick.label1, f"{name} tick label")
                    add(tick.label2, f"{name} tick label")
        for text in ax.texts:
            add(text, "annotation")
        add_legend(ax.get_legend())
    return found


def _with_its_key(text, box):
    """``box`` of an entry of a legend, stretched over the piece of line or patch beside its words."""
    from matplotlib.transforms import Bbox

    legend = text.axes.get_legend()
    keys = [key for key, entry in zip(legend.legend_handles, legend.get_texts()) if entry is text and key is not None]
    frame = legend.get_window_extent()                   # the key of a scatter plot claims more room than it has
    sides = [np.clip(side, frame.x0, frame.x1) for key in keys
             for side in (key.get_window_extent().x0, key.get_window_extent().x1)]
    return Bbox.from_extents(min([box.x0, *sides]), box.y0, max([box.x1, *sides]), box.y1)


def _has_a_plate(text):
    """Whether something stands behind ``text`` that keeps it readable: an opaque plate or a halo."""
    plate = text.get_bbox_patch()
    return bool(text.get_path_effects()) or (plate is not None and plate.get_facecolor()[3] * (plate.get_alpha() or 1) > 0.6)


def _letters(box, inset_px=1.5):
    """The part of ``box`` that letters fill. Few go down to its foot, but nearly every word has one that goes up to its head."""
    from matplotlib.transforms import Bbox

    return Bbox.from_extents(box.x0 + inset_px, box.y0 + 0.2 * box.height, box.x1 - inset_px, box.y1 - 0.04 * box.height)


def _on_a_frame(fig, text, box):
    """Whether the frame of a panel runs through ``text``, or through the legend that it belongs to."""
    from matplotlib.transforms import Bbox

    if _has_a_plate(text):
        return False
    inner, legend = _letters(box), text.axes.get_legend() if text.axes is not None else None
    if legend is not None and text in legend.get_texts():
        if legend.get_frame_on() and legend.get_frame().get_facecolor()[3] > 0.6:
            return False
        inner = Bbox.union([_letters(_with_its_key(entry, entry.get_window_extent())) for entry in legend.get_texts()])
    if inner.width <= 0 or inner.height <= 0:
        return False
    for ax in fig.axes:
        if not (ax.get_visible() and ax.axison):
            continue
        frame = ax.bbox
        for side, at in dict(left=frame.x0, right=frame.x1).items():
            if (side in ax.spines and ax.spines[side].get_visible() and inner.x0 < at < inner.x1
                    and inner.y0 < frame.y1 and inner.y1 > frame.y0):
                return True
        for side, at in dict(bottom=frame.y0, top=frame.y1).items():
            if (side in ax.spines and ax.spines[side].get_visible() and inner.y0 < at < inner.y1
                    and inner.x0 < frame.x1 and inner.x1 > frame.x0):
                return True
    return False


def _crossed(ax, text, box):
    """Whether a curve or a point of ``ax`` runs through ``text``, which covers ``box``.

    Text with an opaque plate or a halo behind it stays readable, and is let through.
    """
    from matplotlib.transforms import Bbox

    if _has_a_plate(text):
        return False
    inner = Bbox.intersection(_letters(box), ax.bbox)    # what leaves the panel is not drawn
    if inner is None or inner.width <= 0 or inner.height <= 0:
        return False

    def holds(points):
        points = np.ma.filled(np.ma.asarray(points, dtype=float), np.nan).reshape(-1, 2)
        return bool(np.any((points[:, 0] > inner.x0) & (points[:, 0] < inner.x1)
                           & (points[:, 1] > inner.y0) & (points[:, 1] < inner.y1)))

    for line in ax.lines:
        if not line.get_visible():
            continue
        path = line.get_transform().transform_path(line.get_path()).cleaned(remove_nans=True)
        drawn = line.get_linestyle() not in ("None", "none", " ", "") and line.get_linewidth() > 0
        if drawn and len(path.vertices) > 1 and path.intersects_bbox(inner, filled=False):
            return True
        if line.get_marker() not in ("None", "none", None, " ", "") and holds(path.vertices):
            return True
    return any(holds(c.get_offset_transform().transform(c.get_offsets()))
               for c in ax.collections if c.get_visible() and len(c.get_offsets()) > 1)


def check_text(fig, min_points=7.0, print_width_cm=None, tolerance_px=1.0,
               allow_title=False):
    """Check the lettering of a matplotlib figure, and raise if it is not legible.

    Four things make a figure unreadable however good the data are: text set on
    top of other text, text with a line through it, text that runs out of the figure, and
    text too small to read at the size it is printed. All are easy to produce and easy to miss by eye, so
    this looks for them after the figure is laid out. It walks every piece of text
    matplotlib will draw (tick labels, axis labels, legend entries, annotations,
    panel letters) and raises :class:`FigureTextError` naming the offenders if

    * the bounding boxes of any two overlap,
    * a curve or a point runs through an annotation, or through the words or the key of an
      entry of a legend,
    * the frame of a panel runs through any, as when a legend is wider than its panel,
    * any reaches beyond the edge of the figure, where it is cut off,
    * any is smaller than ``min_points``, or
    * a panel or the figure carries a title (unless ``allow_title``): what a
      figure shows belongs in the text beside it. Panel letters, set with
      :func:`letter`, are not titles.

    ``print_width_cm`` is the width the figure will be reproduced at. A figure
    drawn 28 cm wide and printed in an 18 cm column shrinks its lettering by the
    same ratio, and it is the printed size that has to clear ``min_points``.
    Leave it as ``None`` to judge the figure at the size it was drawn.

    Returns the number of text items checked, so a caller can confirm the check
    looked at something.
    """
    fig.canvas.draw()                      # lay everything out first
    renderer = fig.canvas.get_renderer()
    scale = 1.0
    if print_width_cm is not None:
        scale = print_width_cm / (fig.get_figwidth() * 2.54)

    boxes, problems = [], []
    heading = getattr(fig, "_suptitle", None)
    for what, text in _lettering(fig):
        box = text.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        label = " ".join(text.get_text().split())[:40]
        if not allow_title and (what == "title" or text is heading):
            problems.append(f"title '{label}': say what the figure shows in the "
                            "text beside it")
        size = text.get_fontsize() * scale
        if size < min_points - 1e-9:
            problems.append(f"{what} '{label}' is {size:.1f} pt, below {min_points:g} pt")
        if (box.x0 < fig.bbox.x0 - tolerance_px or box.x1 > fig.bbox.x1 + tolerance_px
                or box.y0 < fig.bbox.y0 - tolerance_px or box.y1 > fig.bbox.y1 + tolerance_px):
            problems.append(f"{what} '{label}' runs out of the figure")
        if _on_a_frame(fig, text, box):
            problems.append(f"{what} '{label}' stands on the frame of a panel")
        boxes.append((what, label, box))
        if what in ("annotation", "legend entry", "legend title") and text.axes is not None:
            if _crossed(text.axes, text, _with_its_key(text, box) if what == "legend entry" else box):
                problems.append(f"{what} '{label}' has a curve or a point running through it")

    t = tolerance_px
    for i, (what_a, label_a, a) in enumerate(boxes):
        for what_b, label_b, b in boxes[i + 1:]:
            if (a.x0 + t < b.x1 and b.x0 + t < a.x1
                    and a.y0 + t < b.y1 and b.y0 + t < a.y1):
                problems.append(f"{what_a} '{label_a}' overlaps {what_b} '{label_b}'")

    if problems:
        raise FigureTextError("figure lettering is not legible:\n  "
                              + "\n  ".join(problems))
    return len(boxes)


def letter(axes, notes=None, start="a"):
    """Letter the panels of a matplotlib figure: **a**, **b**, ... above each
    panel's top-left corner.

    ``notes`` puts what distinguishes each panel after its letter, in plain
    type: ``letter(ax, ["explicit", "implicit"])``. Takes one ``Axes``, a list,
    or the array ``plt.subplots`` returns, lettered in reading order.
    """
    axes = np.atleast_1d(axes).ravel()
    notes = [""] * len(axes) if notes is None else list(notes)
    if len(notes) != len(axes):
        raise ValueError(f"{len(axes)} panels and {len(notes)} notes")
    for k, (ax, note) in enumerate(zip(axes, notes)):
        tag = rf"$\mathbf{{{chr(ord(start) + k)}}}$"
        ax.set_title(f"{tag}  {note}" if note else tag, loc="left", fontsize=8.5)


def finish(fig, **check):
    """Lay a matplotlib figure out, check its lettering, and show it.

    The last line of every line plot in the suite. ``check`` is passed to
    :func:`check_text`. In a notebook that has been changed, crowded lettering is
    reported and the figure is shown as it is (:mod:`geodynkit.checks`).
    """
    import matplotlib.pyplot as plt

    if fig.get_figwidth() > PAGE + 0.01:
        raise ValueError(f"a figure of {fig.get_figwidth():.1f} inches is wider than a page, which has {PAGE}")
    fig.tight_layout()
    try:
        check_text(fig, **check)
    except FigureTextError:
        if checks.as_published():
            raise
        print("with your changes the lettering of this figure gets crowded")
    plt.show()


def _stamp(fig, x, y, text, points, colour):
    """A panel's stamp at its top-left corner, on a translucent plate.

    The plate is what keeps the stamp readable wherever it lands: on the pale
    middle of a colour map, or over arrows and contours.
    """
    plate = "black@45" if colour == "white" else "white@25"
    fig.text(x=x, y=y, text=text, justify="LT", font=f"{points}p,Helvetica-Bold,{colour}",
             fill=plate, clearance="0.1c/0.1c", no_clip=True)


def bar_fonts(length_cm, numbers=8, label=9):
    """Fonts, for ``pygmt.config``, that a colour bar of this length needs to have letters of these sizes in points.

    GMT makes the letters of a bar smaller the shorter it is, by the square root of
    its length over 15 cm. On a bar of 6 cm a font of 8 points comes out with 5.
    """
    grow = (15.0 / length_cm) ** 0.5
    return dict(FONT_ANNOT_PRIMARY=f"{grow * numbers:.1f}p", FONT_LABEL=f"{grow * label:.1f}p")


def _fits(text, points, room_cm, what):
    """Raise if ``text`` at ``points`` is wider than ``room_cm``.

    GMT sets its own text and reports no extents, so this estimates them: a
    glyph is taken as 0.58 of the point size, the average of bold Helvetica and
    generous for regular, and GMT's escape sequences take no room. It exists
    to stop a label that runs off the panel, not to measure one. In a notebook that
    has been changed the label is drawn anyway.
    """
    import re

    plain = re.sub(r"@[-+~#!%_:;]|@[\[<].*?@[\]>]", "", str(text))
    width = len(plain) * 0.58 * points * 2.54 / 72.0
    if width > room_cm and checks.as_published():
        raise FigureTextError(
            f"{what} '{plain}' needs about {width:.1f} cm at {points:g} pt and "
            f"has {room_cm:.1f} cm")


# --------------------------------------------------------------------------
# numpy -> xarray -> GMT
# --------------------------------------------------------------------------
def to_grid(field, x, z, name="field"):
    """Wrap a ``(nz, nx)`` array as a GMT-ready Cartesian ``xarray.DataArray``.

    GMT's requirements, enforced in ``pygmt.clib.conversion.dataarray_to_matrix``:

    * exactly two dimensions;
    * dimension order ``(rows, cols)`` == ``(y, x)``;
    * **both coordinate vectors evenly spaced** — a stretched or graded mesh
      must be resampled first, because GMT silently substitutes a uniform
      increment and only emits a ``RuntimeWarning``;
    * dimension *names* are free — ``lat``/``lon`` are not required.
    """
    from pygmt.enums import GridRegistration, GridType

    field = np.asarray(field, dtype=float)
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    if field.shape != (z.size, x.size):
        raise ValueError(
            f"field shape {field.shape} does not match (z, x) = {(z.size, x.size)}"
        )
    for label, c in (("x", x), ("z", z)):
        d = np.diff(c)
        if d.size and not np.allclose(d, d[0], rtol=1e-6):
            raise ValueError(
                f"{label} coordinates must be evenly spaced for GMT; "
                "resample the field onto a uniform grid first."
            )

    da = xr.DataArray(field, dims=("z", "x"), coords={"z": z, "x": x}, name=name)
    # Already the defaults for an in-memory array, but the accessor resets
    # after arithmetic or Dataset slicing, so be explicit.
    da.gmt.registration = GridRegistration.GRIDLINE
    da.gmt.gtype = GridType.CARTESIAN
    return da


# --------------------------------------------------------------------------
# Cartesian box geometry
# --------------------------------------------------------------------------
def box_projection(box_x, box_z, width_cm=15.0, depth_down=True,
                   height_cm=None):
    """Return ``(region, projection)`` for a true-aspect box section.

    A **negative height reverses the y-axis**, which is how you get depth
    increasing downwards. This is the key non-obvious idiom for geodynamic
    sections and is not called out in the pyGMT docs.

    Give ``height_cm`` when the two axes are not both distances — a depth-time
    section, say — and a true aspect ratio would mean nothing.
    """
    if height_cm is None:
        height_cm = width_cm * float(box_z) / float(box_x)
    region = [0.0, float(box_x), 0.0, float(box_z)]
    sign = "-" if depth_down else ""
    return region, f"X{width_cm}c/{sign}{height_cm}c"


def _box_length(c):
    """Length of the box that a coordinate vector spans from zero.

    Node coordinates run from zero to the length of the box. Cell centres, as
    the finite-difference notebooks have them, stop half a cell short of it,
    and the image GMT draws for them covers that half cell too.
    """
    c = np.asarray(c, dtype=float)
    step = c[1] - c[0]
    centres = np.isclose(c[0], 0.5 * step, rtol=1e-6, atol=0.0)
    return float(c[-1] + 0.5 * step) if centres else float(c[-1])


def box_frame(xlabel="distance (km)", ylabel="depth (km)",
              xa=None, xf=None, ya=None, yf=None):
    """Readable wrapper around GMT's ``-B`` syntax.

    Passing ``None`` for the tick intervals lets GMT choose them, which is
    usually right and keeps notebooks uncluttered.
    """
    xspec = f"xa{xa}f{xf}" if xa is not None else "xaf"
    yspec = f"ya{ya}f{yf}" if ya is not None else "yaf"
    return ["WSne", f"{xspec}+l{xlabel}", f"{yspec}+l{ylabel}"]


# --------------------------------------------------------------------------
# Velocity arrows
# --------------------------------------------------------------------------
def _arrows(vx, vy, longest_cm):
    """``(angle, length)`` for GMT's ``-Sv``, the longest vector ``longest_cm`` long.

    The angle is anticlockwise from the x-axis *of the data*: GMT measures it
    in the user's frame, so on a section with depth increasing downwards a
    positive ``vy`` points down the page without any sign change here. The
    length is a plot length in centimetres.
    """
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)
    speed = np.hypot(vx, vy)
    vmax = float(np.nanmax(speed)) if speed.size else 0.0
    if not np.isfinite(vmax) or vmax == 0.0:
        return None, None, 0.0
    return np.degrees(np.arctan2(vy, vx)), longest_cm * speed / vmax, vmax


def quiver(fig, x, z, vx, vz, every=10, target_cm=0.7, size="0.2c",
           fill="black", pen="0.7p,black"):
    """Plot a decimated velocity field as Cartesian arrows.

    There is **no** ``pygmt.Figure.grdvector`` — no grid-in / arrows-out
    one-liner — so we decimate in numpy and call ``Figure.plot(style="v...")``.

    Three things about ``-Sv``, each measured on a drawn figure rather than read
    off the documentation (GMT 6.5.0; ``tests/test_plotting.py`` repeats the
    measurements):

    1. With a reversed y-axis the angle is measured in the *user* frame and
       **does** honour the flip. So for ``vz`` positive downwards you must NOT
       negate it; doing so points every arrow backwards.
    2. Arrow length is a **plot** length in centimetres, never a data length.
       Hard-coding a scale gives invisible or absurd arrows depending on the
       field, so it is derived from the data: the longest arrow is
       ``target_cm``. The ``+z`` modifier, which takes components and a scale,
       is not used: given a scale in centimetres it draws the vector 2.54 times
       too short.
    3. A vector shorter than its head is drawn without one, which leaves a tick
       that could point either way. ``+n`` shrinks the head with the vector
       instead, here for anything under half the longest.

    The arrows are true to the flow on a panel drawn at true aspect ratio, as
    :func:`field_panel` draws them unless told otherwise. Every ``every``-th
    point is drawn, starting half a stride in from the edges, so no arrow sits
    on the frame.
    """
    import pygmt

    X, Z = np.meshgrid(np.asarray(x), np.asarray(z))
    s = int(every)
    pick = (slice(s // 2, None, s), slice(s // 2, None, s))
    angle, length, vmax = _arrows(np.asarray(vx, dtype=float)[pick],
                                  np.asarray(vz, dtype=float)[pick], target_cm)
    if angle is None:
        return  # nothing to draw
    with pygmt.config(PROJ_LENGTH_UNIT="c"):
        fig.plot(
            x=X[pick].ravel(),
            y=Z[pick].ravel(),
            style=f"v{size}+e+a40+g{fill}+n{0.5 * target_cm:g}c",
            direction=[angle.ravel(), length.ravel()],
            pen=pen,
        )
    return vmax


def streamlines(fig, x, z, vx, vz, density=1.5, pen="0.5p,gray30"):
    """Draw streamlines on a panel.

    GMT has no streamline module at all — the only suggestion in the community
    is contouring a ``grdgradient`` aspect angle, which contours a scalar where
    you wanted a vector and should not be taught. So we integrate in Python and
    plot polylines.

    The integration is matplotlib's ``streamplot``, run on a figure that is
    never drawn and never registered with pyplot, so the notebook's own
    matplotlib figures and backend are left alone. For the notebooks,
    integrating trajectories explicitly with ``scipy.integrate.solve_ivp`` is
    better pedagogy and generalises to passive tracers; this is the quick
    version.
    """
    from matplotlib.figure import Figure

    axm = Figure().subplots()
    res = axm.streamplot(np.asarray(x), np.asarray(z), np.asarray(vx),
                         np.asarray(vz), density=density)
    segments = res.lines.get_segments()
    for seg in segments:
        if len(seg) > 1:
            fig.plot(x=seg[:, 0], y=seg[:, 1], pen=pen)
    return len(segments)


# --------------------------------------------------------------------------
# The workhorse panel
# --------------------------------------------------------------------------
def field_panel(field, x, z, kind="temperature", label=None,
                unit="", series=None, contours=None, highlight=None,
                vx=None, vz=None, every=10, stamp=None, width_cm=15.0,
                xlabel="distance (km)", ylabel="depth (km)",
                depth_down=True, interpolation="n", cmap=None, reverse=None,
                height_cm=None):
    """One panel of a field: colours, contours, arrows and a colour bar.

    ``kind`` picks a sensible Crameri colour map from :data:`SCM`; override
    with ``cmap``/``reverse`` if you want something else.

    The panel is drawn at true aspect ratio unless ``height_cm`` is given.

    Returns the ``pygmt.Figure`` so the caller can add layers or save it.
    """
    import pygmt

    field = np.asarray(field, dtype=float)
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)

    default_cmap, default_rev = SCM.get(kind, ("SCM/batlow", False))
    cmap = cmap or default_cmap
    reverse = default_rev if reverse is None else reverse
    label = label if label is not None else kind.replace("_", " ")

    grid = to_grid(field, x, z, name=label)
    box_x, box_z = _box_length(x), _box_length(z)
    region, projection = box_projection(box_x, box_z, width_cm, depth_down,
                                        height_cm)

    if series is None:
        lo, hi = float(np.nanmin(field)), float(np.nanmax(field))
        if hi <= lo:
            hi = lo + 1.0
        series = [lo, hi, (hi - lo) / 50.0]

    fig = pygmt.Figure()
    pygmt.makecpt(cmap=cmap, series=series, continuous=True, reverse=reverse)

    fig.grdimage(
        grid=grid, region=region, projection=projection, cmap=True,
        interpolation=interpolation,   # "n" shows the real model cells
        nan_transparent=True,          # masks sticky air / inactive cells
        frame=box_frame(xlabel, ylabel),
    )

    if contours is not None:
        fig.grdcontour(grid=grid, levels=contours, pen="0.4p,gray25")
    if highlight is not None:
        fig.grdcontour(grid=grid, levels=list(np.atleast_1d(highlight)),
                       pen="1.5p,black")
    if vx is not None and vz is not None:
        quiver(fig, x, z, vx, vz, every=every)

    _fits(label, 12, width_cm, "colour-bar label")
    cb_label = f"xaf+l{label}"
    frame = [cb_label] + ([f"y+l{unit}"] if unit else [])
    fig.colorbar(position=f"JBC+w{0.8 * width_cm}c/0.4c+h+o0c/1.4c", frame=frame)

    if stamp:  # drawn last so it sits above every layer
        _fits(stamp, 12, 0.92 * width_cm, "stamp")
        _stamp(fig, 0.02 * box_x, 0.04 * box_z, stamp, 12, "white")
    return fig


def field_stack(fields, x, z, stamps=None, kind="temperature", label=None,
                unit="", series=None, each=None, width_cm=15.0, gap_cm=0.35,
                xlabel="distance (km)", ylabel="depth (km)", depth_down=True,
                interpolation="n", cmap=None, reverse=None, height_cm=None,
                stamp_colour="white", across=1):
    """Several fields of one kind, one above the other, on one colour scale.

    For the same quantity from a set of runs, where the comparison is the
    point: every panel shares the grid, the colour scale and the colourbar, and
    only the bottom one carries the distance axis.

    With ``across=2`` there are two panels in every row, filled row by row, and
    ``width_cm`` is the width of both together. Only the panels on the left
    carry the depth axis then.

    ``stamps`` labels the panels (a panel letter and what distinguishes the
    run), in ``stamp_colour``: white for dark colour maps, black for light
    ones. ``each(fig, i)``, if given, is called after panel ``i`` is drawn and
    while its region and projection are current, to add contours or lines.

    Returns the ``pygmt.Figure``.
    """
    import pygmt

    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    fields = [np.asarray(f, dtype=float) for f in fields]
    default_cmap, default_rev = SCM.get(kind, ("SCM/batlow", False))
    cmap = cmap or default_cmap
    reverse = default_rev if reverse is None else reverse
    label = label if label is not None else kind.replace("_", " ")
    box_x, box_z = _box_length(x), _box_length(z)
    if len(fields) % across:
        raise ValueError(f"{len(fields)} panels do not fill rows of {across}")
    # Between panels of a row there has to be room for the ends of two distance axes.
    beside_cm = max(gap_cm, 0.9)
    page_cm, width_cm = width_cm, (width_cm - (across - 1) * beside_cm) / across
    region, projection = box_projection(box_x, box_z, width_cm, depth_down,
                                        height_cm)
    panel_cm = height_cm if height_cm is not None else width_cm * box_z / box_x

    if series is None:
        lo = min(float(np.nanmin(f)) for f in fields)
        hi = max(float(np.nanmax(f)) for f in fields)
        if hi <= lo:
            hi = lo + 1.0
        series = [lo, hi, (hi - lo) / 50.0]

    fig = pygmt.Figure()
    pygmt.makecpt(cmap=cmap, series=series, continuous=True, reverse=reverse)
    rows = len(fields) // across
    for i, field in enumerate(fields):
        row, col = divmod(i, across)
        if col:
            fig.shift_origin(xshift=f"{width_cm + beside_cm}c")
        elif row:
            fig.shift_origin(xshift=f"-{page_cm - width_cm}c", yshift=f"-{panel_cm + gap_cm}c")
        frame = [("w" if col else "W") + ("S" if row == rows - 1 else "s") + "ne",
                 "xaf" + (f"+l{xlabel}" if row == rows - 1 else ""),
                 "yaf" + ("" if col else f"+l{ylabel}")]
        fig.grdimage(grid=to_grid(field, x, z, name=label), region=region,
                     projection=projection, cmap=True,
                     interpolation=interpolation, nan_transparent=True,
                     frame=frame)
        if each is not None:
            each(fig, i)
        if stamps:
            points = 11 if across == 1 else 9
            _fits(stamps[i], points, 0.97 * width_cm, "stamp")
            _stamp(fig, 0.012 * box_x, 0.07 * box_z, stamps[i], points, stamp_colour)
    _fits(label, 12, page_cm, "colour-bar label")
    frame = [f"xaf+l{label}"] + ([f"y+l{unit}"] if unit else [])
    fig.colorbar(position=f"JBC+w{0.8 * page_cm}c/0.4c+h+o{0.5 * (width_cm - page_cm)}c/1.4c", frame=frame)
    return fig


# --------------------------------------------------------------------------
# Blocks (three dimensions)
# --------------------------------------------------------------------------
class _Block:
    """Where the points of a box land on the page when it is drawn as a block.

    The drawing is a parallel projection. Lengths along x, y and depth are
    ``size`` centimetres, and the viewer stands at an azimuth measured
    clockwise from the direction of y, and at a height above the horizon, in
    degrees. Each axis of the box becomes one direction on the page, so a point
    of the box is the origin plus three arrows, and on a flat side of the box
    only two of them, which can be undone.
    """

    def __init__(self, size, view):
        self.size = np.asarray(size, dtype=float)
        azimuth, height = np.radians(view[0] % 360.0), np.radians(view[1])
        self.axes = np.array([[-np.cos(azimuth), -np.sin(azimuth) * np.sin(height)],      # x
                              [np.sin(azimuth), -np.cos(azimuth) * np.sin(height)],       # y
                              [0.0, -np.cos(height)]])                                    # depth
        # The sides that face the viewer, as the fraction of x and of y they stand at.
        self.near = (1.0 if np.sin(azimuth) > 0 else 0.0, 1.0 if np.cos(azimuth) > 0 else 0.0)
        corners = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=float)
        flat = corners * self.size @ self.axes
        self.origin = -flat.min(axis=0)
        self.width, self.height = np.ptp(flat, axis=0)

    def page(self, points):
        """Page position (cm) of points given as fractions of x, y and depth."""
        return self.origin + np.asarray(points, dtype=float) * self.size @ self.axes

    def undo(self, page, fixed, at):
        """The other two fractions of page points that lie on the side where ``fixed`` is ``at``."""
        free = [k for k in range(3) if k != fixed]
        start = self.origin + at * self.size[fixed] * self.axes[fixed]
        return np.linalg.solve(self.axes[free].T, (page - start).T).T / self.size[free]

    def image(self, field, fine):
        """What each point of a page grid shows: a value of ``field`` or nothing.

        ``field(i, j, k)`` returns values for arrays of fractions. The grid has
        ``fine`` points to the centimetre.
        """
        px = np.linspace(0.0, self.width, int(np.ceil(self.width * fine)) + 1)
        py = np.linspace(0.0, self.height, int(np.ceil(self.height * fine)) + 1)
        page = np.stack(np.meshgrid(px, py), axis=-1).reshape(-1, 2)
        shown = np.full(len(page), np.nan)
        for fixed, at in ((2, 0.0), (0, self.near[0]), (1, self.near[1])):
            a, b = self.undo(page, fixed, at).T
            on = (a >= 0.0) & (a <= 1.0) & (b >= 0.0) & (b <= 1.0) & np.isnan(shown)
            where = [a[on], b[on]]
            where.insert(fixed, np.full(on.sum(), at))
            shown[on] = field(*where)
        return px, py, shown.reshape(py.size, px.size)


def _sampler(field, x, y, z, lid, bottom, walls):
    """``field`` at fractions of the box between ``lid`` and ``bottom``, linear between cells."""
    from scipy.ndimage import map_coordinates

    length, width = _box_length(x), _box_length(y)
    if walls is not None:                      # the values the field has at the top and the bottom
        ends = [np.full((1,) + field.shape[1:], float(w)) for w in walls]
        field, z = np.concatenate([ends[0], field, ends[1]]), np.concatenate([[0.0], z, [bottom]])

    def sample(a, b, c):
        index = [np.interp(lid + c * (bottom - lid), z, np.arange(z.size)),
                 np.interp(b * width, y, np.arange(y.size)), np.interp(a * length, x, np.arange(x.size))]
        return map_coordinates(field, index, order=1, mode="nearest")
    return sample


def _round_step(span, length_cm, apart_cm):
    """The shortest round tick interval (1, 2 or 5) whose ticks are ``apart_cm`` apart."""
    least = apart_cm * span / length_cm
    power = 10.0 ** np.floor(np.log10(least))
    return min(m * power for m in (1.0, 2.0, 5.0, 10.0) if m * power >= least * (1.0 - 1e-9))


def blocks(fields, x, y, z, lid=0.1, stamps=None, kind="temperature", label=None, unit="",
           series=None, walls=None, view=(150, 30), width_cm=10.0, height_cm=None, bottom=1.0,
           columns=1, gap_cm=1.0, cmap=None, reverse=None, names=("x", "y", "depth"), fine=60):
    """Three-dimensional fields as blocks seen from above, on one colour scale.

    Each field is ``(nz, ny, nx)``. A block shows three planes of it: the
    horizontal one at depth ``lid``, as if everything above it had been lifted
    off, and the two sides that face the viewer. ``view`` is where the viewer
    stands, an azimuth clockwise from the direction of y and a height above the
    horizon in degrees. From an azimuth between 90 and 180 the sides seen are
    the one at the far end of x and the one at y = 0.

    ``x``, ``y`` and ``z`` are the coordinates of the cells, which need not be
    evenly spaced. ``walls`` gives the values at depth 0 and at ``bottom`` where
    a field has them, so that the sides are drawn to the edge.

    GMT can tilt a map, but it places upright images right only in a cube. So
    the block is worked out here, point by point of the page, and handed to GMT
    as one flat image with nothing around it. Contours can go on top of it in
    the same way (``fig.grdcontour``).

    Returns the ``pygmt.Figure``.
    """
    import pygmt

    x, y, z = (np.asarray(c, dtype=float) for c in (x, y, z))
    fields = [np.asarray(f, dtype=float) for f in fields]
    length, width = _box_length(x), _box_length(y)
    spans = (length, width, bottom - lid)
    if height_cm is None:
        height_cm = width_cm * (bottom - lid) / length
    block = _Block((width_cm, width_cm * width / length, height_cm), view)

    default_cmap, default_rev = SCM.get(kind, ("SCM/batlow", False))
    cmap = cmap or default_cmap
    reverse = default_rev if reverse is None else reverse
    label = label if label is not None else kind.replace("_", " ")
    if series is None:
        lo, hi = min(float(f.min()) for f in fields), max(float(f.max()) for f in fields)
        series = [lo, hi, (hi - lo) / 50.0]

    # Edges of the three planes that are drawn, and the three edges that carry an axis: the
    # lower ones of the two sides, and the upright one at the left end of the block.
    nx, ny = block.near
    outline = [[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 0)],
               [(nx, 0, 0), (nx, 0, 1), (nx, 1, 1), (nx, 1, 0)],
               [(0, ny, 0), (0, ny, 1), (1, ny, 1), (1, ny, 0)]]
    left = min(((a, b) for a in (0, 1) for b in (0, 1)), key=lambda c: block.page((*c, 0))[0])
    scales = [(0, lambda t: (t, ny, 1.0)), (1, lambda t: (nx, t, 1.0)), (2, lambda t: (*left, t))]
    centre = block.page((0.5, 0.5, 0.5))

    margin, below, above = 1.6, 1.3, 0.7 if stamps else 0.0      # room for the lettering, cm
    fig = pygmt.Figure()
    pygmt.makecpt(cmap=cmap, series=series, continuous=True, reverse=reverse)
    for i, field in enumerate(fields):
        if i:
            if i % columns:
                fig.shift_origin(xshift=f"{block.width + margin + gap_cm}c")
            else:
                fig.shift_origin(xshift=f"-{(columns - 1) * (block.width + margin + gap_cm)}c",
                                 yshift=f"-{block.height + below + above + gap_cm}c")
        px, py, shown = block.image(_sampler(field, x, y, z, lid, bottom, walls), fine)
        page = dict(region=[0.0, block.width, 0.0, block.height],
                    projection=f"X{block.width}c/{block.height}c")
        fig.grdimage(to_grid(shown, px, py), cmap=True, nan_transparent=True, frame="+n", **page)
        for line in outline:
            fig.plot(data=block.page(line), pen="0.6p,black", no_clip=True)

        for axis, edge in scales:
            begin, span = (lid if axis == 2 else 0.0), spans[axis]
            ends = block.page([edge(0.0), edge(1.0)])
            drawn = np.linalg.norm(ends[1] - ends[0])
            step = _round_step(span, drawn, 0.45 if axis == 2 else 0.75)
            along = (ends[1] - ends[0]) / drawn
            out = np.array([along[1], -along[0]])          # across the edge, away from the block
            out *= np.sign(out @ (ends.mean(axis=0) - centre))
            for value in step * np.round(np.arange(np.ceil(begin / step - 1e-9), (begin + span) / step + 1e-9)):
                at = block.page(edge((value - begin) / span))
                fig.plot(data=[at, at + 0.12 * out], pen="0.6p,black", no_clip=True)
                fig.text(x=at[0] + 0.33 * out[0], y=at[1] + 0.33 * out[1], text=f"{value + 0.0:g}",
                         font="9p,Helvetica,black", no_clip=True)
            at = ends.mean(axis=0) + (1.0 if axis == 2 else 0.85) * out
            fig.text(x=at[0], y=at[1], text=names[axis], font="10p,Helvetica,black", no_clip=True,
                     angle=90 if axis == 2 else 0)
        if stamps:
            _fits(stamps[i], 11, block.width, "stamp")
            fig.text(x=0.0, y=block.height + 0.2, text=stamps[i], justify="LB", no_clip=True,
                     font="11p,Helvetica-Bold,black")

    rows = -(-len(fields) // columns)
    if columns > 1:                            # back to the left, for a bar under all of them
        last = (len(fields) - 1) % columns
        fig.shift_origin(xshift=f"-{last * (block.width + margin + gap_cm)}c")
    whole = min(columns, len(fields)) * (block.width + margin + gap_cm) - margin - gap_cm
    _fits(label, 12, whole, "colour-bar label")
    bar = [f"xaf+l{label}"] + ([f"y+l{unit}"] if unit else [])
    fig.colorbar(region=[0, whole, 0, 1], projection=f"X{whole}c/1c",
                 position=f"x{0.5 * whole}c/{-below}c+w{min(0.7 * whole, 9.0)}c/0.35c+h+jTC", frame=bar)
    return fig


# --------------------------------------------------------------------------
# Annulus (polar) geometry
# --------------------------------------------------------------------------
def annulus_panels(fields, theta_deg, radius, stamps=None, kind="temperature", label=None,
                   unit="", series=None, columns=None, width_cm=7.0, gap_cm=None, cmap=None,
                   reverse=None, u_r=None, u_theta=None, every=12, arrow_cm=0.5,
                   angles="a90f30", each=None):
    """Annuli side by side, on one colour scale, in GMT's polar projection.

    Every other panel of the suite is a Cartesian box. An annulus needs GMT's
    **polar** projection, ``-JP``, which takes the data as ``(theta, r)`` rather than
    ``(x, y)``: the grids handed in have *angle* along their columns and *radius*
    along their rows. Two things about ``-JP`` are worth knowing before you fight it.

    * The region is ``theta_min/theta_max/r_min/r_max``, **angles first**, the
      opposite order to every Cartesian region you have written.
    * Its width is the diameter of the whole circle, not that of the ring, so a
      panel of 7 cm around radii of 1.22 to 2.22 has a ring 1.6 cm thick.

    ``stamps`` go into the hole in the middle: for each panel a string, or a list of
    them for as many lines, the first one bold. ``u_r`` and ``u_theta`` are lists
    like ``fields`` and add arrows. They must already be the radial and tangential
    parts of the velocity: on a polar projection Cartesian ``(vx, vy)`` would point
    every arrow the wrong way except at theta = 0. ``angles`` are the ticks around
    the circle (None for none), and ``each(fig, i)`` is called while panel ``i`` is current.

    Returns the ``pygmt.Figure``.
    """
    import pygmt

    fields = [np.asarray(f, dtype=float) for f in fields]
    theta_deg = np.asarray(theta_deg, dtype=float)
    radius = np.asarray(radius, dtype=float)
    columns = columns or len(fields)
    rows = -(-len(fields) // columns)
    default_cmap, default_rev = SCM.get(kind, ("SCM/batlow", False))
    cmap = cmap or default_cmap
    reverse = default_rev if reverse is None else reverse
    label = label if label is not None else kind.replace("_", " ")
    region = [theta_deg.min(), theta_deg.max(), radius.min(), radius.max()]
    projection = f"P{width_cm}c"
    if series is None:
        lo = min(float(np.nanmin(f)) for f in fields)
        hi = max(float(np.nanmax(f)) for f in fields)
        if hi <= lo:
            hi = lo + 1.0
        series = [lo, hi, (hi - lo) / 50.0]

    fig = pygmt.Figure()
    pygmt.makecpt(cmap=cmap, series=series, reverse=reverse, background=True)
    gap_cm = gap_cm if gap_cm is not None else 1.5 if angles else 0.5      # the ticks need room
    step = width_cm + gap_cm
    points = 9 if width_cm < 6 else 11
    for i, field in enumerate(fields):
        if i:
            right, down = (1, 0) if i % columns else (1 - columns, 1)
            fig.shift_origin(xshift=f"{right * step}c", yshift=f"{-down * step}c")
        with pygmt.config(FONT_ANNOT_PRIMARY=f"{points - 2}p", MAP_ANNOT_OFFSET_PRIMARY="0.1c",
                          MAP_TICK_LENGTH_PRIMARY="0.1c", FORMAT_GEO_MAP="+ddd"):
            fig.grdimage(grid=to_grid(field, theta_deg, radius, name=label), region=region,
                         projection=projection, cmap=True, nan_transparent=True)
            if u_r is not None and u_theta is not None:
                _polar_arrows(fig, theta_deg, radius, u_r[i], u_theta[i], every, arrow_cm)
            fig.basemap(region=region, projection=projection, frame=[f"x{angles}"] if angles else "wsne")
        if each is not None:
            each(fig, i)
        if stamps:
            lines = [stamps[i]] if isinstance(stamps[i], str) else list(stamps[i])
            for k, line in enumerate(lines):
                _fits(line, points, 0.9 * width_cm * region[2] / region[3], "stamp")
                bold = "-Bold" if k == 0 else ""
                fig.text(position="MC", text=line, font=f"{points}p,Helvetica{bold}",
                         offset=f"0c/{(0.5 * (len(lines) - 1) - k) * 0.045 * points:.3f}c", no_clip=True)
    # The colour bar goes under the middle of the last row.
    last = (len(fields) - 1) % columns
    middle = (0.5 * (columns - 1) - last) * step
    bar = min(0.6 * (columns * step - gap_cm), 12.0)
    if rows > 1 and last < columns - 1:
        fig.shift_origin(xshift=f"{middle}c")
        middle = 0.0
        fig.basemap(region=region, projection=projection, frame="+n")
    # No quotes around the label: GMT takes the rest of the modifier verbatim,
    # so quoting it puts literal quote marks on the colour bar.
    frame = [f"xaf+l{label}"] + ([f"y+l{unit}"] if unit else [])
    fig.colorbar(position=f"JBC+w{bar}c/0.35c+h+o{middle}c/1.0c", frame=frame)
    return fig


def _polar_arrows(fig, theta_deg, radius, u_r, u_theta, every, arrow_cm):
    """Every ``every``-th velocity of a polar grid as an arrow, the longest ``arrow_cm`` long."""
    import pygmt

    s = int(every)
    pick = (slice(s // 2, None, s), slice(s // 2, None, s))
    TH, RR = np.meshgrid(np.radians(theta_deg), radius)
    TH, RR = TH[pick], RR[pick]
    ur, ut = np.asarray(u_r)[pick], np.asarray(u_theta)[pick]
    # Back to Cartesian: on this projection GMT measures the angle of a vector on
    # the page, anticlockwise from the horizontal.
    angle, length, _ = _arrows(ur * np.cos(TH) - ut * np.sin(TH), ur * np.sin(TH) + ut * np.cos(TH), arrow_cm)
    if angle is not None:
        with pygmt.config(PROJ_LENGTH_UNIT="c"):
            fig.plot(x=np.degrees(TH).ravel(), y=RR.ravel(),
                     style=f"v0.15c+e+a40+gblack+n{0.5 * arrow_cm:g}c",
                     direction=[angle.ravel(), length.ravel()], pen="0.4p,black")
