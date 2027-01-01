"""Drawings for the pages before the first tutorial."""

import re

from .common import FULL, GREY, INK, bare, figure, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
PARTS = {1: ("The numerical ladder", "#1b4e8c"), 2: ("Research tools", "#0b7a63"), 3: ("The lithosphere", "#a8481f"),
         4: ("The mantle", "#a3243b"), 5: ("Mountain belts", "#8a6410"), 6: ("The third dimension", "#64449b")}
SHORT = dict(T00="drawing\na model", T01="heat\nconduction", T02="cooling in\ntwo dimensions", T03="heat that is\ncarried along", T04="slow flow",
             T05="markers and\na falling block", T06="convection", T07="finite elements\nwith G-ADOPT", T08="faster\nmodels", T09="faults\nin a model",
             T10="a rift", T11="a surface\nthat moves", T12="one rift\nor many", T13="pushing\ninstead of pulling", T14="a round\nmantle",
             T15="plates that\ndrive a mantle", T16="when thick\ncrust melts", T17="what holds\nmountains up", T18="cold and hot\nmountains",
             T19="a plateau\nthat flows", T20="sand and the\nmountain front", T21="mountains on\nan old rift", T22="convection in\nthree dimensions")


def about_map():
    """All tutorials, by part, with the time they take and where they run."""
    from matplotlib.patches import FancyBboxPatch

    rows = {}
    for path in sorted((ROOT / "tools" / "sources").glob("T*.py")):
        head = re.sub(r"\n# ?", " ", path.read_text(encoding="utf-8").split("# %%\n")[0])
        part, time = int(re.search(r"\*\*Part (\d)", head)[1]), re.search(r"\*\*Runtime: about (.*?)\.?\*\*", head)[1]
        rows.setdefault(part, []).append((path.name[:3], time.replace("seconds", "s").replace("minutes", "min").replace("minute", "min"),
                                          "[the conda environment]" in head))
    fig, ax = figure(FULL, 13.4)
    height, gap, width = 1.55, 0.72, 2.31
    bare(ax, (0, FULL), (6 * (height + gap), -0.1))
    for part, tiles in rows.items():
        name, colour = PARTS[part]
        top = (part - 1) * (height + gap)
        ax.text(0.02, top + 0.22, f"Part {part}  {name}", color=colour, fontweight="bold", fontsize=9.4, va="center")
        for k, (tag, time, conda) in enumerate(tiles):
            left = 0.02 + k * (width + 0.13)
            ax.add_patch(FancyBboxPatch((left + 0.06, top + 0.56), width - 0.12, height - 0.12, boxstyle="round,pad=0.06,rounding_size=0.12",
                                        facecolor=colour, alpha=0.13 if conda else 0.32, lw=0))
            ax.text(left + 0.14, top + 0.83, tag, fontweight="bold", color=colour, va="center", fontsize=9)
            ax.text(left + width - 0.14, top + 0.83, time, color=GREY, va="center", ha="right", fontsize=7.6)
            ax.text(left + 0.14, top + 1.53, SHORT[tag], color=INK, va="center", linespacing=1.1, fontsize=8)
    return fig
