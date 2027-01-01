"""Drawings for the chapter on how to begin."""

from matplotlib.patches import Circle, Rectangle

from .common import FULL, GREY, RED, bare, figure, pathlib, plt

PICTURE = pathlib.Path(__file__).resolve().parent.parent / "pictures" / "jupyterlab.png"      # T02 in JupyterLab 4, a window of 1000 by 720


def start_window():
    """A notebook in JupyterLab, with a number on each part of the window."""
    fig, ax = figure(FULL, FULL * 0.72)
    bare(ax, (0, 1000), (720, 0), equal=True)
    ax.imshow(plt.imread(PICTURE), extent=(0, 1000, 720, 0), interpolation="none")
    ax.add_patch(Rectangle((0.7, 0.7), 998.6, 718.6, fc="none", ec=GREY, lw=0.8))
    for number, (x, y) in enumerate([(230, 86), (203, 14), (362, 155), (362, 250), (362, 420), (770, 75)], 1):
        ax.add_patch(Circle((x, y), 7.4 if number == 2 else 11, fc=RED, ec="white", lw=0.6))
        ax.text(x, y - 0.3, str(number), color="white", ha="center", va="center", fontweight="bold", fontsize=7.6 if number == 2 else 9.4)
    return fig
