"""The block diagrams: every point of the page has to show the right point of the box."""

import numpy as np
import pytest

plotting = pytest.importorskip("geodynkit.plotting")


def a_box(nx=24, ny=16, nz=12, length=3.0, width=2.0):
    x = (np.arange(nx) + 0.5) * length / nx
    y = (np.arange(ny) + 0.5) * width / ny
    z = 0.5 * (np.linspace(0, 1, nz + 1)[1:] + np.linspace(0, 1, nz + 1)[:-1])
    return x, y, z


@pytest.mark.parametrize("azimuth, near", [(150, (1, 0)), (210, (0, 0)), (330, (0, 1)), (30, (1, 1))])
def test_a_point_of_the_page_shows_the_right_point_of_the_box(azimuth, near):
    """x + 10 y + 100 z tells the three coordinates apart, and is linear, so interpolation is exact."""
    x, y, z = a_box()
    field = x[None, None, :] + 10 * y[None, :, None] + 100 * z[:, None, None]
    lid = 0.2
    block = plotting._Block((9.0, 6.0, 2.4), (azimuth, 30))
    assert block.near == near
    sample = plotting._sampler(field, x, y, z, lid, 1.0, None)
    px, py, shown = block.image(sample, fine=40)

    def seen(a, b, c):
        at = block.page((a, b, c))
        return shown[np.argmin(np.abs(py - at[1])), np.argmin(np.abs(px - at[0]))]

    # a page point is at most half a pixel off, which is 1/80 cm: 0.3 % of the longest side
    for a, b, c in ((0.3, 0.6, 0.0), (0.7, 0.4, 0.0),             # on the top
                    (near[0], 0.4, 0.5), (near[0], 0.7, 0.3),     # on the side across x
                    (0.4, near[1], 0.6), (0.8, near[1], 0.4)):    # and on the one across y
        true = 3.0 * a + 10 * 2.0 * b + 100 * (lid + 0.8 * c)
        assert seen(a, b, c) == pytest.approx(true, abs=1.2)


def test_nothing_is_drawn_beside_the_block():
    x, y, z = a_box()
    block = plotting._Block((9.0, 6.0, 2.4), (150, 30))
    _, _, shown = block.image(plotting._sampler(np.ones((12, 16, 24)), x, y, z, 0.1, 1.0, None), fine=30)
    corners = shown[[0, 0, -1, -1], [0, -1, 0, -1]]
    assert np.isnan(corners).all()
    # the block's outline on the page: a parallelogram for the top and one for each side
    top, side_x, side_y = (abs(np.linalg.det(block.axes[list(k)] * block.size[list(k), None]))
                           for k in ((0, 1), (1, 2), (0, 2)))
    assert np.isfinite(shown).mean() == pytest.approx(
        (top + side_x + side_y) / (block.width * block.height), rel=0.01)


def test_the_values_at_the_walls_reach_the_edge_of_the_block():
    x, y, z = a_box()
    sample = plotting._sampler(np.full((12, 16, 24), 0.5), x, y, z, 0.0, 1.0, (0.0, 1.0))
    middle = np.array([0.5, 0.5, 0.5])
    assert sample(middle, middle, np.array([0.0, 0.5, 1.0])) == pytest.approx([0.0, 0.5, 1.0])


@pytest.mark.parametrize("span, drawn, apart, step", [(4.0, 8.7, 0.75, 0.5), (0.88, 1.2, 0.45, 0.5), (1.0, 8.0, 0.75, 0.1)])
def test_ticks_are_round_and_keep_their_distance(span, drawn, apart, step):
    assert plotting._round_step(span, drawn, apart) == pytest.approx(step)
    assert step * drawn / span >= apart


def test_two_blocks_share_a_page():
    pytest.importorskip("pygmt")
    x, y, z = a_box()
    field = np.random.default_rng(0).random((12, 16, 24))
    fig = plotting.blocks([field, field], x, y, z, stamps=["a  one", "b  two"], columns=2, width_cm=5)
    assert fig is not None
    with pytest.raises(plotting.FigureTextError):
        plotting.blocks([field], x, y, z, stamps=["a  " + "far too long " * 8], width_cm=5)
