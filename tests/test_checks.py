"""A check that fails stops a notebook as it was published, and is reported once a reader has changed it."""

import ast
import contextlib
import io

import pytest

from geodynkit import checks, plotting

OURS = "x = 1\nassert x < 5, 'too large'\nprint('and on')"


@pytest.fixture
def notebook(monkeypatch):
    """Runs cells one after the other, as Jupyter does, in a suite that has a single notebook."""
    from IPython.core.interactiveshell import InteractiveShell
    from traitlets.config import Config

    quiet = Config()
    quiet.HistoryManager.enabled = False
    shell = InteractiveShell(config=quiet)
    monkeypatch.setattr(checks, "_shell", lambda: shell)
    monkeypatch.setattr(checks, "_published", lambda: ({"N = 1", checks._bare(OURS)}, {"x < 5"}))
    checks.watch()
    checks.watch()                                  # a second import does nothing

    def run(*cells):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            for cell in cells:
                result = shell.run_cell(cell, store_history=True)
                if not result.success:
                    return said.getvalue(), result.error_in_exec
        return said.getvalue(), None

    return run


def test_nothing_changes_while_the_checks_hold(notebook):
    assert notebook("N = 1", OURS) == ("and on\n", None)
    assert checks.as_published()


def test_a_published_notebook_stops(notebook, monkeypatch):
    monkeypatch.setattr(checks, "_published", lambda: ({"N = 1", checks._bare(OURS)}, {"x < 5", "N > 1"}))
    failing = "assert N > 1, 'too small'"
    monkeypatch.setattr(checks, "_published", lambda: ({"N = 1", failing}, {"N > 1"}))
    said, error = notebook("N = 1    # with a remark", failing)
    assert isinstance(error, AssertionError) and error.args == ("too small",)
    assert "does not hold" not in said


def test_a_changed_notebook_reports_and_goes_on(notebook):
    said, error = notebook("N = 2", OURS.replace("x = 1", "x = 7"))
    assert error is None and said == "does not hold with your changes: x < 5\nand on\n"


def test_a_check_that_cannot_be_worked_out_is_reported_too(notebook, monkeypatch):
    asks = "assert {N: 'a model'}[1] == 'a model'"
    monkeypatch.setattr(checks, "_published", lambda: ({"N = 1", checks._bare(asks)}, {ast.unparse(ast.parse(asks).body[0].test)}))
    assert notebook("N = 1", asks) == ("", None)
    said, error = notebook("N = 2", asks)
    assert error is None and said.startswith("cannot be worked out with your changes: ")


def test_an_error_in_a_check_of_a_published_notebook_stops_it(notebook, monkeypatch):
    asks = "assert {}[1] == 2"
    monkeypatch.setattr(checks, "_published", lambda: ({"N = 1", checks._bare(asks)}, {"{}[1] == 2"}))
    said, error = notebook("N = 1", asks)
    assert isinstance(error, KeyError) and "cannot be worked out" not in said


def test_a_check_of_the_reader_stops_as_ever(notebook):
    said, error = notebook("N = 2", "assert N == 3, 'mine'")
    assert isinstance(error, AssertionError) and error.args == ("mine",)


def test_every_check_of_the_suite_can_be_recognised():
    """What the notebooks assert is found again after the detour that a cell takes on its way to the kernel."""
    import ast

    cells, tests = checks._published()
    assert len(cells) > 200 and len(tests) > 150
    for test in tests:
        assert ast.unparse(ast.parse(test, mode="eval")) == test


def test_the_same_in_the_kernel_of_jupyter():
    """The first two cells of T01, one number changed, and one of its checks that then fails."""
    nbformat, nbclient = pytest.importorskip("nbformat"), pytest.importorskip("nbclient")
    source = next(checks.SOURCES.glob("T01_*.py")).read_text(encoding="utf-8")
    code = [part.partition("\n")[2] for part in source.split("\n# %%")[1:] if not part.startswith(" [markdown]")]
    changed = code[0].replace("OVERSHOOT = 1.1 ", "OVERSHOOT = 1.02 ")
    assert changed != code[0]
    failing = "measured, predicted = 2.0, 1.0\nassert abs(measured / predicted - 1) < 0.01, 'no'\nprint('and on')"
    book = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(cell) for cell in (changed, code[1], failing)])
    where = {"metadata": {"path": str(checks.SOURCES.parents[1] / "Notebooks")}}
    nbclient.NotebookClient(book, timeout=120, resources=where).execute()
    said = "".join(out.get("text", "") for out in book.cells[-1].outputs)
    assert said == "does not hold with your changes: abs(measured / predicted - 1) < 0.01\nand on\n"


def test_crowded_lettering_costs_no_figure_after_a_change(monkeypatch, capsys):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(checks, "as_published", lambda: False)
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, "one word")
    ax.text(0.5, 0.5, "another")
    plotting.finish(fig)
    plotting._fits("a stamp that is much too long for its panel", 12, 1.0, "stamp")
    assert "crowded" in capsys.readouterr().out
    plt.close(fig)
