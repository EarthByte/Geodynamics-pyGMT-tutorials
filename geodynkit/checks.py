"""What a notebook does when one of its checks fails.

What the text of a notebook says is checked by its code, in lines that start with
``assert``. As the notebook was published, a check that fails means that something is
wrong, and Python stops there.

It is different for a reader who has changed a number to see what happens. Then a check that
fails is a part of the answer. It is reported below the cell, and the notebook goes on. So is a
check that can no longer be worked out, because it asks for a model that is not there any more. The
same holds for the lettering of the figures, which other numbers can make crowded.

Importing ``geodynkit`` in a notebook is enough to switch this on. In a script, and for a
check that the reader has written, everything stays as Python does it.
"""

import ast
import functools
import sys
import textwrap
from pathlib import Path

__all__ = ["as_published", "watch"]

SOURCES = Path(__file__).resolve().parents[1] / "tools" / "sources"


def _shell():
    """The IPython shell that runs a notebook, or None in a script."""
    ipython = sys.modules.get("IPython")
    return ipython.get_ipython() if ipython else None


def _bare(code):
    """Code without its comments and spacing, for a comparison. None if it is not Python."""
    try:
        return ast.unparse(ast.parse(code))
    except SyntaxError:
        return None


@functools.lru_cache(maxsize=1)
def _published():
    """The code cells of all notebooks as they were published, and the checks in them."""
    cells, checks = set(), set()
    for path in SOURCES.glob("T*.py"):
        for part in path.read_text(encoding="utf-8").split("\n# %%")[1:]:
            head, _, body = part.partition("\n")
            if "[markdown]" not in head:
                cells.add(_bare(body))
                checks.update(ast.unparse(node.test) for node in ast.walk(ast.parse(body))
                              if isinstance(node, ast.Assert))
    return cells, checks


def as_published():
    """Whether every cell that has been run is one of the suite, to the letter.

    True in a script, and for a copy of the package without the sources of the notebooks.
    """
    shell = _shell()
    if shell is None or not _published()[0]:
        return True
    return all(_bare(cell) in _published()[0] for cell in shell.user_ns.get("In", []) if cell.strip())


def _report(check, says="does not hold"):
    """Say that a check of the suite has failed after a change. False if it has to stop the notebook."""
    if check not in _published()[1] or as_published():
        return False
    print(f"{says} with your changes: " + textwrap.shorten(check, 150, placeholder=" ..."))
    return True


class _Reported(ast.NodeTransformer):
    """Turns ``assert test, message`` into: work the test out. If that fails, or if it does not hold, report it, or else raise as before."""

    def visit_Assert(self, node):
        report = f"__import__('geodynkit.checks').checks._report({ast.unparse(node.test)!r}"
        new = ast.parse(f"""
try:
    _it_holds = bool(test)
except Exception:
    if not {report}, "cannot be worked out"):
        raise
    _it_holds = True
if not _it_holds and not {report}):
    raise AssertionError
""")
        attempt, verdict = new.body
        attempt.body[0].value.args[0] = node.test
        if node.msg is not None:
            verdict.body[0].exc = ast.Call(ast.Name("AssertionError", ast.Load()), [node.msg], [])
        theirs = {id(part) for given in (node.test, node.msg) if given is not None for part in ast.walk(given)}
        for part in ast.walk(new):                  # an error points to the line of the check
            if id(part) not in theirs:
                ast.copy_location(part, node)
        return [ast.fix_missing_locations(statement) for statement in new.body]


def watch(shell=None):
    """Let the checks of this notebook report what no longer holds, once something has been changed."""
    shell = shell or _shell()
    if shell is not None and not any(isinstance(t, _Reported) for t in shell.ast_transformers):
        shell.ast_transformers.append(_Reported())
