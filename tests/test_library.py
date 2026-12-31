"""The library as others see it: each function says what it does, and the example on its page works."""

import ast
import contextlib
import io
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "geodynkit" / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("module", sorted((ROOT / "geodynkit").glob("*.py")), ids=lambda p: p.stem)
def test_every_function_says_what_it_does(module):
    tree = ast.parse(module.read_text(encoding="utf-8"))
    assert ast.get_docstring(tree)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and not node.name.startswith("_")]
    for scope in [tree, *classes]:
        for node in scope.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                assert ast.get_docstring(node), f"{node.name} in {module.name} has no description"


def test_the_example_prints_what_the_page_says(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", [str(ROOT), *sys.path])
    monkeypatch.chdir(tmp_path)
    code = re.search(r"```python\n(.*?)```", PAGE, flags=re.DOTALL)[1]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "geodynkit/README.md", "exec"), {})
    assert f"This prints `{printed.getvalue().strip()}`" in PAGE
    assert (tmp_path / "convection.png").stat().st_size > 10_000


def test_the_page_lists_the_library_as_it_is():
    done = subprocess.run([sys.executable, "tools/check_manifest.py"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout
