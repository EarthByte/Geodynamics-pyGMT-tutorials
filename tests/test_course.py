"""The course and the front pages: links that lead somewhere, changes that can be made, and an answer for every exercise."""

import ast
import importlib.util
import re
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "tools" / "sources").glob("T*.py"))
COURSE = ROOT / "course"
PAGES = sorted([*ROOT.glob("*.md"), *COURSE.glob("*.md"), ROOT / "Notebooks" / "README.md", ROOT / "tools" / "README.md"])


def read(path):
    return path.read_text(encoding="utf-8")


def anchors(page):
    """The names under which GitHub finds the headings of a page."""
    text = re.sub(r"^```.*?^```", "", read(page), flags=re.M | re.S)
    names = (re.sub(r"[^\w\- ]", "", re.sub(r"\[(.*?)\]\(.*?\)", r"\1", h)) for h in re.findall(r"^#+ (.*)$", text, flags=re.M))
    return {name.strip().lower().replace(" ", "-") for name in names}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_lead_somewhere(page):
    for target in re.findall(r"\]\(([^)\s]+)\)|^\[[^\]]+\]: (\S+)", read(page), flags=re.M):
        target = target[0] or target[1]
        if target.startswith(("http", "mailto:")):
            continue
        name, _, anchor = target.partition("#")
        there = (page.parent / name).resolve() if name else page
        assert there.exists(), f"{target} is not there"
        if anchor and there.suffix == ".md":
            assert anchor in anchors(there), f"{there.name} has no heading for #{anchor}"


@pytest.mark.parametrize("source", SOURCES, ids=lambda p: p.stem[:3])
def test_every_exercise_has_an_answer(source):
    asked = re.split(r"^# ## Extend this$", read(source), flags=re.M)[1].split("# ## References")[0]
    said = re.search(rf"^## {source.stem[:3]}$(.*?)(?=^## |\Z)", read(COURSE / "ANSWERS.md"), flags=re.M | re.S)
    assert said, f"no answers for {source.stem[:3]}"
    numbers = [int(n) for n in re.findall(r"^(\d+)\. ", said[1], flags=re.M)]
    assert numbers == list(range(1, len(re.findall(r"^# \* ", asked, flags=re.M)) + 1))


def tutorials():
    """(notebook, code) for every change that the notes propose."""
    notebook = None
    for line in re.finditer(r"^\*\*Notebook:\*\* `(\S+)\.ipynb`|^```python\n(.*?)^```", read(COURSE / "TUTORIALS.md"), flags=re.M | re.S):
        if line[1]:
            notebook = line[1]
        else:
            yield notebook, line[2]


@pytest.mark.parametrize("notebook, change", list(tutorials()))
def test_the_changes_are_to_numbers_in_the_first_cell(notebook, change):
    text = read(ROOT / "tools" / "sources" / f"{notebook}.py")
    first = text.split("=== USER CONFIGURATION ===\n")[1].split("\n# %%")[0]
    targets = {ast.unparse(node.targets[0]) for node in ast.parse(first).body if isinstance(node, ast.Assign)}
    for node in ast.parse(change).body:
        assert ast.unparse(node.targets[0]) in targets, f"{change.strip()} changes nothing in {notebook}"


def test_the_course_needs_no_container():
    for name in set(re.findall(r"^\*\*Notebook:\*\* `(\S+)\.ipynb`", read(COURSE / "TUTORIALS.md"), flags=re.M)):
        assert "#the-conda-environment" in read(ROOT / "tools" / "sources" / f"{name}.py")


@pytest.fixture
def setup_check():
    spec = importlib.util.spec_from_file_location("setup_check", COURSE / "setup_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_setup_check_says_what_is_missing(setup_check, monkeypatch, capsys):
    assert setup_check.check("Python", setup_check.python)
    assert not setup_check.check("a package", setup_check.package, "no_such_package")
    monkeypatch.setattr(setup_check.importlib, "import_module", lambda name: types.SimpleNamespace(__version__="7.2.0"))
    assert not setup_check.check("ipykernel", setup_check.package, "ipykernel")
    said = capsys.readouterr().out
    assert said.count("OK  ") == 1 and said.count("FAIL") == 2 and "conda env update" in said
