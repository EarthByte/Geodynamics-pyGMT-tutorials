"""The book: a chapter for every notebook, figures and references that exist, and changes that can be made."""

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book"
CHAPTERS = sorted((BOOK / "chapters").glob("*.md"))
TUTORIALS = [p for p in CHAPTERS if re.fullmatch(r"T\d\d", p.stem)]
SOURCES = {p.stem[:3]: p for p in (ROOT / "tools" / "sources").glob("T*.py")}
MARKDOWN = "https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/blob/main/"


def read(path):
    return path.read_text(encoding="utf-8")


def name(path):
    return path.stem


def test_every_notebook_has_a_chapter():
    assert [p.stem for p in TUTORIALS] == sorted(SOURCES)


@pytest.mark.parametrize("chapter", TUTORIALS, ids=name)
def test_parts_of_a_chapter(chapter):
    text = read(chapter)
    for field in ("question", "learn"):
        assert re.search(rf"^{field}: \S", text.split("\n---\n")[0], flags=re.M), f"no {field}"
    assert text.count("::: key\n") >= 1, "no idea to keep"
    assert text.count("::: try\n") == 1, "nothing to try"
    headings = re.findall(r"^## (.*)$", text, flags=re.M)
    assert headings[-2:] == ["Check yourself", "Where to read more"] and "The notebook, step by step" in headings
    questions, answers = re.search(r"^## Check yourself\n(.*?)::: answers\n(.*?)\n:::", text, flags=re.M | re.S).groups()
    assert re.findall(r"^(\d)\. ", questions, flags=re.M) == ["1", "2", "3", "4"]
    assert re.search(r"^\*\*Answers\.\*\* 1\. \S.* 2\. \S.* 3\. \S.* 4\. \S", answers, flags=re.S)


@pytest.mark.parametrize("chapter", CHAPTERS, ids=name)
def test_text(chapter):
    text = read(chapter)
    assert "XX" not in text and "TODO" not in text
    assert text.count("\n:::\n") + text.endswith("\n:::") == len(re.findall(r"^::: \w+$", text, flags=re.M)), "a box is not closed"
    for target in re.findall(r"\]\((\.\./[^)#\s]+|" + re.escape(MARKDOWN) + r"[^)#\s]+)", text):
        assert (ROOT / target.replace(MARKDOWN, "").removeprefix("../")).exists(), f"{target} is not there"


@pytest.mark.parametrize("chapter", CHAPTERS, ids=name)
def test_figures(chapter):
    text = read(chapter)
    shown, meant = re.findall(r"\{#(fig:[\w-]+)", text), set(re.findall(r"@(fig:[\w-]+)", text))
    assert len(shown) == len(set(shown)) and meant == set(shown), "every figure is mentioned, and every one that is mentioned exists"
    for drawing in re.findall(r"\(drawings/(\w+)\.svg\)", text):
        functions = [f.name for f in ast.parse(read(BOOK / "drawings" / f"{drawing.split('_')[0]}.py")).body if isinstance(f, ast.FunctionDef)]
        assert drawing in functions
    for tag, number in re.findall(r"\(figures/(T\d\d)_(\d+)\.png\)", text):
        cells = json.loads(read(next((ROOT / "Notebooks").glob(f"{tag}_*.ipynb"))))["cells"]
        assert int(number) <= sum("image/png" in o.get("data", {}) for c in cells for o in c.get("outputs", []))


def test_references():
    entries = re.findall(r"^@\w+\{([\w-]+),(.*?)^\}", read(BOOK / "references.bib"), flags=re.M | re.S)
    keys = [key for key, _ in entries]
    assert len(keys) == len(set(keys))
    dois = [doi.lower() for _, body in entries for doi in re.findall(r"doi = \{(.*?)\}", body)]
    assert len(dois) == len(set(dois))
    cited = {key for path in CHAPTERS for key in re.findall(r"(?<![\w/.])@(?!fig:|eq:)([a-z][\w-]*)", read(path))}
    assert not cited - set(keys), "cited, and not in the list"
    assert not set(keys) - cited, "in the list, and never cited"


def changes():
    """(chapter, change) for every change that a chapter proposes."""
    for chapter in TUTORIALS:
        table = re.search(r"^::: try\n(.*?)^:::", read(chapter), flags=re.M | re.S)
        for row in re.findall(r"^\| (`.+?) \|", table[1] if table else "", flags=re.M):
            yield pytest.param(chapter.stem, row, id=f"{chapter.stem}: {row}")


@pytest.mark.parametrize("tag, change", changes())
def test_changes_can_be_made(tag, change):
    """A setting in capitals has a line of its own in the notebook, and an option of a model is one that the notebook uses or names."""
    code = " ".join(re.findall(r"`(.+?)`", change))
    names = [n.strip() for names in re.findall(r"([A-Za-z_][\w, ]*?) *=(?!=)", re.sub(r"\(.*?\)|\".*?\"", "", code)) for n in names.split(",") if n.strip()]
    assert names
    source = read(SOURCES[tag])
    for name in names:
        line = rf"^(?:\w+, )*{name}(?:, \w+)* *= " if name.isupper() else rf"\b{name}="
        assert re.search(line, source, flags=re.M), f"{name} is not a setting of {tag}"
