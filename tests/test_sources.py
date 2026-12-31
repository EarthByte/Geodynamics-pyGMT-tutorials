"""
What every notebook of the suite has in common, checked on the sources.

Nothing is executed here. The tests read `tools/sources` as text and make sure
that a notebook opens and closes like the others, that each figure follows the
rules for figures, and that text and reference list belong together.
"""

import ast
import json
import re
import sys
from fnmatch import fnmatch
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from build_notebooks import parse_percent  # noqa: E402

SOURCES = sorted((ROOT / "tools" / "sources").glob("T*.py"))
every = pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.stem[:3])


def cells(path, kind):
    return [body for k, body in parse_percent(path.read_text(encoding="utf-8")) if k == kind]


def calls(path):
    """Every function call in the code cells, as (name, keywords, node)."""
    for body in cells(path, "code"):
        for node in ast.walk(ast.parse(body)):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                yield name, {k.arg for k in node.keywords}, node


@every
def test_the_parts_that_every_notebook_has(path):
    text = "\n".join(cells(path, "markdown"))
    assert re.match(rf"# {path.stem[:3]} — \S", text)
    for heading in ("## Learning objectives", "## Prerequisites and runtime", "## References"):
        assert text.count(heading) == 1, heading
    assert re.search(r"^## (\d+\. )?Extend this$", text, re.M)
    assert re.search(r"\*\*Runtime: (under|about) \d+ (seconds|minutes?)\.?\*\*", text)
    assert text.count("Runs in\n  [the container](") + text.count("Runs in\n  [the conda environment](") == 1
    code = cells(path, "code")
    assert "# === USER CONFIGURATION ===" in code[0] or "# === USER CONFIGURATION ===" in code[1]
    assert any("assert " in body for body in code), "a notebook checks its own results"


@every
def test_printed_text_is_in_one_piece(path):
    """A table that was printed in several goes must not come out with gaps in it."""
    notebook = json.loads((ROOT / "Notebooks" / f"{path.stem}.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        kinds = [(out["output_type"], out.get("name")) for out in cell.get("outputs", ())]
        assert all(a != b or a[0] != "stream" for a, b in zip(kinds, kinds[1:])), "".join(cell["source"])[:80]


@every
def test_figures_carry_no_titles(path):
    for name, keywords, node in calls(path):
        assert name not in ("set_title", "suptitle"), f"line {node.lineno}: {name}"
        if name != "legend":
            assert "title" not in keywords, f"line {node.lineno}: {name}(title=...)"


@every
def test_line_plots_are_checked_before_they_are_shown(path):
    """`plotting.finish` refuses text on top of text and lettering that is too small to read."""
    names = [name for name, _, _ in calls(path)]
    drawn = names.count("subplots")
    assert names.count("finish") >= drawn, f"{drawn} figures drawn with matplotlib, {names.count('finish')} finished"


@every
def test_text_and_references_belong_together(path):
    text = "\n".join(cells(path, "markdown"))
    body, listed = text.split("## References")
    body = re.sub(r"\s+", " ", body + " ".join(cells(path, "code")))
    entries = [re.sub(r"\s+", " ", e).strip() for e in listed.strip().split("\n\n")]
    works = []
    for entry in entries:
        year = re.search(r"\((\d{4})", entry)
        if year is None:                        # a web page, or a note on data
            continue
        first = re.split(r",|\(", entry)[0].strip()
        works.append((first, year.group(1)))
        assert re.sub(r"^(van|von|de)( der| den)? ", "", first) in body, f"listed and not cited: {entry[:60]}"

    # In the text a work is "Name (year)", "Name & Name (year)" or "Name et al. (year)".
    pattern = r"([A-Z\u010c\u00d6][\w\u2019'-]+) (?:et al\.|& [A-Z][\w-]+),? \(?(\d{4})"
    for name, year in re.findall(pattern, body):
        assert any(w.endswith(name) and y == year for w, y in works), f"cited and not listed: {name} {year}"


@every
def test_reference_links_are_dois_or_pages(path):
    listed = "\n".join(cells(path, "markdown")).split("## References")[1]
    for link in re.findall(r"https?://\S+", listed):
        assert link.startswith("https://"), link
        if "doi.org" in link:
            assert re.match(r"https://doi\.org/10\.\d{4,}/\S+$", link), link


def test_the_map_refuses_boxes_that_hide_an_arrow(monkeypatch):
    import check_manifest

    boxes = {label: words for label, words in check_manifest.ON_THE_MAP.items() if label not in ("T18", "T19")}
    monkeypatch.setattr(check_manifest, "ON_THE_MAP", boxes)
    with pytest.raises(SystemExit, match=r"disagree about \['T18', 'T19'\]"):
        check_manifest.map_of(SOURCES)
    # T19 builds on T16 and T17, and not on T18.
    monkeypatch.setattr(check_manifest, "ON_THE_MAP", {**boxes, "T18, T19": "cold, hot and high"})
    with pytest.raises(SystemExit, match="T19 does not lead on from T18 alone"):
        check_manifest.map_of(SOURCES)


def test_ci_executes_every_notebook():
    """The conda environment runs the notebooks that need no container, the image the others."""
    workflows = ROOT / ".github" / "workflows"
    light = re.findall(r"Notebooks/(\S+?)\*\.ipynb", (workflows / "ci.yml").read_text(encoding="utf-8"))
    boxed = re.search(r"notebook: \[(.*)\]", (workflows / "container.yml").read_text(encoding="utf-8"))
    for path in SOURCES:
        name, needs = path.stem[:3], "[the container](" in "\n".join(cells(path, "markdown"))
        assert (name in boxed.group(1).split(", ")) == needs, name
        assert any(fnmatch(name, pattern) for pattern in light) != needs, name
