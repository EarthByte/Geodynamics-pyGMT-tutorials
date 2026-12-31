#!/usr/bin/env python3
"""
Compare the README files with the notebooks and the library.

A row of the tables in `README.md` gives the number of a notebook, its title with
a link to the file, and its runtime. The notebook's own head has the last word on
all three, and this script makes sure that the two agree. It also looks for
notebooks without a source, sources without a notebook, notebooks that
`Notebooks/README.md` leaves out, and links and pictures that lead nowhere.

Two more things are written by this script: the map in `README.md`, which shows what each
notebook builds on according to its own head, and the list in `geodynkit/README.md`, which has
every function of the library with the first sentence of what it says about itself.

    python3 tools/check_manifest.py            # name every difference
    python3 tools/check_manifest.py --fix      # and write the tables, the map and the list anew
"""

import argparse
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ROW = re.compile(r"^\| *(\d\d) *\|.*$", re.MULTILINE)
UNITS = {"seconds": "s", "minute": "min", "minutes": "min"}
WRITTEN = re.compile(r"(?<=<!-- written by tools/check_manifest.py -->\n).*(?=<!-- to here -->)", re.DOTALL)
# The boxes of the map and what they say. Notebooks that lead straight from one to the next share a box, so
# that the drawing is narrow enough for a phone. The order of the boxes keeps the arrows from crossing and
# leaves the corners at the right to GitHub's buttons.
ON_THE_MAP = {"T00 to T06": "the ladder", "T07": "G-ADOPT", "T09": "shear bands", "T14, T15": "the mantle and<br>its plates",
              "T08": "speed", "T10 to T13": "rifts and<br>mountains", "T20": "sand", "T22": "3-D", "T16": "heat, melt",
              "T17": "roots", "T21": "old rifts", "T19": "a plateau", "T18": "cold and hot"}


def row(source):
    """The row that a notebook's head asks for."""
    text = source.read_text(encoding="utf-8")
    title = re.search(rf"^# # {source.stem[:3]} — (.+)$", text, re.MULTILINE)
    runtime = re.search(r"\*\*Runtime: (under |about )(\d+) (\w+)", text)
    if not title or not runtime:
        raise SystemExit(f"{source.name}: its head has no title or no runtime")
    word, number, unit = runtime.groups()
    return (f"| {source.stem[1:3]} | [{title.group(1)}](Notebooks/{source.stem}.ipynb) "
            f"| {'< ' if word == 'under ' else ''}{number} {UNITS[unit]} |")


def map_of(sources):
    """What builds on what, as a drawing that GitHub makes from these lines (https://mermaid.js.org)."""
    boxes = {}                       # the first notebook of a box: (its label, all of its notebooks)
    for label in ON_THE_MAP:
        numbers = [int(n) for n in re.findall(r"T(\d\d)", label)]
        members = range(numbers[0], numbers[-1] + 1) if " to " in label else numbers
        boxes[f"T{numbers[0]:02d}"] = label, [f"T{n:02d}" for n in members]
    box_of = {name: first for first, (_, members) in boxes.items() for name in members}
    heads = {path.stem[:3]: path.read_text(encoding="utf-8") for path in sorted(sources)}
    if set(heads) != set(box_of):
        raise SystemExit(f"ON_THE_MAP and the notebooks disagree about {sorted(set(heads) ^ set(box_of))}")

    needs, above, conda = {}, {}, {name for name, text in heads.items() if "#the-conda-environment" in text}
    for name, text in heads.items():
        head = text.split("# ## Prerequisites and runtime")[1].split("# * Runs in")[0].replace("All of Part 1", "T06")
        said = {n for n in re.findall(r"T\d\d", head)} - {name}
        above[name] = said.union(*(above[n] for n in said))
        # An arrow only where no other one leads there already.
        needs[name] = {n for n in said if not any(n in above[other] for other in said)}
    for first, (label, members) in boxes.items():
        if first == "T00":
            continue                 # the ladder is climbed step by step, whatever each notebook asks for
        for before, name in zip(members, members[1:]):
            if needs[name] != {before} or (name in conda) != (before in conda):
                raise SystemExit(f"{name} does not lead on from {before} alone: they cannot share the box '{label}'")

    lines = ["```mermaid", '%%{init: {"flowchart": {"nodeSpacing": 26, "rankSpacing": 28, "padding": 9}}}%%', "flowchart TB"]
    lines += [f'    {first}["{label}<br>{words}"]' for (first, (label, _)), words in zip(boxes.items(), ON_THE_MAP.values())]
    for source in boxes:
        onwards = [first for first in boxes if source in {box_of[n] for n in needs[first]} - {first}]
        lines += [f"    {source} --> {' & '.join(onwards)}"] if onwards else []
    lines += ["    classDef conda fill:#dcebf7,stroke:#2b6ca3,color:#10314f",
              "    classDef container fill:#fbe9d7,stroke:#b8722c,color:#4a2a0a",
              f"    class {','.join(first for first in boxes if first in conda)} conda",
              f"    class {','.join(first for first in boxes if first not in conda)} container", "```"]
    return "\n".join(lines) + "\n"


def first_sentence(node):
    """The first sentence of a docstring, in Markdown."""
    text = " ".join((ast.get_docstring(node) or "").split("\n\n")[0].split())
    text = re.sub(r":\w+:`", "`", text).replace("``", "`")
    return re.split(r"(?<!et al)(?<=\.) (?=[A-Z`*])", text)[0].rstrip(".") + "."


def library():
    """What `geodynkit/README.md` has to say about each module, its functions and its classes."""
    folder = ROOT / "geodynkit"
    contents = ast.get_docstring(ast.parse((folder / "__init__.py").read_text(encoding="utf-8")))
    contents = contents.split("What is in it:\n\n")[1].split("\n\n")[0]
    modules = [name for line in contents.splitlines() for name in re.split(r"  +", line.strip())[0].split(", ")]
    missing = {p.stem for p in folder.glob("*.py")} - {"__init__"} ^ set(modules)
    if missing:
        raise SystemExit(f"geodynkit/__init__.py and its folder disagree about {sorted(missing)}")
    sources = {p.stem[:3]: p for p in sorted((ROOT / "tools" / "sources").glob("T*.py"))}
    pages = []
    for module in modules:
        tree = ast.parse((folder / f"{module}.py").read_text(encoding="utf-8"))
        imports = re.compile(rf"^from geodynkit\.{module} |^from geodynkit import .*\b{module}\b", re.MULTILINE)
        users = [f"[{n}](../Notebooks/{p.stem}.ipynb)" for n, p in sources.items() if imports.search(p.read_text(encoding="utf-8"))]
        lines = [f"### [`{module}`]({module}.py)", "", first_sentence(tree)]
        if len(users) == len(sources):
            lines[-1] += " In every notebook."
        elif len(users) > 6:
            lines[-1] += f" In {', '.join(users[:4])} and {len(users) - 4} more notebooks."
        elif users:
            lines[-1] += f" In {', '.join(users[:-1])}{' and ' if users[1:] else ''}{users[-1]}."
        lines.append("")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                line = f"* `{node.name}`: {first_sentence(node)}"
                methods = [f"`{m.name}`" for m in getattr(node, "body", []) if isinstance(node, ast.ClassDef)
                           and isinstance(m, ast.FunctionDef) and not m.name.startswith("_")]
                lines.append(line + (f" It has {', '.join(methods)}." if methods else ""))
        pages.append("\n".join(lines))
    return "\n" + "\n\n".join(pages) + "\n\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fix", action="store_true", help="write the tables, the map and the list anew")
    fix = parser.parse_args().fix

    sources = {p.stem: p for p in sorted((ROOT / "tools" / "sources").glob("T*.py"))}
    built = {p.stem for p in (ROOT / "Notebooks").glob("T*.ipynb")}
    problems = [f"{name} has a source and no notebook" for name in sorted(set(sources) - built)]
    problems += [f"{name} has a notebook and no source" for name in sorted(built - set(sources))]

    # The tables of the README, row by row.
    path = ROOT / "README.md"
    readme = path.read_text(encoding="utf-8")
    wanted = {p.stem[1:3]: row(p) for p in sources.values()}
    if fix:
        readme = ROW.sub(lambda m: wanted.get(m.group(1), m.group(0)), readme)
        readme = WRITTEN.sub(lambda m: map_of(sources.values()), readme)
        path.write_text(readme, encoding="utf-8")
    listed = {m.group(1): m.group(0) for m in ROW.finditer(readme)}
    problems += [f"README.md does not list T{n}" for n in sorted(set(wanted) - set(listed))]
    problems += [f"README.md lists T{n}, which does not exist" for n in sorted(set(listed) - set(wanted))]
    problems += [f"README.md says\n      {listed[n]}\n    where the notebook says\n      {wanted[n]}"
                 for n in sorted(set(listed) & set(wanted)) if listed[n] != wanted[n]]

    if WRITTEN.findall(readme) != [map_of(sources.values())]:
        problems.append("the map in README.md is not what the heads of the notebooks say: run this script with --fix")

    # The list of the library.
    path = ROOT / "geodynkit" / "README.md"
    page = path.read_text(encoding="utf-8")
    if fix:
        page = WRITTEN.sub(lambda m: library(), page)
        path.write_text(page, encoding="utf-8")
    if WRITTEN.findall(page) != [library()]:
        problems.append("geodynkit/README.md does not list the library as it is: run this script with --fix")

    # The other README names every notebook, and no link of any of them is dead.
    inner = (ROOT / "Notebooks" / "README.md").read_text(encoding="utf-8")
    problems += [f"Notebooks/README.md does not mention {name}" for name in sources if name not in inner]
    for name in ("README.md", "Notebooks/README.md", "geodynkit/README.md", "tools/README.md", "PUBLISHING.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)#\s]+)|(?:src|href)=\"([^\"#]+)", text):
            target = link[0] or link[1]
            if "://" not in target and not ((ROOT / name).parent / target).exists():
                problems.append(f"{name} links to {target}, which does not exist")

    if problems:
        print("The README files and the notebooks disagree:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print(f"{len(sources)} notebooks, and the README files agree with them")


if __name__ == "__main__":
    main()
