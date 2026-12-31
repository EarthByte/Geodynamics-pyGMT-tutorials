#!/usr/bin/env python3
"""
Hold the README files against the notebooks and the library.

A row of the tables in `README.md` gives the number of a notebook, its title with
a link to the file, and its runtime. The notebook's own head has the last word on
all three, and this script makes sure that the two agree. It also looks for
notebooks without a source, sources without a notebook, notebooks that
`Notebooks/README.md` leaves out, and links and pictures that lead nowhere.

`geodynkit/README.md` lists the functions of the library, with the first sentence of what
each of them says about itself. This script writes that list as well.

    python3 tools/check_manifest.py            # name every difference
    python3 tools/check_manifest.py --fix      # and write the tables and the list anew
"""

import argparse
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ROW = re.compile(r"^\| *(\d\d) *\|.*$", re.MULTILINE)
UNITS = {"seconds": "s", "minute": "min", "minutes": "min"}
LIST = re.compile(r"(?<=<!-- written by tools/check_manifest.py -->\n).*(?=<!-- to here -->)", re.DOTALL)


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
    parser.add_argument("--fix", action="store_true", help="write the tables and the list anew")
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
        path.write_text(readme, encoding="utf-8")
    listed = {m.group(1): m.group(0) for m in ROW.finditer(readme)}
    problems += [f"README.md does not list T{n}" for n in sorted(set(wanted) - set(listed))]
    problems += [f"README.md lists T{n}, which does not exist" for n in sorted(set(listed) - set(wanted))]
    problems += [f"README.md says\n      {listed[n]}\n    where the notebook says\n      {wanted[n]}"
                 for n in sorted(set(listed) & set(wanted)) if listed[n] != wanted[n]]

    # The list of the library.
    path = ROOT / "geodynkit" / "README.md"
    page = path.read_text(encoding="utf-8")
    if fix:
        page = LIST.sub(lambda m: library(), page)
        path.write_text(page, encoding="utf-8")
    if LIST.findall(page) != [library()]:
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
