#!/usr/bin/env python3
"""
Build the tutorial notebooks from the plain-Python sources in ``tools/sources``.

The ``.py`` files are the source of truth, in jupytext's ``percent`` format.
Keeping it that way means readable diffs, no output-blob churn in git, and CI
that can execute the notebooks as ordinary code. The ``.ipynb`` files in
``Notebooks/`` are generated, executed, and committed with outputs preserved so
that every figure renders on GitHub without anyone installing a thing.

    python tools/build_notebooks.py            # build + execute all
    python tools/build_notebooks.py T00 T06    # only these
    python tools/build_notebooks.py --no-exec  # build only
    python tools/build_notebooks.py T13 --text-only   # prose changed, code did not

``--text-only`` is for an edit that touches markdown cells alone. It rebuilds
the notebook from its source and carries every output over from the executed
notebook already on disk, without running anything. It refuses if any code cell
differs, because outputs that no longer belong to the code beside them are
worse than no outputs.

``explore.py`` becomes ``course/explore.ipynb``. It is made of sliders, which do nothing
in a stored notebook, so it is written without outputs.
"""

import argparse
import pathlib
import re
import sys
import time

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "tools" / "sources"
OUT = ROOT / "Notebooks"

CELL_RE = re.compile(r"^# %%(.*)$", re.MULTILINE)


def parse_percent(text):
    """Split a jupytext ``percent``-format file into (kind, source) cells."""
    parts = CELL_RE.split(text)
    if parts[0].strip():
        raise ValueError("content before the first '# %%' marker")
    cells = []
    for header, body in zip(parts[1::2], parts[2::2]):
        kind = "markdown" if "[markdown]" in header else "code"
        if kind == "markdown":
            body = "\n".join(
                line[2:] if line.startswith("# ") else line.lstrip("#")
                for line in body.strip("\n").splitlines()
            )
        cells.append((kind, body.strip("\n")))
    return cells


def build(path):
    cells = []
    for kind, body in parse_percent(path.read_text(encoding="utf-8")):
        if not body.strip():
            continue
        cells.append(new_markdown_cell(body) if kind == "markdown"
                     else new_code_cell(body))
    nb = new_notebook(cells=cells)
    # nbformat gives every cell a random id, which makes a rebuild that changed
    # nothing look like a change to every cell. Number them instead.
    for k, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{k:02d}"
    nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python",
                              "name": "python3"}
    nb.metadata.language_info = {"name": "python"}
    return nb


def join_prints(nb):
    """Put what a cell has printed back into one piece.

    A kernel sends printed text whenever it finds the time, and a viewer sets every
    piece apart, so a table comes out with gaps in it, at other rows each time.
    """
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        joined = []
        for out in cell.outputs:
            last = joined[-1] if joined else None
            if last and out.output_type == last.output_type == "stream" and out.name == last.name:
                last.text += out.text
            else:
                joined.append(out)
        cell.outputs = joined


def keep_outputs(nb, dest):
    """Copy outputs from the executed notebook at ``dest`` into ``nb``.

    Returns ``None`` on success, or a message saying why the outputs cannot be
    kept. The code cells must match one for one, in order and to the character.
    """
    if not dest.exists():
        return "no executed notebook on disk to take outputs from"
    old = nbformat.read(dest, as_version=4)
    old_code = [c for c in old.cells if c.cell_type == "code"]
    new_code = [c for c in nb.cells if c.cell_type == "code"]
    if len(old_code) != len(new_code):
        return (f"{len(new_code)} code cells in the source, "
                f"{len(old_code)} in the executed notebook")
    for k, (a, b) in enumerate(zip(old_code, new_code), start=1):
        if a.source != b.source:
            return f"code cell {k} differs from the executed notebook"
        if not a.get("outputs") and a.get("execution_count") is None:
            return f"code cell {k} of the notebook on disk was never executed"
    for a, b in zip(old_code, new_code):
        b.outputs = a.outputs
        b.execution_count = a.execution_count
    for key in ("kernelspec", "language_info"):
        if key in old.metadata:
            nb.metadata[key] = old.metadata[key]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", help="notebook number prefixes to build")
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--text-only", action="store_true",
                    help="refresh the markdown cells and keep the outputs of the "
                         "executed notebook on disk; refuses if a code cell changed")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    sources = sorted(SRC.glob("*.py"))
    if args.which:
        sources = [s for s in sources
                   if any(s.name.startswith(w) for w in args.which)]
    if not sources:
        print("no matching sources", file=sys.stderr)
        return 1

    failures = []
    for src in sources:
        nb = build(src)
        if src.stem == "explore":
            dest = ROOT / "course" / "explore.ipynb"
            nbformat.write(nb, dest)
            print(f"  wrote {dest.relative_to(ROOT)}, without outputs")
            continue
        dest = OUT / (src.stem + ".ipynb")

        if args.text_only:
            problem = keep_outputs(nb, dest)
            if problem:
                failures.append((src.stem, problem + "; re-execute instead"))
                print(f"{src.stem}: {problem}")
                continue
            join_prints(nb)
            nbformat.write(nb, dest)
            print(f"  refreshed the text of {dest.relative_to(ROOT)}, outputs kept")
            continue

        if not args.no_exec:
            from nbclient import NotebookClient

            print(f"executing {src.stem} ...", flush=True)
            t0 = time.time()
            # Execute with the NOTEBOOK'S directory as cwd, not the repo root.
            # That is what nbmake does in CI and what a student gets when they
            # open Notebooks/T01 in JupyterLab, so every notebook's
            # `sys.path.insert(0, "..")` and every relative data path means the
            # same thing everywhere. Building from the repo root instead let
            # those paths be wrong-but-harmless here and broken elsewhere.
            client = NotebookClient(nb, timeout=args.timeout,
                                    kernel_name="python3", record_timing=False,
                                    resources={"metadata": {"path": str(OUT)}})
            try:
                client.execute()
            except Exception as exc:                      # noqa: BLE001
                # the end of a traceback is the part that says what went wrong
                failures.append((src.stem, "\n    ".join(
                    line[:200] for line in str(exc).strip().splitlines()[-14:])))
                print(f"  FAILED after {time.time() - t0:.1f}s")
                nbformat.write(nb, dest)
                continue
            print(f"  ok in {time.time() - t0:.1f}s")

        join_prints(nb)
        nbformat.write(nb, dest)
        print(f"  wrote {dest.relative_to(ROOT)}")

    if failures:
        print("\nFAILURES:")
        for name, msg in failures:
            print(f"  {name}: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
