#!/usr/bin/env python3
"""
Build the tutorial book, a PDF, from the text files in `book/`.

    pip install -r book/requirements.txt      # pandoc and Typst, on any system
    python tools/build_book.py                # book/build/Modelling-the-Solid-Earth.pdf
    python tools/build_book.py --only T01     # one chapter, while you write it
    python tools/build_book.py --picture images/book.png    # and three of its pages for the README

The chapters are Markdown files in `book/chapters/`. This script

* takes the title, the runtime and the place where it runs of each tutorial from the
  head of its notebook, and its figures from the executed notebook;
* makes the drawings, which are functions in `book/drawings/`;
* turns the chapters into Typst with pandoc and `book/filter.lua`, and sets them with
  `book/layout.typ`.

So a figure or a title that changes in a notebook changes in the book when it is built again.
"""

import argparse
import base64
import importlib
import io
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BOOK, BUILD = ROOT / "book", ROOT / "book" / "build"
NOTEBOOKS = "https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/blob/main/Notebooks/"


def head(tag):
    """What the first cell of a notebook says about it: title, part, runtime and place."""
    source = next((ROOT / "tools" / "sources").glob(f"{tag}_*.py"))
    text = re.sub(r"\n# ?", " ", source.read_text(encoding="utf-8").split("# %%\n")[0])
    return dict(tag=tag, stem=source.stem,
                title=re.search(rf"# {tag} — (.*?)  \*\*Part", text)[1].strip(),
                part=int(re.search(r"\*\*Part (\d)", text)[1]),
                runtime=re.search(r"\*\*Runtime: about (.*?)\.?\*\*", text)[1],
                conda="[the conda environment]" in text)


def take_figures(tags):
    """The figures of the executed notebooks, as T01_1.png and so on."""
    folder = BUILD / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for tag in tags:
        notebook = json.loads(next((ROOT / "Notebooks").glob(f"{tag}_*.ipynb")).read_text(encoding="utf-8"))
        pictures = [o["data"]["image/png"] for c in notebook["cells"] for o in c.get("outputs", []) if "image/png" in o.get("data", {})]
        for number, picture in enumerate(pictures, 1):
            (folder / f"{tag}_{number}.png").write_bytes(base64.b64decode(picture))


def version():
    """The version of the suite, which is also that of its image and of this book."""
    return re.search(r'__version__ = "(.*?)"', (ROOT / "geodynkit" / "__init__.py").read_text(encoding="utf-8"))[1]


def make_drawings(names):
    """Run the functions in book/drawings that the chapters ask for."""
    sys.path[:0] = [str(ROOT), str(BOOK)]
    from drawings import common

    (BUILD / "drawings").mkdir(parents=True, exist_ok=True)
    for name in sorted(names):
        draw = getattr(importlib.import_module(f"drawings.{name.split('_')[0]}"), name)
        common.save(draw(), BUILD / "drawings" / f"{name}.svg")


def all_words(text):
    """The list of words: those that the chapters explain in their margins, and those that the list brings itself."""
    entries = {word: (meaning, tag) for word, meaning, tag in re.findall(r'^\[(.+?)\]\{\.entry def="(.+?)" in="(T\d\d)"\}$', text, re.M)}
    for path in sorted((BOOK / "chapters").glob("T*.md")):
        for word, meaning in re.findall(r'\[([^\]]+)\]\{\.term def="([^"]+)"\}', path.read_text(encoding="utf-8")):
            if word in entries:
                raise SystemExit(f"'{word}' is explained twice, the second time in {path.name}")
            entries[word] = (meaning, path.stem)
    lines = [f'[{word}]{{.entry def="{meaning}" in="{tag}"}}' for word, (meaning, tag) in sorted(entries.items(), key=lambda e: e[0].lower())]
    start, end = text.index("::: words\n") + len("::: words\n"), text.index("\n:::", text.index("::: words\n"))
    return text[:start] + "\n\n".join(lines) + text[end:]


def fields_and_text(path):
    """What stands between the dashes at the top of a file, and the text below them."""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return {}, text
    top, text = text[4:].split("\n---\n", 1)
    return dict(re.findall(r"^(\w+): *(.*)$", top, re.M)), text


def typst_of(text):
    """Markdown as Typst."""
    import pypandoc

    # No new line within 50 000 or between a number and its unit.
    text = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "\u202f", text)
    text = re.sub(r"(?<=\d) (?=(?:km|m|cm|mm|K|°C|W|Pa|MPa|GPa|TN|kg|J|s|h|Ma|Ga|per cent)\b)", "\u00a0", text)
    text = re.sub(r"(?<=\d) × (?=10)", "\u00a0×\u00a0", text)
    text = re.sub(r"(?<=[\d\u00a0 ])(TN|mW|µW|N|W|cm|km|mm|m|kg|kJ|J)/(?=(?:m|s|yr|kg|K|mol)\b|\()", "\\1/\u2060", text)       # nor within TN/m
    return pypandoc.convert_text(text, "typst", format="markdown+smart-auto_identifiers",
                                 extra_args=["--wrap=none", f"--lua-filter={BOOK / 'filter.lua'}", "--shift-heading-level-by=1"])


def part_page(number, chapters):
    """The page before a part: what it is about, and the question of each of its chapters."""
    fields, text = fields_and_text(BOOK / "parts" / f"{number}.md")
    questions = ", ".join(f'("{p.stem}", [{fields_and_text(p)[0]["question"]}])' for p in chapters)
    return f'#part-page({number}, "{fields["title"]}", [{typst_of(text).strip()}], ({questions},))'


def listing(place):
    """A piece of a program, for a line such as <!-- course/basin.py, cell 1 -->."""
    cells = re.split(r"^# %%\n", (ROOT / place[1]).read_text(encoding="utf-8"), flags=re.M)
    return f"```python\n{cells[int(place[2]) - 1].strip()}\n```"


def convert(path):
    """One chapter as Typst, with what stands at its top."""
    fields, text = fields_and_text(path)
    text = re.sub(r"^<!-- (\S+), cell (\d+) -->$", listing, text, flags=re.M)
    text = text.replace("geodyn-pygmt:VERSION", f"geodyn-pygmt:{version()}")
    if "::: words\n" in text:
        text = all_words(text)
    body = typst_of(text)
    if re.fullmatch(r"T\d\d", path.stem):
        about = head(path.stem)
        place = "the conda environment, on any laptop" if about["conda"] else "the container, with Docker or on a BinderHub"
        rows = [("The question", fields["question"]), ("You will learn", fields["learn"]),
                ("The notebook", f'#link("{NOTEBOOKS}{about["stem"]}.ipynb")[{about["stem"]}.ipynb], about {about["runtime"]}, in {place}')]
        if "before" in fields:
            rows.insert(2, ("Read before", fields["before"]))
        table = ", ".join(f"([{name}], [{value}])" for name, value in rows)
        number = str(int(path.stem[1:]))
        return f'#chapter("{path.stem}", "{number}", [{about["title"]}], {about["part"]})\n#glance(({table},))\n\n{body}\n'
    return f'#chapter("{fields.get("tag", "")}", "{fields.get("number", "")}", [{fields["title"]}], 0)\n\n{body}\n'


def show_pages(pages, path):
    """Pages, given as the bytes of PNG files, side by side in one picture."""
    from PIL import Image, ImageOps

    pages = [ImageOps.expand(Image.open(io.BytesIO(page)).convert("RGB"), 1, "#c9ced4") for page in pages]
    wide, high = pages[0].size
    row = Image.new("RGBA", (len(pages) * wide + (len(pages) - 1) * 24, high), (255, 255, 255, 0))
    for number, page in enumerate(pages):
        row.paste(page, (number * (wide + 24), 0))
    row.quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="chapters by their file names, such as T01")
    parser.add_argument("--out", type=pathlib.Path, default=BUILD / "Modelling-the-Solid-Earth.pdf")
    parser.add_argument("--picture", type=pathlib.Path, help="where to put a picture of the cover and two other pages")
    args = parser.parse_args()

    import typst

    chapters = sorted((BOOK / "chapters").glob("*.md"), key=lambda p: (p.stem[0] == "Z", p.stem[0] == "T", p.stem))
    if args.only:
        chapters = [p for p in chapters if p.stem in args.only]
    front = "" if args.only else (BOOK / "front.typ").read_text(encoding="utf-8")
    texts = [front, *(p.read_text(encoding="utf-8") for p in chapters)]
    take_figures(sorted({tag for text in texts for tag in re.findall(r"figures/(T\d\d)_\d+\.png", text)}))
    make_drawings({name for text in texts for name in re.findall(r"\(drawings/(\w+)\.svg\)", text)})

    pages = ['#import "../layout.typ": *', "#show: book", f'#let version = "{version()}"', front]
    part = 0
    for path in chapters:
        if re.fullmatch(r"T\d\d", path.stem) and not args.only and head(path.stem)["part"] != part:
            part = head(path.stem)["part"]
            pages.append(part_page(part, [p for p in chapters if re.fullmatch(r"T\d\d", p.stem) and head(p.stem)["part"] == part]))
        pages.append(convert(path))
    pages.append('#chapter("", "", [References], 0)\n#{ set text(size: 0.92em); set par(justify: false); bibliography("../references.bib", title: none, style: "apa") }')
    main_file = BUILD / "book.typ"
    main_file.write_text("\n\n".join(pages), encoding="utf-8")

    typst.compile(main_file, output=args.out, root=BOOK, font_paths=[BOOK / "fonts"], ignore_system_fonts=True)
    def ask(label):
        return json.loads(typst.query(main_file, label, field="value", root=BOOK, font_paths=[BOOK / "fonts"], ignore_system_fonts=True))

    crowded = sorted({note["page"] for note in ask("<notes-top>") if note["top"] < 60})
    if crowded:
        raise SystemExit(f"there are more notes than the margin holds on pages {crowded}")
    pictures = [(p["chapter"], p["number"], p["page"], p["top"]) for p in ask("<picture-place>")]
    for before, after in zip(pictures, pictures[1:]):
        if before[0] == after[0] and before[2:] > after[2:]:
            print(f"look at page {after[2]}: Figure {after[0]}.{after[1]} stands before Figure {before[0]}.{before[1]}")
    for page in sorted({p["page"] for p in ask("<picture-place>") if p["above"]}):
        print(f"look at page {page}: a figure stands above the title of the chapter")
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB")
    if args.picture:
        places = {(chapter, number): page for chapter, number, page, _ in pictures}
        drawn = typst.compile(main_file, format="png", ppi=66, root=BOOK, font_paths=[BOOK / "fonts"], ignore_system_fonts=True)
        show_pages([drawn[page - 1] for page in (1, places["20", 1], places["15", 3])], args.picture)


if __name__ == "__main__":
    main()
