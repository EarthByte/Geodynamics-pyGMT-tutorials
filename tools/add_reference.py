#!/usr/bin/env python3
"""
Add references to the book's bibliography from their DOIs.

    python tools/add_reference.py 10.1029/JB082i005p00803 10.1038/224125a0

Crossref supplies authors, title, journal, volume, pages and year, so nothing is typed by
hand. An entry gets the key of its first author and year (`parsons1977`), which a chapter
cites as `[@parsons1977]`. Read what is printed: old records can have a title in capitals or
the year in which a paper went online. Correct those in `book/references.bib`; a DOI that is
there already is left as it is.
"""

import html
import json
import pathlib
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request

BIB = pathlib.Path(__file__).resolve().parent.parent / "book" / "references.bib"


def record(doi):
    """What Crossref knows about a DOI."""
    for attempt in range(8):
        try:
            with urllib.request.urlopen(f"https://api.crossref.org/works/{doi}", timeout=40) as answer:
                return json.load(answer)["message"]
        except urllib.error.HTTPError as problem:
            if problem.code == 404:
                return None
            if problem.code != 429:
                raise
            time.sleep(float(problem.headers.get("Retry-After") or 4 * (attempt + 1)))
    raise SystemExit(f"Crossref does not answer for {doi}")


def plain(text):
    """Text without markup and with single spaces."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", text))).strip()


def name(person):
    if "family" not in person:
        return "{" + plain(person.get("name", "")) + "}"
    family, given = plain(person["family"]), plain(person.get("given", ""))
    if family.isupper() and len(family) > 2:
        family = family.title()
    if re.match(r"(van|von|de|den|der|di|du|la|le|ten)\b", family, re.I):          # van Leer is sorted under V
        family = "{" + family + "}"
    return f"{family}, {given}" if given else family


def entry(work, taken):
    people = [name(p) for p in work.get("author") or work.get("editor") or []]
    dates = [work[k]["date-parts"][0][0] for k in ("published-print", "issued", "published") if work.get(k, {}).get("date-parts", [[None]])[0][0]]
    year = dates[0]
    first = unicodedata.normalize("NFKD", people[0].split(",")[0].strip("{}")).encode("ascii", "ignore").decode().lower() if people else "anon"
    key = re.sub(r"[^a-z]", "", first) + str(year)
    while key in taken:
        key = key + "b" if key[-1].isdigit() else key[:-1] + chr(ord(key[-1]) + 1)
    title = plain((work.get("title") or [""])[0])
    if work.get("subtitle") and plain(work["subtitle"][0]).lower() not in title.lower():
        title += ": " + plain(work["subtitle"][0])
    journal = plain((work.get("container-title") or [""])[0])
    pages = (work.get("page") or work.get("article-number") or "").replace("--", "-").replace("-", "--")
    kind = {"journal-article": "article", "book": "book", "monograph": "book", "edited-book": "book", "reference-book": "book",
            "book-chapter": "inbook", "proceedings-article": "inproceedings"}.get(work["type"], "misc")
    fields = [("author" if work.get("author") else "editor", " and ".join(people)), ("title", title), ("year", str(year)),
              ("journal" if kind == "article" else "booktitle", journal if kind != "book" else ""), ("volume", work.get("volume", "")),
              ("number", work.get("issue", "") if kind == "article" else ""), ("pages", pages if kind != "book" else ""),
              ("publisher", "{" + plain(work.get("publisher", "")) + "}" if kind != "article" else ""), ("doi", work["DOI"])]
    return key, f"@{kind}{{{key},\n" + "".join(f"  {k} = {{{v}}},\n" for k, v in fields if v) + "}\n"


def main():
    text = BIB.read_text(encoding="utf-8") if BIB.exists() else ""
    for doi in sys.argv[1:]:
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
        if f"doi = {{{doi.lower()}}}" in text.lower():
            print(f"{doi} is there already")
            continue
        work = record(doi)
        if work is None:
            print(f"Crossref has no work with the DOI {doi}\n")
            continue
        key, new = entry(work, set(re.findall(r"^@\w+\{(\w+),", text, re.M)))
        text = (text.rstrip("\n") + "\n\n" + new).lstrip("\n")
        BIB.write_text(text, encoding="utf-8")
        print(new)
        time.sleep(1)


if __name__ == "__main__":
    main()
