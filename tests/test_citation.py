"""The authors of the suite stand in four files, in one order."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cited():
    """Names and ORCIDs from CITATION.cff, whose entries have one form."""
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    people = re.findall(r'- family-names: (.+)\n    given-names: "(.+)"\n    affiliation: "(.+)"\n    orcid: "https://orcid.org/([\dX-]+)"', text)
    assert len(people) == text.count("family-names:") > 0
    return people


def check_digit(orcid):
    """The last character of an ORCID follows from the others (ISO 7064, mod 11-2)."""
    total = 0
    for digit in orcid.replace("-", "")[:-1]:
        total = 2 * (total + int(digit))
    rest = (12 - total % 11) % 11
    return "X" if rest == 10 else str(rest)


def test_every_author_has_a_valid_orcid():
    for family, _, _, orcid in cited():
        assert re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", orcid) and orcid[-1] == check_digit(orcid), family


def test_zenodo_gets_the_authors_of_the_citation():
    """Without .zenodo.json, Zenodo would take them from the commits."""
    archive = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert [(c["name"], c["affiliation"], c["orcid"]) for c in archive["creators"]] == [
        (f"{family}, {given}", home, orcid) for family, given, home, orcid in cited()]
    assert f'title: "{archive["title"]}"' in (ROOT / "CITATION.cff").read_text(encoding="utf-8")


def test_the_pages_for_readers_name_the_same_authors_in_the_same_order():
    names = [f"{given} {family}" for family, given, _, _ in cited()]
    for page in ("README.md", "CONTRIBUTORS.md"):
        text = (ROOT / page).read_text(encoding="utf-8")
        text = " ".join(text[text.index("## Authors"):].split())
        places = [text.find(name) for name in names]
        assert -1 not in places and places == sorted(places), page
