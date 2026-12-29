"""
Static checks on the files that define the container image.

Nothing here needs Docker, so these run with the ordinary test suite on every
pull request. They hold the properties an image release depends on and that an
unrelated edit can remove without anything else noticing:

* the image installs ``jupyterhub``, which provides the ``jupyterhub-singleuser``
  executable a BinderHub starts the image with;
* the image exports ``NB_USER``, which ``.binder/Dockerfile`` relies on;
* every package the image adds is installed at a pinned version, and G-ADOPT's
  pin belongs to the Firedrake release the base image carries;
* every place that names an image tag names the same one.

The checks that do need Docker are in ``tools/image-checks/``.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "ghcr.io/earthbyte/geodyn-pygmt"
CONSTRAINTS = "/opt/image-constraints.txt"


def instructions(path):
    """The instructions of a Dockerfile: continuation lines joined, comments dropped."""
    found, current = [], ""
    for line in Path(path).read_text().splitlines():
        if line.lstrip().startswith("#") or (not current and not line.strip()):
            continue
        current += " " + line.rstrip().removesuffix("\\")
        if not line.rstrip().endswith("\\"):
            keyword, _, rest = current.strip().partition(" ")
            found.append((keyword.upper(), " ".join(rest.split())))
            current = ""
    return found


def pip_installs(path):
    """Each ``pip install`` command of a Dockerfile, as a list of words."""
    commands = []
    for keyword, text in instructions(path):
        if keyword != "RUN":
            continue
        for part in re.split(r"&&|;", text):
            words = part.split()
            if words[:2] == ["pip", "install"]:
                commands.append(words[2:])
    return commands


def requested(words):
    """The package names on a ``pip install`` line, without options."""
    names, skip = [], False
    for word in words:
        if skip:
            skip = False
        elif word in ("-c", "--constraint", "-r", "--requirement"):
            skip = True
        elif not word.startswith("-"):
            names.append(re.split(r"[<>=!~\[]", word)[0])
    return names


def normalise(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pins():
    """``image-constraints.txt`` as {normalised name: version}."""
    out = {}
    for line in (ROOT / "image-constraints.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s=]+)", line)
        assert match, f"image-constraints.txt: not a plain pin: {line!r}"
        name = normalise(match.group(1))
        assert name not in out, f"image-constraints.txt pins {name} twice"
        out[name] = match.group(2)
    return out


def test_image_installs_jupyterhub():
    names = [n for words in pip_installs(ROOT / "Dockerfile") for n in requested(words)]
    assert "jupyterhub" in names, (
        "the Dockerfile no longer installs jupyterhub: without it the image has "
        "no jupyterhub-singleuser and cannot start on a BinderHub")


def test_image_exports_the_variables_the_binder_entry_point_uses():
    exported = set()
    for keyword, text in instructions(ROOT / "Dockerfile"):
        if keyword == "ENV":
            exported.update(re.findall(r"(\w+)=", text))
    used = set(re.findall(r"\$\{(\w+)\}", (ROOT / ".binder" / "Dockerfile").read_text()))
    assert "NB_USER" in used, ".binder/Dockerfile is expected to say USER ${NB_USER}"
    missing = used - exported
    assert not missing, (
        f".binder/Dockerfile uses {sorted(missing)}, which the image does not "
        "export with ENV. An ARG is not enough: it is gone once the image is "
        "built, and `USER ${NB_USER}` with an empty variable means root")


def test_every_pip_install_is_constrained():
    steps = instructions(ROOT / "Dockerfile")
    copies = [i for i, (k, t) in enumerate(steps)
              if k == "COPY" and t.split() == ["image-constraints.txt", CONSTRAINTS]]
    assert copies, f"the Dockerfile must COPY image-constraints.txt to {CONSTRAINTS}"
    first_pip = min(i for i, (k, t) in enumerate(steps)
                    if k == "RUN" and "pip install" in t)
    assert copies[0] < first_pip, "image-constraints.txt is copied after pip first runs"
    commands = pip_installs(ROOT / "Dockerfile")
    assert commands, "no pip install found in the Dockerfile"
    for words in commands:
        assert "-c" in words and words[words.index("-c") + 1] == CONSTRAINTS, (
            "pip install without `-c " + CONSTRAINTS + "`: " + " ".join(words))


def test_every_requested_package_is_pinned():
    pinned = pins()
    for words in pip_installs(ROOT / "Dockerfile"):
        for name in requested(words):
            assert normalise(name) in pinned, (
                f"the Dockerfile installs {name}, which image-constraints.txt "
                "does not pin")


def test_gadopt_belongs_to_the_base_image_firedrake():
    base = [t for k, t in instructions(ROOT / "Dockerfile") if k == "FROM"][0]
    match = re.fullmatch(r"firedrakeproject/firedrake-vanilla-default:(\d+)\.(\d+)\.\d+",
                         base)
    assert match, f"unexpected base image: {base}"
    gadopt = pins()["gadopt"]
    assert gadopt.split(".")[:2] == list(match.groups()), (
        f"gadopt=={gadopt} is pinned against base image {base}. G-ADOPT X.Y "
        "needs Firedrake X.Y; with a mismatch pip tries to build another "
        "Firedrake from source and the image build fails")


def tagged_mentions():
    """Every ``ghcr.io/earthbyte/geodyn-pygmt:<tag>`` in the repository's text files."""
    suffixes = {".md", ".py", ".yml", ".yaml", ".txt", ".toml", ".sh", ".cff", ".ipynb"}
    skip = {".git", "to_delete", ".ipynb_checkpoints", "__pycache__", ".pytest_cache"}
    pattern = re.compile(re.escape(IMAGE) + r":(\d[\w.\-]*\w)")
    for path in sorted(ROOT.rglob("*")):
        if skip & set(path.relative_to(ROOT).parts) or not path.is_file():
            continue
        if path.suffix not in suffixes and path.name != "Dockerfile":
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        for tag in pattern.findall(text):
            yield path.relative_to(ROOT).as_posix(), tag


def test_one_image_tag_everywhere():
    binder = [t for k, t in instructions(ROOT / ".binder" / "Dockerfile") if k == "FROM"][0]
    assert binder.startswith(IMAGE + ":"), f".binder/Dockerfile builds on {binder}"
    current = binder.split(":", 1)[1]
    # PUBLISHING.md is the dated record of the first release and names that one.
    stale = [(path, tag) for path, tag in tagged_mentions()
             if tag != current and path != "PUBLISHING.md"]
    assert not stale, (
        f".binder/Dockerfile runs {IMAGE}:{current}, but other files name "
        f"another tag: {stale}. The places that name the image move together")


@pytest.mark.parametrize("script", ["check_image.sh", "list_added_packages.sh",
                                    "hub_launch_test.py"])
def test_image_check_tools_are_present(script):
    assert (ROOT / "tools" / "image-checks" / script).is_file()


def test_image_check_covers_what_notebooks_take_from_the_image():
    text = (ROOT / "tools" / "image-checks" / "check_image.sh").read_text()
    assert "GEODYN_PLATE_DIR" in text, "the plate reconstruction T15 reads is not checked"
    assert "base_case.py" in text, "the G-ADOPT base case T07 runs is not checked"


def test_publish_workflow_checks_before_it_tags():
    text = (ROOT / ".github" / "workflows" / "publish-image.yml").read_text()
    check = text.index("tools/image-checks/check_image.sh")
    tag = text.index("imagetools create")
    assert check < tag, "the image checks must run before the tag is created"
    assert re.search(r"needs:\s*\[build,\s*check\]", text), (
        "the job that creates the tag must wait for the check job")
