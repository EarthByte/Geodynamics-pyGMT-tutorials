"""
Static checks on the files that define the container image.

Nothing here needs Docker, so these run with the ordinary test suite on every
pull request. They hold the properties an image release depends on and that an
unrelated edit can remove without anything else noticing:

* the image installs ``jupyterhub``, which provides the ``jupyterhub-singleuser``
  executable a BinderHub starts the image with;
* the image exports ``NB_USER``, which ``.binder/Dockerfile`` relies on;
* a session on a BinderHub finds the notebooks in its home directory;
* every package the image adds is installed at a pinned version, and G-ADOPT's
  pin belongs to the Firedrake release the base image carries;
* the kernel is not one of the ipykernel releases that can lose a request, in
  the image and in the environment files a laptop installs from;
* every place that names an image tag names the same one.

The checks that do need Docker are in ``tools/image-checks/``.
"""

import json
import re
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "ghcr.io/earthbyte/geodyn-pygmt"
CONSTRAINTS = "/opt/image-constraints.txt"
# ipykernel 7.0.0 to 7.3.0 read the kernel's shell socket in one place and write
# to it in another. A request that arrives while a reply goes out can stay unread
# for good: the kernel is idle and the cell never runs (ipython/ipykernel#1529).
LOSES_REQUESTS = SpecifierSet(">=7.0.0,<7.4.0")


def instructions(path):
    """The instructions of a Dockerfile: continuation lines joined, comments dropped."""
    found, current = [], ""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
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
    for line in (ROOT / "image-constraints.txt").read_text(encoding="utf-8").splitlines():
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
    used = set(re.findall(r"\$\{(\w+)\}", (ROOT / ".binder" / "Dockerfile").read_text(encoding="utf-8")))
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


def test_the_image_kernel_is_named_and_does_not_lose_requests():
    names = [normalise(n) for words in pip_installs(ROOT / "Dockerfile")
             for n in requested(words)]
    assert "ipykernel" in names, (
        "the Dockerfile no longer names ipykernel, so the image runs whichever "
        "release the base image ships; name it, or show here that the base "
        "image's own is sound")
    version = pins()["ipykernel"]
    assert not LOSES_REQUESTS.contains(version), (
        f"image-constraints.txt pins ipykernel=={version}, one of the releases "
        "that can leave a new kernel idle with a cell unread")


@pytest.mark.parametrize("name, pattern", [
    ("environment.yml", r"^\s*-\s*ipykernel\b([^#\n]*)"),
    ("requirements.txt", r"^ipykernel\b([^#\n]*)"),
])
def test_environment_files_keep_those_kernels_out(name, pattern):
    found = re.findall(pattern, (ROOT / name).read_text(encoding="utf-8"), flags=re.M)
    assert len(found) == 1, f"{name} should name ipykernel once, with the releases to avoid"
    allowed = SpecifierSet(found[0].strip())
    refused = [v for v in ("7.0.0", "7.0.1", "7.1.0", "7.2.0", "7.3.0")
               if allowed.contains(v)]
    assert not refused, f"{name} allows ipykernel {refused}, which can lose a request"
    assert all(not LOSES_REQUESTS.contains(v) and allowed.contains(v)
               for v in ("6.31.0", "7.4.0")), (
        f"{name} should still allow the kernels that are sound: {found[0].strip()}")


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
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for tag in pattern.findall(text):
            yield path.relative_to(ROOT).as_posix(), tag


def test_one_image_tag_everywhere():
    binder = [t for k, t in instructions(ROOT / ".binder" / "Dockerfile") if k == "FROM"][0]
    assert binder.startswith(IMAGE + ":"), f".binder/Dockerfile builds on {binder}"
    current = binder.split(":", 1)[1]
    stale = [(path, tag) for path, tag in tagged_mentions() if tag != current]
    assert not stale, (
        f".binder/Dockerfile runs {IMAGE}:{current}, but other files name "
        f"another tag: {stale}. The places that name the image move together")


def test_the_library_has_the_version_of_the_release():
    """The image, the library and what T00 prints carry one number."""
    current = [t for k, t in instructions(ROOT / ".binder" / "Dockerfile") if k == "FROM"][0].split(":", 1)[1]
    found = re.search(r'^__version__ = "(.*)"$', (ROOT / "geodynkit" / "__init__.py").read_text(encoding="utf-8"), re.M)
    assert found and found[1] == current, "geodynkit/__init__.py and .binder/Dockerfile name different versions"
    cited = re.search(r'^version: "(.*)"$', (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M)
    assert cited and cited[1] == current, "CITATION.cff names another version than .binder/Dockerfile"
    notebook = json.loads((ROOT / "Notebooks" / "T00_pyGMT_for_model_output.ipynb").read_text(encoding="utf-8"))
    printed = "".join("".join(o.get("text", "")) for c in notebook["cells"] for o in c.get("outputs", []))
    assert f"geodynkit {current}\n" in printed, "build T00 again: it prints the version of the library"


def test_a_binder_session_has_the_notebooks():
    """A BinderHub adds nothing of the repository to a build that has a Dockerfile."""
    binder = instructions(ROOT / ".binder" / "Dockerfile")
    copies = [text.split() for keyword, text in binder if keyword == "COPY"]
    assert ["--chown=1000:1000", ".", "${HOME}"] in copies, (
        "without a COPY of the repository into the home directory, owned by the user of "
        "the image, a session opens on an empty folder")
    assert binder[-1] == ("WORKDIR", "${HOME}"), "a session starts in the last WORKDIR"


@pytest.mark.parametrize("script", ["check_image.sh", "list_added_packages.sh",
                                    "hub_launch_test.py"])
def test_image_check_tools_are_present(script):
    assert (ROOT / "tools" / "image-checks" / script).is_file()


def test_image_check_covers_what_notebooks_take_from_the_image():
    text = (ROOT / "tools" / "image-checks" / "check_image.sh").read_text(encoding="utf-8")
    assert "GEODYN_PLATE_DIR" in text, "the plate reconstruction T15 reads is not checked"
    assert "base_case.py" in text, "the G-ADOPT base case T07 runs is not checked"
    assert ".binder/Dockerfile" in text, "nobody looks whether a session has the notebooks"


def launch_kernels():
    """(further kernels one launch starts, Hub versions the workflow launches behind)."""
    launch = (ROOT / "tools" / "image-checks" / "hub_launch_test.py").read_text(encoding="utf-8")
    kernels = int(re.search(r'"--kernels", type=int, default=(\d+)', launch).group(1))
    workflow = (ROOT / ".github" / "workflows" / "publish-image.yml").read_text(encoding="utf-8")
    # the command, with its continuation line: the image, then the Hub versions
    command = re.search(r"bash \S*check_image\.sh((?:[^\n]*\\\n)*[^\n]*)", workflow).group(1)
    hubs = re.findall(r"(?<![\w.])\d+\.\d+\.\d+(?![\w.])", command)
    assert hubs, "the publish workflow no longer passes JupyterHub versions to check_image.sh"
    return kernels, hubs


def test_launch_test_starts_enough_kernels_to_see_a_rare_fault():
    """The kernels started for each image, over the Hub versions the workflow
    asks for, must catch a fault that strikes one start in a hundred 19 times
    in 20."""
    kernels, hubs = launch_kernels()
    starts = kernels * len(hubs)
    assert 0.99 ** starts <= 0.05, (
        f"{starts} kernel starts for each image miss a 1-in-100 fault "
        f"{0.99 ** starts:.0%} of the time")


def test_texts_give_the_number_of_kernels_the_launch_starts():
    kernels, hubs = launch_kernels()
    launch = (ROOT / "tools" / "image-checks" / "hub_launch_test.py").read_text(encoding="utf-8")
    assert f"The default of {kernels} kernels" in launch
    assert f"makes {kernels * len(hubs)} starts for each image" in " ".join(launch.split())
    gate = " ".join((ROOT / "tools" / "image-checks" / "check_image.sh").read_text(encoding="utf-8").split())
    assert f"then in # {kernels} more" in gate, "check_image.sh's header gives another number"
    guide = " ".join((ROOT / "PUBLISHING.md").read_text(encoding="utf-8").split())
    for phrase in (f"{kernels + 1} kernels", f"then {kernels} more",
                   f"{kernels * len(hubs)} starts for each image"):
        assert phrase in guide, f"PUBLISHING.md no longer says {phrase!r}"


def test_publish_workflow_checks_before_it_tags():
    text = (ROOT / ".github" / "workflows" / "publish-image.yml").read_text(encoding="utf-8")
    check = text.index("tools/image-checks/check_image.sh")
    tag = text.index("imagetools create")
    assert check < tag, "the image checks must run before the tag is created"
    assert re.search(r"needs:\s*\[build,\s*check\]", text), (
        "the job that creates the tag must wait for the check job")
