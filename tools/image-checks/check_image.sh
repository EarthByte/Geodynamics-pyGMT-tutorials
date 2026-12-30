#!/usr/bin/env bash
#
# What an image must pass before it is given a tag -- and what anyone can run
# against a published one.
#
#     tools/image-checks/check_image.sh ghcr.io/earthbyte/geodyn-pygmt:<tag>
#     tools/image-checks/check_image.sh <image> 6.3.0 5.6.0
#
# The first form runs the five checks that need only Docker. Each further
# argument is a JupyterHub version: for each one the image's own
# `jupyterhub-singleuser` is launched behind a real Hub of that version and
# logged in to (hub_launch_test.py), which needs network access from inside the
# container to install the Hub. A launch runs a cell in one kernel and then in
# 150 more, each sent its cell as it starts, and takes about three minutes.
#
# The publish workflow runs this on each architecture's freshly built image and
# only then creates the tag, so a tag that exists is an image that passed.
#
# CHECK_IMAGE_DOCKER_ARGS adds arguments to `docker run` for the launch tests
# only -- a proxy, for instance. Never for the other checks: the trust-store
# check must see the image exactly as it is.

set -euo pipefail

IMAGE=${1:?usage: check_image.sh <image> [jupyterhub version ...]}
shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)

echo "== 1/5  Firedrake, G-ADOPT, pyGMT and pyGPlates in one interpreter =="
# The program goes in on stdin: PETSc reads the interpreter's command line when
# Firedrake is imported, and would report `python3 -c` as an unused option.
# Two notebooks take something from the image besides the packages: T15 reads
# the plate reconstruction, and T07 runs the base case that G-ADOPT installs
# with its demos. An image without either builds and starts, and fails in a
# student's hands.
docker run --rm -i "$IMAGE" python3 - <<'PY'
import os, subprocess
import pygmt, firedrake, gadopt, numpy, xarray, pygplates
gmt = subprocess.run(['gmt', '--version'], capture_output=True, text=True).stdout.strip()
print('pygmt', pygmt.__version__, '| GMT', gmt, '| pygplates', pygplates.__version__)
assert tuple(int(p) for p in gmt.split('.')[:2]) >= (6, 5), 'GMT too old for pyGMT 0.19'
plates = os.environ['GEODYN_PLATE_DIR']
assert os.listdir(plates), 'no plate model in ' + plates
demo = os.path.join(os.path.dirname(gadopt.__file__), 'demos', 'mantle_convection',
                    'base_case', 'base_case.py')
assert os.path.isfile(demo), 'G-ADOPT is installed without the base case T07 runs: ' + demo
print('OK: the whole stack imports, the plate model is in', plates)
print('    and the base case T07 runs is at', os.path.dirname(demo))
PY

echo "== 2/5  The image can start on a BinderHub =="
# The Hub exec's \`jupyterhub-singleuser\`. Without the jupyterhub package the
# image builds, publishes and runs by hand, and dies on a BinderHub with a
# message that names the executable and not the missing package. The notebook
# user must be UID 1000, and NB_USER must be exported: .binder/Dockerfile says
# \`USER \${NB_USER}\`, which silently means root when the variable is empty.
docker run --rm "$IMAGE" bash -c '
set -e
command -v jupyterhub-singleuser || { echo "no jupyterhub-singleuser on PATH: the jupyterhub package is not installed"; exit 1; }
echo "jupyterhub-singleuser $(jupyterhub-singleuser --version)"
command -v jupyter              || { echo "no jupyter on PATH"; exit 1; }
test "$(id -u)" = "1000"        || { echo "default user is UID $(id -u), not 1000"; exit 1; }
test -n "${NB_USER:-}"          || { echo "NB_USER is not exported by the image"; exit 1; }
test "$(id -un)" = "$NB_USER"   || { echo "default user $(id -un) is not NB_USER=$NB_USER"; exit 1; }
test -w "$HOME"                 || { echo "HOME=$HOME is not writable"; exit 1; }
echo "OK: binder-ready as $(id -un), UID $(id -u), home $HOME"
'

echo "== 3/5  No stray CA certificates =="
# Building behind a TLS-intercepting proxy can bake the proxy's CA bundle into
# the image and make every student trust it. CI builds on a clean runner;
# assert it anyway.
stray=$(docker run --rm "$IMAGE" env | grep -iE 'REQUESTS_CA_BUNDLE|SSL_CERT_FILE|PIP_CERT' || true)
if [ -n "$stray" ]; then
    echo "the image overrides the TLS trust store: $stray"
    exit 1
fi
echo "OK: trust store is clean"

echo "== 4/5  Installed packages are the ones in image-constraints.txt =="
wanted=$(grep -v '^[[:space:]]*#' "$ROOT/image-constraints.txt" | grep -v '^[[:space:]]*$' | LC_ALL=C sort)
have=$(docker run --rm "$IMAGE" pip freeze --all 2>/dev/null | LC_ALL=C sort)
missing=$(LC_ALL=C comm -23 <(echo "$wanted") <(echo "$have"))
if [ -n "$missing" ]; then
    echo "pinned in image-constraints.txt but not what the image holds:"
    echo "$missing"
    exit 1
fi
echo "OK: all $(echo "$wanted" | wc -l | tr -d ' ') pinned packages are installed at their pinned versions"

echo "== 5/5  A session on a BinderHub opens on the notebooks =="
# A BinderHub builds .binder/Dockerfile and adds nothing of the repository to it.
# Build it the same way, on this image instead of the release it names, and look
# at what a session finds where it starts.
session=$(sed "s|^FROM .*|FROM $IMAGE|" "$ROOT/.binder/Dockerfile" | docker build -q -f - "$ROOT")
docker run --rm "$session" bash -c '
set -e
test "$PWD" = "$HOME"               || { echo "a session starts in $PWD, not in $HOME"; exit 1; }
ls Notebooks/T*.ipynb > /dev/null   || { echo "no notebooks in $HOME"; exit 1; }
test -w Notebooks                   || { echo "the notebooks are not writable for $(id -un)"; exit 1; }
cd Notebooks && python3 -c "import sys; sys.path.insert(0, \"..\"); import geodynkit"
echo "OK: $(ls T*.ipynb | wc -l) notebooks in $PWD, and geodynkit beside them"
'
docker image rm "$session" > /dev/null

for hub in "$@"; do
    echo "== Launch behind JupyterHub $hub =="
    # shellcheck disable=SC2086
    docker run --rm ${CHECK_IMAGE_DOCKER_ARGS:-} \
        -v "$HERE:/image-checks:ro" "$IMAGE" \
        python3 /image-checks/hub_launch_test.py --hub "$hub"
done

echo "== all checks passed for $IMAGE =="
