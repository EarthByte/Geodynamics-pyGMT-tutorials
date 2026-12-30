#!/usr/bin/env bash
#
# Print the Python packages an image holds beyond its base image, one
# `name==version` per line: the body of image-constraints.txt.
#
#     tools/image-checks/list_added_packages.sh \
#         ghcr.io/earthbyte/geodyn-pygmt:<tag> \
#         firedrakeproject/firedrake-vanilla-default:<the tag in the Dockerfile's FROM line>
#
# Run it on an image that has passed check_image.sh and the notebooks, and paste
# the output under the header of image-constraints.txt. A package the image's
# layers upgraded appears with its new version; one they left alone does not
# appear, which is how the base image's own packages stay out of the file.

set -euo pipefail

IMAGE=${1:?usage: list_added_packages.sh <image> <base image>}
BASE=${2:?usage: list_added_packages.sh <image> <base image>}
export LC_ALL=C

# Only plain pins take part: pip also prints the base image's editable Firedrake
# checkout, and words it differently for root and for the notebook user.
pins() {
    docker run --rm "$1" pip freeze --all 2>/dev/null \
        | grep -E '^[A-Za-z0-9][A-Za-z0-9._-]*==[^[:space:]]+$' | sort
}

comm -13 <(pins "$BASE") <(pins "$IMAGE") | sort -f
