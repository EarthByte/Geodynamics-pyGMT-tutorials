#!/usr/bin/env bash
#
# Pull the image that .binder/Dockerfile names, or build it if it is not published yet.
#
#     tools/image-checks/get_image.sh
#
# Prints one line, IMAGE=<name>, on standard output, and everything else on standard error.

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
IMAGE=$(sed -n 's/^FROM //p' "$ROOT/.binder/Dockerfile")
if ! docker pull -q "$IMAGE" >&2; then
    echo "$IMAGE is not published yet: building it from the Dockerfile" >&2
    docker build -t "$IMAGE" "$ROOT" >&2
fi
echo "IMAGE=$IMAGE"
