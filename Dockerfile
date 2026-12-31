# Combined image: Firedrake + G-ADOPT + pyGMT, no conda.
# Verified 3 Aug 2026 — all three import cleanly in one interpreter.
FROM firedrakeproject/firedrake-vanilla-default:2026.4.1

# These labels must be present at PUBLISH time, not added later. The
# org.opencontainers.image.source label is what links the package to the repo,
# and GitHub only grants the package the repo's access permissions if the link
# exists *before* the first publish. Linking afterwards keeps whatever
# permissions the package already had.
LABEL org.opencontainers.image.source="https://github.com/EarthByte/Geodynamics-pyGMT-tutorials" \
      org.opencontainers.image.description="Firedrake + G-ADOPT + pyGMT for the Geodynamics-pyGMT teaching notebooks" \
      org.opencontainers.image.licenses="BSD-3-Clause"

USER root
# Ubuntu 24.04 apt ships GMT 6.5.0 == pyGMT 0.19's minimum.
# Debian/Ubuntu provide only libgmt.so.6, so pyGMT needs the .so symlink.
# Resolve the multiarch directory rather than hardcoding x86_64-linux-gnu —
# this image is built for arm64 as well, where the path is aarch64-linux-gnu.
RUN apt-get update && apt-get install -y --no-install-recommends \
        gmt gmt-dcw gmt-gshhg ghostscript \
 && rm -rf /var/lib/apt/lists/* \
 && lib="$(find /usr/lib -name 'libgmt.so.6*' -type f -print -quit)" \
 && ln -sf "$lib" "$(dirname "$lib")/libgmt.so" \
 && test -e "$(dirname "$lib")/libgmt.so"

# Every pip line below installs against image-constraints.txt, which fixes the
# version of each package these layers add. G-ADOPT is the reason it cannot be
# left to pip: each G-ADOPT release needs the Firedrake release of the same
# number, the FROM line above fixes Firedrake, and an unpinned `pip install
# gadopt` therefore breaks the build the day G-ADOPT's next release appears.
# The file stays in the image as the record of what it was built from.
COPY image-constraints.txt /opt/image-constraints.txt

# jupyterhub is NOT optional for a BinderHub image: it provides the
# `jupyterhub-singleuser` executable that the hub exec's to start the server.
# Without it the image builds, pushes and runs perfectly by hand, and then
# fails on Binder with
#   exec: "jupyterhub-singleuser": executable file not found in $PATH
# which says nothing about the actual omission.
#
# ipykernel is named because the base image's own is replaced. Releases 7.0.0
# to 7.3.0 read requests from the kernel's shell socket in one place and write
# the replies to it in another, and a request that arrives during a reply can
# stay unread for good: the kernel sits idle and the cell never runs. With the
# base image's 7.2.0 that struck between 1 and 3 kernel starts in 100 behind a
# Hub. The pin is 6.31.0, the last release in which one stream does both, and
# it needs nothing newer than the base image holds; 7.4.0 repairs the 7 series
# but asks for a newer tornado and jupyter_client than the base image's. Drop
# ipykernel from this line and from image-constraints.txt when the base image
# ships 7.4.0 or later.
RUN pip install --no-cache-dir -c /opt/image-constraints.txt \
        gadopt pygmt xarray netCDF4 imageio imageio-ffmpeg \
        jupyterhub jupyterlab notebook nbgitpuller ipykernel

# pyGPlates, for T15. The wheel links against libGL even though nothing here
# draws anything, so libgl1 is not optional -- without it the import fails with
# "libGL.so.1: cannot open shared object file". Wheels exist for cp312 on both
# manylinux x86_64 and aarch64, which is what keeps this image multi-arch.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir -c /opt/image-constraints.txt \
        pygplates plate-model-manager

# The Muller et al. (2022) 1 Ga reconstruction, baked in at build time so the
# notebooks need no network. About 57 MB against a 7.5 GB image, and the
# alternative -- fetching at runtime -- would break both offline use and CI.
ENV GEODYN_PLATE_DIR=/opt/plate-model
RUN python3 -c "\
from plate_model_manager import PlateModelManager; \
m = PlateModelManager().get_model('muller2022', data_dir='/opt/plate-model'); \
m.get_rotation_model(); m.get_topologies()" \
 && chmod -R a+rX /opt/plate-model \
 && du -sh /opt/plate-model

# BinderHub requires a UID-1000 user that owns $HOME, and forbids running as root.
ARG NB_USER=jovyan
ARG NB_UID=1000
# Ubuntu 24.04 base images already ship a UID-1000 'ubuntu' user; remove it first.
RUN if id -u ${NB_UID} >/dev/null 2>&1; then userdel -r "$(id -un ${NB_UID})" || true; fi \
 && useradd -m -s /bin/bash -u ${NB_UID} ${NB_USER}
ENV NB_USER=${NB_USER} \
    HOME=/home/${NB_USER} \
    PYGMT_USE_EXTERNAL_DISPLAY=false
WORKDIR ${HOME}
USER ${NB_USER}
