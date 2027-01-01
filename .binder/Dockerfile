# Binder entry point: the released image, with this repository in it.
#
# A BinderHub builds a Dockerfile as it stands and adds nothing of the repository
# to it, so the COPY below is what puts the notebooks into a session. It costs one
# small layer: everything that takes time to build is in the image underneath,
# which is pinned to a release.
#
# BUMP THE TAG WITH EVERY IMAGE RELEASE, together with every other place that
# names it. Publishing a corrected image changes nothing on Binder while this
# line still points at the previous one. tests/test_image.py fails when the
# places disagree.
FROM ghcr.io/earthbyte/geodyn-pygmt:0.10.0

# A number, because older builders do not expand a variable after --chown. It is
# the user of the image and the only one a BinderHub runs it as.
COPY --chown=1000:1000 . ${HOME}

# NB_USER and HOME are exported by the image (the ENV instruction in the main
# Dockerfile). They have to be: an empty ${NB_USER} here would mean `USER` with
# no argument, which is root, and a BinderHub does not run images as root.
USER ${NB_USER}
WORKDIR ${HOME}
