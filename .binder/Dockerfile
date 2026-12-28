# Binder entry point. Pinned to a frozen tag so the Binder cache stays warm:
# course notebooks are injected at launch via nbgitpuller, so editing a notebook
# never triggers an image rebuild. (Pattern borrowed from
# underworldcode/uw3-binder-launcher.)
#
# BUMP THIS WITH EVERY IMAGE RELEASE, together with every other place that names
# the tag. Publishing a corrected image changes nothing on Binder while this
# line still points at the previous one. tests/test_image.py fails when the
# places disagree.
FROM ghcr.io/earthbyte/geodyn-pygmt:0.1.3

# NB_USER and HOME are exported by the image (the ENV instruction in the main
# Dockerfile). They have to be: an empty ${NB_USER} here would mean `USER` with
# no argument, which is root, and a BinderHub does not run images as root.
USER ${NB_USER}
WORKDIR ${HOME}
