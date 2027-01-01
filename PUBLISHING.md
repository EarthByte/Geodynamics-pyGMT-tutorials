# Releasing the container image

The notebooks that use G-ADOPT run in `ghcr.io/earthbyte/geodyn-pygmt`, an image that holds
Firedrake, G-ADOPT, pyGMT, pyGPlates and a plate reconstruction. This page says how a new
version of it is made, checked and published. Changing a notebook does not need one.

## What fixes the contents

* The `FROM` line of the `Dockerfile` fixes Firedrake, PETSc and Python. The base is
  `firedrakeproject/firedrake-vanilla-default`, on Ubuntu 24.04, whose GMT 6.5.0 is what
  pyGMT needs. So everything lives in one image without conda.
* `image-constraints.txt` pins every Python package that the image adds. G-ADOPT is the one
  that matters most: each G-ADOPT release needs the Firedrake release of the same number, so
  the two move together, the `FROM` line and the pins in one change.
  `tools/image-checks/list_added_packages.sh <image> <base>` prints the list for a new base.
* ipykernel is replaced by 6.31.0. The base image has 7.2.0, one of the releases that can
  leave a new kernel idle with its first cell unread.

## A release

1. **Open a pull request** with the change, and give the new number to every file that names it:
   `.binder/Dockerfile`, `README.md`, `tools/README.md`, `CITATION.cff` and
   `geodynkit/__init__.py`. T00 prints it, so build that notebook again. `tests/test_image.py`
   fails while they disagree. If the image changes, the pull request also builds it for both
   architectures and runs the checks below, without publishing a tag.
2. **Merge it, and publish a release** on GitHub with the tag `vX.Y.Z` on `main`. From the
   command line `git tag vX.Y.Z && git push origin vX.Y.Z` does the same.
3. **`publish-image.yml` does the rest.** It builds `linux/amd64` and `linux/arm64`, each on a
   machine of its own kind, so that Apple silicon gets a native image. It checks both, and only
   then gives the pair the tag `X.Y.Z` and `latest`. A tag that exists is an image that passed,
   and a failed check leaves the tags where they were.
   `book.yml` builds the book and adds the PDF to the files of the release.
4. **Try it on a BinderHub.** This link opens T07 on the Nectar Research Cloud, for anyone who can
   log in with the Australian Access Federation:
   <https://binderhub.rc.nectar.org.au/v2/gh/EarthByte/Geodynamics-pyGMT-tutorials/main?urlpath=lab/tree/Notebooks/T07_gadopt_base_case.ipynb>.
   T07 uses Firedrake, G-ADOPT and pyGMT together, and takes about four minutes.

Images are not pushed from a laptop. A runner starts clean, and a laptop can carry things into an
image that nobody sees, such as a proxy's certificates or a stale package.

## The checks

`tools/image-checks/check_image.sh <image>` runs them on any image, built locally or pulled:

1. the whole stack imports in one interpreter, and the image holds what two notebooks take from
   it: the plate reconstruction for T15 and the base case of G-ADOPT for T07;
2. the image is fit for a BinderHub: `jupyterhub-singleuser` is there, and the user is the one
   that `.binder/Dockerfile` expects;
3. it does not set `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE` or `PIP_CERT`. An image built behind a
   proxy that intercepts TLS can carry that proxy's certificate authority, and everyone who runs
   it would trust it;
4. its packages are the pinned ones;
5. `.binder/Dockerfile`, built on it as a BinderHub does, opens on the notebooks.

Followed by JupyterHub versions, `check_image.sh <image> 6.3.0 5.6.0`, it also launches the image
behind a real Hub of each version, logs in through it, loads JupyterLab and runs a cell in each of
151 kernels: one, and then 150 more that get their cell as they start. The publish workflow does
this with the two versions above, 300 starts for each image. A kernel that loses a request does so
in about one start in a hundred. A single try would seldom show that, and 300 show it 19 times in
20.

## The package page

The package is public, and has to be, because a BinderHub and students pull it without logging in.
A new package starts private. Its page has the switch, under *Package settings* → *Danger Zone* →
*Change visibility*. If that is greyed out, the organization forbids public packages: the setting is
under *Organization settings* → *Packages* → *Package creation*. A package that has been made public
cannot be made private again.

The label `org.opencontainers.image.source` in the `Dockerfile` ties the package to this repository
and gives it the repository's permissions, if it is there when the package is first published.
