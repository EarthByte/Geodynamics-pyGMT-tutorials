#!/usr/bin/env python3
"""
The relief of eastern Tibet that T19 compares its models with.

Cuts a window out of a global grid with a point every ten arc-minutes and
writes it, in whole metres, to `tools/eastern_tibet.nc`. The notebook reads
that file, so it needs no network.

The heights are those of ETOPO1 (NOAA, public domain; doi:10.7289/V5C8276M) as
gridded and published by Fatiando a Terra (Uieda, 2022, CC BY 4.0;
doi:10.5281/zenodo.5882203).

    python3 tools/eastern_tibet.py                  # fetch the grid (2.7 MB) and cut
    python3 tools/eastern_tibet.py --grid FILE      # cut from a copy that is there
"""

import argparse
import hashlib
import os
import tempfile
import urllib.request

import xarray as xr

URL = ("https://github.com/fatiando-data/earth-topography-10arcmin/releases/download/"
       "v1/earth-topography-10arcmin.nc")
SHA256 = "e45628a3f559ec600a4003587a2b575402d22986651ee48806930aa909af4cf6"
LON, LAT = (86.0, 112.0), (17.0, 38.0)
RECORD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eastern_tibet.nc")


def window(path):
    """The window as a DataArray called `relief`, in metres."""
    with xr.open_dataset(path) as grid:
        cut = grid["topography"].sel(longitude=slice(*LON), latitude=slice(*LAT)).load()
    relief = cut.round().astype("int16").rename(longitude="lon", latitude="lat").rename("relief")
    relief.attrs = dict(
        long_name="height above sea level", units="m",
        source="ETOPO1, doi:10.7289/V5C8276M (public domain), as gridded by Fatiando a Terra, "
               "doi:10.5281/zenodo.5882203 (CC BY 4.0)",
        comment="cut to eastern Tibet and rounded to whole metres by tools/eastern_tibet.py")
    return relief


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", help="a copy of the global grid, instead of fetching it")
    p.add_argument("--out", default=RECORD)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = a.grid or urllib.request.urlretrieve(URL, os.path.join(tmp, "grid.nc"))[0]
        with open(path, "rb") as f:
            found = hashlib.sha256(f.read()).hexdigest()
        if found != SHA256:
            raise SystemExit(f"{path} is not the grid this script expects (sha256 {found})")
        relief = window(path)
    relief.to_netcdf(a.out, encoding={"relief": dict(zlib=True, complevel=9, shuffle=True)})
    print(f"wrote {os.path.relpath(a.out)}: {relief.sizes['lat']} by {relief.sizes['lon']} points, "
          f"{int(relief.min())} to {int(relief.max())} m, {os.path.getsize(a.out) / 1024:.0f} kB")


if __name__ == "__main__":
    main()
