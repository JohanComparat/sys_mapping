#!/usr/bin/env python
"""Download a slim Gaia DR4 table, one FITS file per HEALPix level-5 pixel (12288 files).

Each pixel is one source_id range, so the query is an index scan on the archive side:

    SELECT <GAIA_COLUMNS> FROM gaiadr4.gaia_source
    WHERE source_id BETWEEN pix * SID_PER_PIX AND (pix + 1) * SID_PER_PIX - 1
      AND phot_g_mean_mag < 21.5

The download resumes: pixels whose file exists are skipped. Files are written to a temporary
name first. Run on a CC login/interactive node (workers may have no internet access).

    python 01_gaia_download.py --check-schema           # compare GAIA_COLUMNS with the archive
    python 01_gaia_download.py --pix 0 100              # pixels 0..99
    python 01_gaia_download.py                          # all pixels
"""

from __future__ import annotations

import argparse
import io
import sys
import time

import numpy as np
import requests
from astropy.table import Table

import common

TAP = {
    "esa": "https://gea.esac.esa.int/tap-server/tap",
    "aip": "https://gaia.aip.de/tap",
}


def tap_sync(url: str, adql: str, timeout: float = 600.0) -> Table:
    r = requests.post(
        f"{url}/sync",
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": adql},
        timeout=timeout,
    )
    r.raise_for_status()
    return Table.read(io.BytesIO(r.content), format="votable")


def check_schema(url: str) -> int:
    schema, table = common.GAIA_TABLE.split(".")
    t = tap_sync(url, f"SELECT column_name FROM tap_schema.columns WHERE table_name = '{common.GAIA_TABLE}'")
    if len(t) == 0:  # some services store the table name without the schema
        t = tap_sync(url, f"SELECT column_name FROM tap_schema.columns WHERE table_name = '{table}'")
    have = {str(c).lower() for c in t["column_name"]}
    missing = [c for c in common.GAIA_COLUMNS if c.lower() not in have]
    print(f"{common.GAIA_TABLE}: {len(have)} columns; missing from GAIA_COLUMNS: {missing or 'none'}")
    return 1 if missing else 0


def query(pix: int) -> str:
    lo = pix * common.SID_PER_PIX
    hi = (pix + 1) * common.SID_PER_PIX - 1
    return (
        f"SELECT {', '.join(common.GAIA_COLUMNS)} FROM {common.GAIA_TABLE} "
        f"WHERE source_id BETWEEN {lo} AND {hi} AND phot_g_mean_mag < {common.G_MAX_DOWNLOAD}"
    )


def download(url: str, pix: int, retries: int = 5) -> int:
    out = common.gaia_path(pix)
    if out.exists():
        return -1
    for attempt in range(retries):
        try:
            t = tap_sync(url, query(pix))
            break
        except (requests.RequestException, ValueError) as err:
            wait = 30 * 2 ** attempt
            print(f"pix {pix}: {err}; retry in {wait} s", file=sys.stderr, flush=True)
            time.sleep(wait)
    else:
        raise RuntimeError(f"pix {pix}: failed after {retries} attempts")
    for c in t.colnames:  # masked -> NaN (floats) so that FITS keeps plain columns
        if t[c].dtype.kind == "f":
            t[c] = np.asarray(t[c].filled(np.nan), dtype=t[c].dtype)
        elif hasattr(t[c], "filled"):
            t[c] = t[c].filled(0)
    tmp = out.with_suffix(".tmp.fits")
    t.write(tmp, overwrite=True)
    tmp.rename(out)
    return len(t)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", choices=sorted(TAP), default="esa")
    p.add_argument("--pix", nargs=2, type=int, metavar=("FIRST", "STOP"),
                   default=[0, 12 * common.NSIDE_PART ** 2])
    p.add_argument("--check-schema", action="store_true")
    a = p.parse_args()
    url = TAP[a.server]
    if a.check_schema:
        sys.exit(check_schema(url))
    common.GAIA_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for pix in range(*a.pix):
        n = download(url, pix)
        if n >= 0:
            total += n
            print(f"pix {pix:05d}: {n} rows (total {total})", flush=True)


if __name__ == "__main__":
    main()
