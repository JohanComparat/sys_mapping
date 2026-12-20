#!/usr/bin/env python
"""Download a slim Gaia DR4 table, one FITS file per HEALPix level-5 pixel (12288 files).

Each pixel is one source_id range, so the query is an index scan on the archive side:

    SELECT <GAIA_COLUMNS> FROM gaiadr4.gaia_source
    WHERE source_id BETWEEN pix * SID_PER_PIX AND (pix + 1) * SID_PER_PIX - 1
      AND phot_g_mean_mag < 21.5

The download resumes: pixels whose file exists are skipped (--redo-capped fetches again those
cut at the 50 000-row default of the synchronous service; --min-abs-b skips the Galactic plane). Files are written to a temporary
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
import fitsio
import healpy as hp
from astropy.table import Table, vstack

import common

# Without MAXREC the synchronous TAP service stops at 50 000 rows, without an error. Each query asks
# for ROW_CAP rows; a query that returns ROW_CAP rows is split (fetch) rather than kept.
ROW_CAP = 500_000
OLD_CAP = 50_000  # cap of the first download (files with this many rows are incomplete)

TAP = {
    "esa": "https://gea.esac.esa.int/tap-server/tap",
    "aip": "https://gaia.aip.de/tap",
}


def tap_sync(url: str, adql: str, timeout: float = 600.0) -> Table:
    r = requests.post(
        f"{url}/sync",
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "MAXREC": ROW_CAP, "QUERY": adql},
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


def query_range(lo: int, hi: int) -> str:
    return (
        f"SELECT {', '.join(common.GAIA_COLUMNS)} FROM {common.GAIA_TABLE} "
        f"WHERE source_id BETWEEN {lo} AND {hi} AND phot_g_mean_mag < {common.G_MAX_DOWNLOAD}"
    )


def query(pix: int) -> str:
    return query_range(pix * common.SID_PER_PIX, (pix + 1) * common.SID_PER_PIX - 1)


def split4(lo: int, hi: int) -> list[tuple[int, int]]:
    step = (hi - lo + 1) // 4
    if step < 1:
        raise RuntimeError(f"[{lo}, {hi}]: range cannot be split further")
    edges = [lo, lo + step, lo + 2 * step, lo + 3 * step, hi + 1]
    return [(a, b - 1) for a, b in zip(edges[:-1], edges[1:])]


def fetch(url: str, lo: int, hi: int, retries: int = 8) -> Table:
    """Rows of the source_id range [lo, hi].

    The range is split in four sub-ranges when a query returns ROW_CAP rows or times out (HTTP 408);
    other errors (503 while the archive is unavailable, broken replies) are retried with waits
    doubling from 30 s up to 30 min.
    """
    for attempt in range(retries):
        try:
            t = tap_sync(url, query_range(lo, hi))
            break
        except requests.HTTPError as err:
            if err.response is not None and err.response.status_code == 408:
                print(f"[{lo}, {hi}]: timeout, split in four", file=sys.stderr, flush=True)
                return vstack([fetch(url, a, b, retries) for a, b in split4(lo, hi)])
            msg = str(err)
        except (requests.RequestException, ValueError) as err:
            msg = str(err)
        wait = min(30 * 2 ** attempt, 1800)
        print(f"[{lo}, {hi}]: {msg}; retry in {wait} s", file=sys.stderr, flush=True)
        time.sleep(wait)
    else:
        raise RuntimeError(f"[{lo}, {hi}]: failed after {retries} attempts")
    if len(t) < ROW_CAP:
        return t
    return vstack([fetch(url, a, b, retries) for a, b in split4(lo, hi)])


def download(url: str, pix: int, redo_capped: bool = False) -> int:
    out = common.gaia_path(pix)
    if out.exists():
        if not (redo_capped and fitsio.read_header(str(out), 1)["NAXIS2"] in (OLD_CAP, ROW_CAP)):
            return -1
    t = fetch(url, pix * common.SID_PER_PIX, (pix + 1) * common.SID_PER_PIX - 1)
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
    p.add_argument("--redo-capped", action="store_true",
                   help=f"download again the existing files that hold exactly {OLD_CAP} or {ROW_CAP} rows")
    p.add_argument("--min-abs-b", type=float, default=0.0,
                   help="skip the pixels whose Galactic latitude is below this everywhere [deg]")
    a = p.parse_args()
    url = TAP[a.server]
    if a.check_schema:
        sys.exit(check_schema(url))
    common.GAIA_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    pixels = np.arange(*a.pix)
    if a.min_abs_b > 0:  # pixel centres; a level-5 pixel is under 2.2 deg across
        ra, dec = hp.pix2ang(common.NSIDE_PART, pixels, nest=True, lonlat=True)
        _, b = hp.Rotator(coord=["C", "G"])(ra, dec, lonlat=True)
        pixels = pixels[np.abs(b) + 2.2 >= a.min_abs_b]
        print(f"{len(pixels)} pixels with |b| >= {a.min_abs_b} deg somewhere", flush=True)
    failed = []
    for pix in pixels:
        pix = int(pix)
        try:
            n = download(url, pix, a.redo_capped)
        except RuntimeError as err:  # left for a later run (the old file, if any, is kept)
            failed.append(pix)
            print(f"pix {pix:05d}: FAILED ({err})", flush=True)
            continue
        if n >= 0:
            total += n
            print(f"pix {pix:05d}: {n} rows (total {total})", flush=True)
    print(f"done: {total} rows; {len(failed)} pixels failed: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
