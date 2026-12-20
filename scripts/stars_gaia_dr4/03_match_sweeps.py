#!/usr/bin/env python
"""Match the Gaia DR4 sources of each sweep box to the Legacy Surveys sweep photometry.

For each sweep file (``sweep-RRRsDDD-RRRsDDD.fits``) it writes, under ``$STARS_OUT_DIR/matched/<region>/``:

* ``<sweep>_gaia.fits``  every Gaia DR4 source of the slim table whose J2017.5 position falls in
  the sweep box, with the sweep columns of its nearest Legacy Surveys counterpart within 1 arcsec
  (prefix ``LS_``; ``LS_MATCHED`` = False and NaN/0 when there is none) and the separation
  ``MATCH_SEP`` [arcsec]. ``GAIA_CAPPED`` marks the sources of a Gaia pixel file that is missing or
  holds exactly 50 000 rows (cut by the archive; the Galactic plane at |b| < 20 deg was not fetched again). The Gaia positions are moved to epoch 2016.0 (the Gaia-based positions
  of the sweeps) before the match.
* ``<sweep>_lspsf.fits`` the Legacy Surveys point sources (TYPE = PSF) of the box with
  r < 22.5, with ``GAIA_MATCHED``; 04_completeness.py uses them.

    python 03_match_sweeps.py --region south --first 0 --stop 50
    python 03_match_sweeps.py --region north

Sweeps whose two outputs exist are skipped.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import fitsio
import healpy as hp
import numpy as np
import numpy.lib.recfunctions as rfn
from scipy.spatial import cKDTree

import common

LS_EPOCH = 2016.0
PSF_R_MAX = 22.5


def sweep_files(region: str) -> list[Path]:
    version = os.environ.get("STARS_LS_VERSION", "11.0")
    return sorted((common.LS_DIR / region / "sweep" / version).glob("sweep-*.fits"))


def read_gaia_box(box):
    """Gaia sources of the box, and the level-5 pixels whose file is incomplete (missing or capped)."""
    parts, bad = [], []
    for pix in common.box_pixels(box):
        path = common.gaia_path(int(pix))
        if not path.exists():
            bad.append(int(pix))
            continue
        g = common.read_fits(path)
        if len(g) == common.GAIA_CAPPED_ROWS:
            bad.append(int(pix))
        parts.append(g[common.in_box(g["ra"], g["dec"], box)])
    gaia = np.concatenate(parts) if parts else None  # each source_id lives in exactly one pixel file
    return gaia, np.array(bad, dtype=np.int64)


def capped(ra, dec, bad) -> np.ndarray:
    pix = hp.ang2pix(common.NSIDE_PART, ra, dec, lonlat=True, nest=True)
    return np.isin(pix, bad)


def match(gaia: np.ndarray, ls: np.ndarray):
    """Index into ``ls`` of the nearest neighbour of each Gaia source (-1 beyond the radius)."""
    ra, dec = common.propagate(gaia["ra"], gaia["dec"], gaia["pmra"], gaia["pmdec"], LS_EPOCH - common.GAIA_EPOCH)
    tree = cKDTree(common.unit_vectors(ls["RA"], ls["DEC"]))
    rad = np.radians(common.MATCH_RADIUS_ARCSEC / 3600.0)
    dist, idx = tree.query(common.unit_vectors(ra, dec), distance_upper_bound=2 * np.sin(rad / 2))
    ok = np.isfinite(dist)
    sep = np.where(ok, np.degrees(2 * np.arcsin(np.minimum(dist, 2.0) / 2)) * 3600.0, np.nan)
    idx = np.where(ok, idx, -1)
    # one LS object for one Gaia source: keep the closest when two Gaia sources share it
    cand = np.flatnonzero(ok)
    cand = cand[np.argsort(sep[cand], kind="stable")]
    _, first = np.unique(idx[cand], return_index=True)
    loser = np.setdiff1d(cand, cand[first])
    idx[loser], sep[loser] = -1, np.nan
    return idx, sep


def empty_like_fill(dtype) -> np.ndarray:
    row = np.zeros(1, dtype=dtype)
    for name in dtype.names:
        if dtype[name].kind == "f":
            row[name] = np.nan
    return row


def process(sweep: Path, outdir: Path) -> None:
    out_g = outdir / f"{sweep.stem}_gaia.fits"
    out_p = outdir / f"{sweep.stem}_lspsf.fits"
    if out_g.exists() and out_p.exists():
        return
    box = common.sweep_box(sweep.name)
    gaia, bad = read_gaia_box(box)
    ls = common.complete_ls(common.read_fits(sweep, common.LS_COLUMNS))
    ls = ls[common.in_box(ls["RA"], ls["DEC"], box)]
    if gaia is None or len(gaia) == 0:
        print(f"{sweep.name}: no Gaia sources (download incomplete?)", flush=True)
        return

    idx, sep = match(gaia, ls)
    has = idx >= 0
    ls_part = np.repeat(empty_like_fill(ls.dtype), len(gaia))
    ls_part[has] = ls[idx[has]]
    ls_part = rfn.rename_fields(ls_part, {n: f"LS_{n}" for n in ls.dtype.names})
    out = rfn.merge_arrays([gaia, ls_part], flatten=True, usemask=False)
    out = rfn.append_fields(out, ["LS_MATCHED", "MATCH_SEP", "GAIA_CAPPED"],
                            [has, sep.astype("f4"), capped(gaia["ra"], gaia["dec"], bad)], usemask=False)

    r = common.flux_to_mag(ls["FLUX_R"], ls["MW_TRANSMISSION_R"])
    psf = (np.char.strip(ls["TYPE"].astype("U")) == "PSF") & (r < PSF_R_MAX)
    matched = np.zeros(len(ls), bool)
    matched[idx[has]] = True
    lspsf = rfn.append_fields(ls[psf], ["GAIA_MATCHED", "GAIA_CAPPED"],
                              [matched[psf], capped(ls["RA"][psf], ls["DEC"][psf], bad)], usemask=False)

    for path, data in [(out_g, out), (out_p, lspsf)]:
        tmp = path.with_suffix(".tmp.fits")
        fitsio.write(str(tmp), data, clobber=True)
        tmp.rename(path)
    print(f"{sweep.name}: {len(gaia)} Gaia, {has.sum()} matched, {psf.sum()} LS PSF, "
          f"{out['GAIA_CAPPED'].sum()} in incomplete Gaia pixels", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", choices=["south", "north"], required=True)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=None)
    p.add_argument("--sweeps", nargs="+", help="sweep names (e.g. sweep-150p000-155p005) instead of a slice")
    p.add_argument("--out", help="output directory (default $STARS_OUT_DIR/matched/<region>)")
    a = p.parse_args()
    files = sweep_files(a.region)
    if a.sweeps:
        files = [f for f in files if f.stem in set(a.sweeps)]
    else:
        files = files[a.first:a.stop]
    outdir = Path(a.out) if a.out else common.OUT_DIR / "matched" / a.region
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} sweeps of {a.region}", flush=True)
    for f in files:
        process(f, outdir)


if __name__ == "__main__":
    main()
