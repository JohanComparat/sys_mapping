#!/usr/bin/env python
"""Stellar templates: star surface density per bin of the catalogues of 05_bin_catalogues.py.

For each catalogue ``catalogues/stars_*.fits`` it writes one HEALPix map (RING, equatorial,
float32, N_side 1024 by default) of the star surface density [deg^-2]:

    density = N_stars / (A_pix * f),    f = N_randoms / (A_pix * n_randoms),

where f is the fraction of the pixel inside the Legacy Surveys footprint, measured with the
randoms (``<region>/randoms/randoms-<region>-1-<k>.fits``, 2500 deg^-2 each; the north randoms
are used where ``common.in_north``, the south ones elsewhere, as for the stars). No mask is
applied, except around the Magellanic Clouds named by --mask (circles of ``common.CLOUDS``; the LMC
by default). Pixels at |b| <= 20 deg (pixel centre), in a masked cloud or with f < --min-frac are UNSEEN.

Writes ``$STARS_OUT_DIR/templates/<nside:04d>/``: ``FOOTPRINT_FRAC_NSIDE_<nside>.fits`` and, per
catalogue, ``STARS_<bin>_NSIDE_<nside>.fits`` (density) and ``STARS_<bin>_COUNT_NSIDE_<nside>.fits``.
``--all-sources`` counts every catalogue source; by default only ``IS_STAR``.

    python 06_make_templates.py                       # N_side 1024
    python 06_make_templates.py --nside 512 --randoms 0 1
"""

from __future__ import annotations

import argparse

import fitsio
import healpy as hp
import numpy as np

import common

RAND_DENS = 2500.0  # deg^-2 per random file
B_MIN = 20.0
CHUNK = 20_000_000


def galactic_b_ok(nside: int) -> np.ndarray:
    ra, dec = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), lonlat=True)
    _, b = hp.Rotator(coord=["C", "G"])(ra, dec, lonlat=True)
    return np.abs(b) > B_MIN


def random_counts(nside: int, files: list[int]) -> np.ndarray:
    counts = np.zeros(hp.nside2npix(nside), np.int64)
    for region in ("south", "north"):
        for k in files:
            path = common.LS_DIR / region / "randoms" / f"randoms-{region}-1-{k}.fits"
            if not path.exists():
                raise FileNotFoundError(path)
            with fitsio.FITS(str(path)) as f:
                n = f[1].get_nrows()
                for i0 in range(0, n, CHUNK):
                    t = f[1].read(columns=["RA", "DEC"], rows=np.arange(i0, min(i0 + CHUNK, n)))
                    _, b = hp.Rotator(coord=["C", "G"])(t["RA"], t["DEC"], lonlat=True)
                    north = common.in_north(t["DEC"], b)
                    keep = north if region == "north" else ~north
                    pix = hp.ang2pix(nside, t["RA"][keep], t["DEC"][keep], lonlat=True)
                    counts += np.bincount(pix, minlength=counts.size)
            print(f"{path.name}: done", flush=True)
    return counts


def write(path, m, name, unit, nside, extra=(), mask=()):
    hdr = [("NSIDE_IN", nside, "N_side"), ("B_MIN", B_MIN, "pixels at |b| <= B_MIN are UNSEEN [deg]")]
    for c in mask:
        r0, d0, rad = common.CLOUDS[c]
        hdr.append((f"MASK_{c}", f"{r0} {d0} {rad}", "UNSEEN within: RA Dec radius [deg]"))
    hdr += list(extra)
    hp.write_map(str(path), m.astype(np.float32), nest=False, coord="C", column_names=[name[:68]],
                 column_units=unit, extra_header=hdr, overwrite=True, dtype=np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nside", type=int, default=1024)
    p.add_argument("--randoms", nargs="+", type=int, default=[0, 1, 2, 3], help="random file indices k")
    p.add_argument("--min-frac", type=float, default=0.0, help="UNSEEN below this footprint fraction")
    p.add_argument("--mask", nargs="*", default=["LMC"], choices=sorted(common.CLOUDS),
                   help="clouds to mask (pixel centre within the circle); none: --mask")
    p.add_argument("--catalogues", default="catalogues",
                   help="folder of $STARS_OUT_DIR with the catalogues; other than 'catalogues', the maps go to "
                        "templates/<nside>/<folder>/ (catalogues_colour: G x BP-RP bins of 05b_colour_split.py)")
    p.add_argument("--all-sources", action="store_true", help="count every source, not only IS_STAR")
    a = p.parse_args()

    nside = a.nside
    outdir = common.OUT_DIR / "templates" / f"{nside:04d}"
    if a.catalogues != "catalogues":
        outdir = outdir / a.catalogues
    outdir.mkdir(parents=True, exist_ok=True)
    area = hp.nside2pixarea(nside, degrees=True)
    lat_ok = galactic_b_ok(nside)
    ra_c, dec_c = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), lonlat=True)
    lat_ok &= ~common.in_clouds(ra_c, dec_c, a.mask)
    for old in outdir.glob("STARS_*.fits"):  # bins of an earlier run
        old.unlink()

    nrand = random_counts(nside, a.randoms)
    nfiles = len(a.randoms)
    frac = nrand / (area * RAND_DENS * nfiles)
    seen = lat_ok & (frac > a.min_frac) & (nrand > 0)
    fmap = np.where(seen, frac, hp.UNSEEN)
    write(outdir / f"FOOTPRINT_FRAC_NSIDE_{nside:04d}.fits", fmap, "FOOTPRINT_FRAC", "", nside,
          [("NRAND_F", nfiles, "random files per region")], a.mask)
    print(f"footprint: {seen.sum()} pixels, {(frac[seen]).sum() * area:.0f} deg2 at |b| > {B_MIN}", flush=True)

    for cat in sorted((common.OUT_DIR / a.catalogues).glob("stars_*.fits")):
        name = cat.stem.upper()
        count = np.zeros(hp.nside2npix(nside), np.int64)
        with fitsio.FITS(str(cat)) as f:
            n = f[1].get_nrows()
            for i0 in range(0, n, CHUNK):
                cols = ["ra", "dec"] + ([] if a.all_sources else ["IS_STAR"])
                t = f[1].read(columns=cols, rows=np.arange(i0, min(i0 + CHUNK, n)))
                if not a.all_sources:
                    t = t[t["IS_STAR"].astype(bool)]
                count += np.bincount(hp.ang2pix(nside, t["ra"], t["dec"], lonlat=True), minlength=count.size)
        with np.errstate(divide="ignore", invalid="ignore"):
            dens = np.where(seen, count / (area * frac), hp.UNSEEN)
        cmap = np.where(seen, count, hp.UNSEEN)
        sel = "all" if a.all_sources else "IS_STAR"
        write(outdir / f"{name}_NSIDE_{nside:04d}.fits", dens, name, "deg-2", nside, [("SELECT", sel, "sources counted")], a.mask)
        write(outdir / f"{name}_COUNT_NSIDE_{nside:04d}.fits", cmap, name + "_COUNT", "", nside, [("SELECT", sel, "sources counted")], a.mask)
        print(f"{cat.name}: {count[seen].sum()} sources in the footprint, median density "
              f"{np.median(dens[seen]):.1f} deg-2", flush=True)


if __name__ == "__main__":
    main()
