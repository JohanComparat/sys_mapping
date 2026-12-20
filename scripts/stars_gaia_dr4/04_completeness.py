#!/usr/bin/env python
"""Gaia DR4 completeness against the Legacy Surveys point sources: G95 per N_side 64 pixel.

1. From the matched stars (``*_gaia.fits``), fit G - r as a cubic in g - r (dereddened LS
   magnitudes, 15 < G < 20, both bands measured).
2. Predict G for every LS point source (``*_lspsf.fits``) and count, per N_side 64 pixel and per
   0.1 mag bin of predicted G, the fraction matched to Gaia.
3. G95 of a pixel = upper edge of the last bin, scanning up from G = 17, with fraction >= 0.95
   both counted in a running 0.5 mag window (>= 100 sources). Pixels with too few sources get the global value.

Faint compact galaxies and quasars classified PSF lower the fraction at the faint end, so G95 is
a conservative estimate (a lower limit at high latitude).

Writes ``$STARS_OUT_DIR/completeness/G95_NSIDE_0064.fits`` (RING, UNSEEN outside the data),
``completeness_global.fits`` (fraction vs G over the whole footprint) and ``g_minus_r_fit.txt``.
"""

from __future__ import annotations

import argparse

import fitsio
import healpy as hp
import numpy as np

import common

NSIDE = 64
EDGES = np.arange(15.0, 22.0001, 0.1)
G_START = 17.0
MIN_PER_BIN = 100
WINDOW = 5  # bins (0.5 mag) of the running sum that sets the fraction
LEVEL = 0.95


def files(kind: str):
    return sorted((common.OUT_DIR / "matched").glob(f"*/*_{kind}.fits"))


def fit_colour(max_files: int) -> np.ndarray:
    gr, gmr = [], []
    for f in files("gaia")[:max_files]:
        t = common.read_fits(f, ["phot_g_mean_mag", "LS_FLUX_G", "LS_FLUX_R", "LS_MW_TRANSMISSION_G",
                                  "LS_MW_TRANSMISSION_R", "LS_MATCHED", "GAIA_CAPPED"])
        g = common.flux_to_mag(t["LS_FLUX_G"], t["LS_MW_TRANSMISSION_G"])
        r = common.flux_to_mag(t["LS_FLUX_R"], t["LS_MW_TRANSMISSION_R"])
        G = t["phot_g_mean_mag"]
        ok = t["LS_MATCHED"] & ~t["GAIA_CAPPED"] & np.isfinite(g + r + G) & (G > 15) & (G < 20)
        gr.append((g - r)[ok]); gmr.append((G - r)[ok])
    gr, gmr = np.concatenate(gr), np.concatenate(gmr)
    sel = (gr > -0.5) & (gr < 2.0)
    coef = np.polyfit(gr[sel], gmr[sel], 3)
    for _ in range(3):  # clip outliers
        res = gmr[sel] - np.polyval(coef, gr[sel])
        keep = np.abs(res) < 4 * 1.4826 * np.median(np.abs(res))
        coef = np.polyfit(gr[sel][keep], gmr[sel][keep], 3)
    return coef


def g95(n_all: np.ndarray, n_match: np.ndarray) -> float:
    k = np.ones(WINDOW)
    n_all = np.convolve(n_all, k, mode="same")
    n_match = np.convolve(n_match, k, mode="same")
    centres_ok = EDGES[:-1] >= G_START
    frac = np.where(n_all > 0, n_match / np.maximum(n_all, 1), np.nan)
    last = np.nan
    for i in np.flatnonzero(centres_ok):
        if n_all[i] < MIN_PER_BIN:
            continue
        if frac[i] < LEVEL:
            break
        last = EDGES[i + 1]
    return last


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit-files", type=int, default=200, help="sweeps used for the G - r fit")
    a = p.parse_args()
    out = common.OUT_DIR / "completeness"
    out.mkdir(parents=True, exist_ok=True)

    coef = fit_colour(a.fit_files)
    np.savetxt(out / "g_minus_r_fit.txt", coef, header="G - r = polyval(coef, g - r), dereddened LS mags")

    npix, nb = hp.nside2npix(NSIDE), len(EDGES) - 1
    n_all = np.zeros((npix, nb), np.int64)
    n_match = np.zeros((npix, nb), np.int64)
    for f in files("lspsf"):
        t = common.read_fits(f, ["RA", "DEC", "FLUX_G", "FLUX_R", "MW_TRANSMISSION_G", "MW_TRANSMISSION_R",
                                  "GAIA_MATCHED", "GAIA_CAPPED"])
        t = t[~t["GAIA_CAPPED"]]
        g = common.flux_to_mag(t["FLUX_G"], t["MW_TRANSMISSION_G"])
        r = common.flux_to_mag(t["FLUX_R"], t["MW_TRANSMISSION_R"])
        ok = np.isfinite(g + r) & (g - r > -0.5) & (g - r < 2.0)
        G = r[ok] + np.polyval(coef, (g - r)[ok])
        b = np.digitize(G, EDGES) - 1
        inb = (b >= 0) & (b < nb)
        pix = hp.ang2pix(NSIDE, t["RA"][ok][inb], t["DEC"][ok][inb], lonlat=True)
        np.add.at(n_all, (pix, b[inb]), 1)
        np.add.at(n_match, (pix, b[inb]), t["GAIA_MATCHED"][ok][inb].astype(np.int64))

    tot_a, tot_m = n_all.sum(0), n_match.sum(0)
    g_glob = g95(tot_a, tot_m)
    fitsio.write(str(out / "completeness_global.fits"),
                 {"G_LO": EDGES[:-1], "G_HI": EDGES[1:], "N_LSPSF": tot_a, "N_MATCHED": tot_m}, clobber=True)

    m = np.full(npix, hp.UNSEEN)
    seen = n_all.sum(1) > 0
    for i in np.flatnonzero(seen):
        v = g95(n_all[i], n_match[i])
        m[i] = v if np.isfinite(v) else g_glob
    hp.write_map(str(out / "G95_NSIDE_0064.fits"), m, overwrite=True, dtype=np.float32,
                 extra_header=[("G95_GLOB", float(g_glob), "global G of 95% completeness")])
    v = m[seen]
    print(f"global G95 = {g_glob:.2f}; per pixel: median {np.median(v):.2f}, "
          f"5th percentile {np.percentile(v, 5):.2f}, {seen.sum()} pixels")


if __name__ == "__main__":
    main()
