#!/usr/bin/env python
"""Star catalogues in bins of Gaia G magnitude, finer below G = 16 (colour splits come later).

Reads every ``matched/<region>/*_gaia.fits``, keeps the sources with G below the completeness
limit of their N_side 64 pixel (``G95`` map of 04_completeness.py; ``--g-max`` caps it), adds

* ``REGION`` (``south``/``north``), ``G95`` of the pixel,
* dereddened LS magnitudes ``MAG_G, MAG_R, MAG_I, MAG_Z, MAG_W1, MAG_W2`` (NaN if not measured),
* ``PLX_SNR = parallax / parallax_error``, ``PM_SNR`` = total proper motion over its error,
* ``IS_STAR``: PLX_SNR > 3 or PM_SNR > 3 (significant astrometric motion), or, failing that,
  LS ``TYPE = PSF``; the catalogues keep every source so that other cuts can be made later,

and appends them to one FITS file per G bin of ``common.G_BINS``:
``$STARS_OUT_DIR/catalogues/stars_G<lo>_<hi>.fits``. Both regions overlap at Dec ~ 32 deg: a
source present in both keeps the north photometry where ``common.in_north`` (Dec > 32.375 and b > 0)
and the south one elsewhere.
"""

from __future__ import annotations

import argparse

import fitsio
import healpy as hp
import numpy as np
import numpy.lib.recfunctions as rfn

import common

SNR_STAR = 3.0


def bin_name(lo: float, hi: float) -> str:
    return f"stars_G{'min' if not np.isfinite(lo) else f'{lo:04.1f}'}_{hi:04.1f}.fits"


def augment(t: np.ndarray, region: str, g95: np.ndarray) -> np.ndarray:
    new = {}
    for b in common.LS_BANDS:
        f, mw = f"LS_FLUX_{b}", f"LS_MW_TRANSMISSION_{b}"
        new[f"MAG_{b}"] = (common.flux_to_mag(t[f], t[mw]) if f in t.dtype.names
                           else np.full(len(t), np.nan)).astype("f4")
    with np.errstate(divide="ignore", invalid="ignore"):
        plx = t["parallax"] / t["parallax_error"]
        pm = np.hypot(t["pmra"], t["pmdec"])
        pm_err = np.hypot(t["pmra"] * t["pmra_error"], t["pmdec"] * t["pmdec_error"]) / pm
        pm_snr = pm / pm_err
    plx, pm_snr = np.nan_to_num(plx), np.nan_to_num(pm_snr)
    psf = t["LS_MATCHED"] & (np.char.strip(t["LS_TYPE"].astype("U")) == "PSF")
    new["PLX_SNR"] = plx.astype("f4")
    new["PM_SNR"] = pm_snr.astype("f4")
    new["IS_STAR"] = (plx > SNR_STAR) | (pm_snr > SNR_STAR) | psf
    new["G95"] = g95.astype("f4")
    new["REGION"] = np.full(len(t), region, dtype="S5")
    return rfn.append_fields(t, list(new), list(new.values()), usemask=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g-max", type=float, default=common.G_BINS[-1][1])
    p.add_argument("--regions", nargs="+", default=["south", "north"])
    a = p.parse_args()

    gmap = hp.read_map(str(common.OUT_DIR / "completeness" / "G95_NSIDE_0064.fits"))
    g_glob = float(np.median(gmap[gmap != hp.UNSEEN]))
    outdir = common.OUT_DIR / "catalogues"
    outdir.mkdir(parents=True, exist_ok=True)
    paths = [outdir / bin_name(lo, hi) for lo, hi in common.G_BINS]
    for path in outdir.glob("stars_G*.fits"):  # rebuilt from scratch, old bins included
        path.unlink()
    handles = [fitsio.FITS(str(pth), "rw") for pth in paths]
    counts = np.zeros(len(paths), np.int64)

    try:
        for region in a.regions:
            for f in sorted((common.OUT_DIR / "matched" / region).glob("*_gaia.fits")):
                t = common.read_fits(f)
                north = common.in_north(t["dec"], t["b"])
                if {"north", "south"} <= set(a.regions):
                    t = t[north if region == "north" else ~north]
                pix = hp.ang2pix(64, t["ra"], t["dec"], lonlat=True)
                g95 = np.where(gmap[pix] == hp.UNSEEN, g_glob, gmap[pix])
                keep = (t["phot_g_mean_mag"] < np.minimum(g95, a.g_max)) & ~t["GAIA_CAPPED"]
                if not keep.any():
                    continue
                t = augment(t[keep], region, g95[keep])
                for k, (lo, hi) in enumerate(common.G_BINS):
                    sel = (t["phot_g_mean_mag"] >= lo) & (t["phot_g_mean_mag"] < hi)
                    if sel.any():
                        if counts[k] == 0:
                            handles[k].write(t[sel])
                        else:
                            handles[k][-1].append(t[sel])
                        counts[k] += sel.sum()
                print(f"{region}/{f.name}: {len(t)} sources kept", flush=True)
    finally:
        for h in handles:
            h.close()
    for pth, n in zip(paths, counts):
        print(f"{pth.name}: {n} rows, {pth.stat().st_size / 1e9 if pth.exists() else 0:.2f} GB")


if __name__ == "__main__":
    main()
