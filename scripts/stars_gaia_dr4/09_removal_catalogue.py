#!/usr/bin/env python
"""Gaia DR4 catalogue to remove stars from object catalogues by cross-match, in one file per HEALPix pixel.

Keeps every Gaia source with G < --g-max (21.5) at |b| > --b-min (20 deg), with no completeness cut:
any Gaia source is worth matching, whatever the completeness at its magnitude. Each source carries
the positions of 08_bright_stars.py at the epochs of the catalogues to cross-match (``RA_<NAME>``,
``DEC_<NAME>``, ``POS_ERR_<NAME>``; LS DR11 2016.0, Euclid DR1 2024.75, DP2 Object 2025.9,
DP2 IsolatedStarStellarMotions 2024.9 by default), and

* ``PLX_SNR = parallax / parallax_error`` and ``PM_SNR`` = total proper motion over its error;
* ``STAR_SECURE``: PLX_SNR > --snr or PM_SNR > --snr (5 by default), i.e. a measured motion that
  galaxies and quasars do not have. Gaia also holds compact galaxies and quasars, mostly at G > 18:
  matching every source removes them too. ``classprob_dsc_combmod_star`` gives Gaia's own class.

The files are the HEALPix pixels at --nside-files (8: 768 pixels of 53.7 deg^2, NESTED, equatorial,
pixel of the J2017.5 position):
``$STARS_OUT_DIR/removal/G<g_max>_B<b_min>/gaia_dr4_nside<n>_<pix>.fits``, plus ``index.fits``
(pixel, centre, number of rows). The file of a source at (ra, dec):
``hp.ang2pix(8, ra, dec, nest=True, lonlat=True)``; a match within r of a pixel border also needs
the neighbouring files (``hp.get_all_neighbours(8, pix, nest=True)``), as a star can move across
a border between J2017.5 and the epoch of the catalogue.

Gaia DR4 source_id equals the Gaia DR3 one for 97 per cent of the stars (measured on the DR11
sweeps, REF_CAT G3); the others need the archive table ``gaiadr4.dr3_neighbourhood``.

    python 09_removal_catalogue.py
    python 09_removal_catalogue.py --pix 0 6144     # half of the level-5 pixels (for a job array)
"""

from __future__ import annotations

import argparse
import importlib

import fitsio
import healpy as hp
import numpy as np

import common

bright = importlib.import_module("08_bright_stars")
COLUMNS = bright.COLUMNS + ["classprob_dsc_combmod_star"]


def add_flags(t: np.ndarray, snr: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        plx = np.nan_to_num(t["parallax"] / t["parallax_error"])
        pm = np.hypot(t["pmra"], t["pmdec"])
        pm_err = np.hypot(t["pmra"] * t["pmra_error"], t["pmdec"] * t["pmdec_error"]) / pm
        pm_snr = np.nan_to_num(pm / pm_err)
    dt = t.dtype.descr + [("PLX_SNR", "f4"), ("PM_SNR", "f4"), ("STAR_SECURE", "?")]
    out = np.zeros(len(t), dt)
    for c in t.dtype.names:
        out[c] = t[c]
    out["PLX_SNR"], out["PM_SNR"] = plx, pm_snr
    out["STAR_SECURE"] = (plx > snr) | (pm_snr > snr)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g-max", type=float, default=common.G_MAX_DOWNLOAD)
    p.add_argument("--b-min", type=float, default=20.0)
    p.add_argument("--nside-files", type=int, default=8)
    p.add_argument("--snr", type=float, default=5.0, help="STAR_SECURE threshold on PLX_SNR or PM_SNR")
    p.add_argument("--epochs", nargs="+", default=bright.DEFAULT_EPOCHS, metavar="NAME=EPOCH")
    p.add_argument("--pix", nargs=2, type=int, default=[0, 12 * common.NSIDE_PART ** 2], metavar=("FIRST", "STOP"),
                   help="level-5 pixel range; rounded to whole file pixels")
    a = p.parse_args()
    epochs = bright.parse_epochs(a.epochs)
    shift = 2 * (common.HPX_LEVEL - int(np.log2(a.nside_files)))  # level-5 -> file pixel
    n_sub = 1 << shift
    first = (a.pix[0] >> shift) << shift
    stop = min(-(-a.pix[1] >> shift) << shift, 12 * common.NSIDE_PART ** 2)

    outdir = common.OUT_DIR / "removal" / f"G{a.g_max:04.1f}_B{a.b_min:02.0f}"
    outdir.mkdir(parents=True, exist_ok=True)
    hdr = [{"name": "G_MAX", "value": a.g_max, "comment": "phot_g_mean_mag < G_MAX"},
           {"name": "B_MIN", "value": a.b_min, "comment": "|b| > B_MIN [deg]"},
           {"name": "NSIDE_F", "value": a.nside_files, "comment": "file pixel: N_side, NESTED, J2017.5 position"},
           {"name": "SNR_SEC", "value": a.snr, "comment": "STAR_SECURE: PLX_SNR or PM_SNR above"},
           {"name": "EPOCH0", "value": common.GAIA_EPOCH, "comment": "Gaia reference epoch [yr]"},
           *[{"name": f"EPOCH{i}", "value": f"{k}={e}", "comment": f"epoch of RA_{k}, DEC_{k} [yr]"}
             for i, (k, e) in enumerate(epochs.items(), 1)]]
    total = 0
    for fpix in range(first >> shift, stop >> shift):
        parts, capped = [], 0
        for pix in range(fpix * n_sub, (fpix + 1) * n_sub):
            path = common.gaia_path(pix)
            if not path.exists():
                continue
            with fitsio.FITS(str(path)) as f:
                nrows = f[1].get_nrows()
                t = f[1].read(columns=COLUMNS)
            t = t[(t["phot_g_mean_mag"] < a.g_max) & (np.abs(t["b"]) > a.b_min)]
            if len(t):
                t = add_flags(bright.add_epochs(t, epochs), a.snr)
                t["GAIA_CAPPED"] = nrows == common.GAIA_CAPPED_ROWS
                capped += t["GAIA_CAPPED"].sum()
                parts.append(t)
        out = outdir / f"gaia_dr4_nside{a.nside_files:03d}_{fpix:04d}.fits"
        if not parts:
            out.unlink(missing_ok=True)
            continue
        t = np.concatenate(parts)
        fitsio.write(str(out), t, header=hdr + [{"name": "HPX_PIX", "value": fpix, "comment": "file pixel"}],
                     clobber=True)
        total += len(t)
        print(f"{out.name}: {len(t)} sources, {t['STAR_SECURE'].mean():.3f} secure, {capped} capped", flush=True)

    # index of every file present (rewritten by each run, so that partial runs add up)
    files = sorted(outdir.glob(f"gaia_dr4_nside{a.nside_files:03d}_*.fits"))
    pix = np.array([int(f.stem.rsplit("_", 1)[1]) for f in files], int)
    ra, dec = hp.pix2ang(a.nside_files, pix, nest=True, lonlat=True)
    idx = np.zeros(len(files), [("HPX_PIX", "i4"), ("RA_C", "f8"), ("DEC_C", "f8"), ("NROWS", "i8"), ("FILE", "S40")])
    idx["HPX_PIX"], idx["RA_C"], idx["DEC_C"] = pix, ra, dec
    idx["NROWS"] = [fitsio.FITS(str(f))[1].get_nrows() for f in files]
    idx["FILE"] = [f.name for f in files]
    fitsio.write(str(outdir / "index.fits"), idx, header=hdr, clobber=True)
    print(f"{total} sources written in this run; {len(files)} files, {idx['NROWS'].sum()} sources in {outdir}", flush=True)


if __name__ == "__main__":
    main()
