#!/usr/bin/env python
"""Bright-star catalogue for masking: every Gaia DR4 source with G < --g-max, all sky.

Reads the Gaia files ``$STARS_GAIA_DIR/hpx5_<pix>.fits`` directly, so it does not depend on the
Legacy Surveys footprint or on the completeness limit. For each epoch of --epochs it adds the
position propagated with the proper motion from the Gaia reference epoch (J2017.5), on the sphere
(``common.propagate_sphere``), and its error:

    RA_<epoch>, DEC_<epoch>   [deg]
    POS_ERR_<epoch>           [mas], sqrt(ra_error^2 + dec_error^2 + dt^2 (pmra_error^2 + pmdec_error^2)),

the correlations between position and proper motion being absent from the slim download.
``HAS_PM`` is False for the two-parameter solutions (no proper motion): their positions are those of
J2017.5 and their POS_ERR is the error at J2017.5 only. ``GAIA_CAPPED`` flags the Galactic-plane
files cut at 50 000 rows by the archive, where bright stars may be missing.

Writes ``$STARS_OUT_DIR/bright/gaia_dr4_bright_G<g_max>.fits``, sorted by G.

    python 08_bright_stars.py                          # G < 16, epochs 2016.0 and 2025.0
    python 08_bright_stars.py --epochs 2016.0 2020.0 2027.0
"""

from __future__ import annotations

import argparse

import fitsio
import numpy as np

import common

COLUMNS = ["source_id", "ref_epoch", "ra", "dec", "ra_error", "dec_error", "l", "b",
           "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
           "ruwe", "astrometric_params", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp"]


def epoch_tag(e: float) -> str:
    return f"{e:.1f}".replace(".", "p")


def add_epochs(t: np.ndarray, epochs) -> np.ndarray:
    dt = [(c, t.dtype[c]) for c in t.dtype.names] + [("HAS_PM", "?"), ("GAIA_CAPPED", "?")]
    for e in epochs:
        dt += [(f"RA_{epoch_tag(e)}", "f8"), (f"DEC_{epoch_tag(e)}", "f8"), (f"POS_ERR_{epoch_tag(e)}", "f4")]
    out = np.zeros(len(t), dt)
    for c in t.dtype.names:
        out[c] = t[c]
    has_pm = np.isfinite(t["pmra"]) & np.isfinite(t["pmdec"])
    out["HAS_PM"] = has_pm
    pos_var = np.nan_to_num(t["ra_error"].astype(float) ** 2 + t["dec_error"].astype(float) ** 2)
    pm_var = np.where(has_pm, np.nan_to_num(t["pmra_error"].astype(float) ** 2 + t["pmdec_error"].astype(float) ** 2), 0.0)
    for e in epochs:
        dt_yr = e - t["ref_epoch"].astype(float)
        ra, dec = common.propagate_sphere(t["ra"], t["dec"], t["pmra"], t["pmdec"], dt_yr)
        out[f"RA_{epoch_tag(e)}"] = ra
        out[f"DEC_{epoch_tag(e)}"] = dec
        out[f"POS_ERR_{epoch_tag(e)}"] = np.sqrt(pos_var + dt_yr ** 2 * pm_var)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g-max", type=float, default=16.0)
    p.add_argument("--epochs", nargs="+", type=float, default=[2016.0, 2025.0])
    p.add_argument("--pix", nargs=2, type=int, default=[0, 12 * common.NSIDE_PART ** 2], metavar=("FIRST", "STOP"))
    a = p.parse_args()

    parts, missing = [], []
    for pix in range(*a.pix):
        path = common.gaia_path(pix)
        if not path.exists():
            missing.append(pix)
            continue
        with fitsio.FITS(str(path)) as f:
            nrows = f[1].get_nrows()
            t = f[1].read(columns=COLUMNS)
        t = t[t["phot_g_mean_mag"] < a.g_max]
        if len(t):
            t = add_epochs(t, a.epochs)
            t["GAIA_CAPPED"] = nrows == common.GAIA_CAPPED_ROWS
            parts.append(t)
        if pix % 1000 == 0:
            print(f"pix {pix}: {sum(len(x) for x in parts)} sources so far", flush=True)
    t = np.concatenate(parts)
    t = t[np.argsort(t["phot_g_mean_mag"], kind="stable")]

    outdir = common.OUT_DIR / "bright"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"gaia_dr4_bright_G{a.g_max:04.1f}.fits"
    hdr = [{"name": "G_MAX", "value": a.g_max, "comment": "phot_g_mean_mag < G_MAX"},
           {"name": "EPOCH0", "value": common.GAIA_EPOCH, "comment": "Gaia reference epoch [yr]"},
           {"name": "EPOCHS", "value": " ".join(f"{e:.1f}" for e in a.epochs), "comment": "RA_/DEC_ epochs [yr]"},
           {"name": "NMISS", "value": len(missing), "comment": "Gaia pixel files missing"}]
    fitsio.write(str(out), t, header=hdr, clobber=True)
    print(f"{out}: {len(t)} sources, {t['HAS_PM'].mean():.4f} with proper motion, "
          f"{t['GAIA_CAPPED'].sum()} in capped files, {len(missing)} files missing", flush=True)


if __name__ == "__main__":
    main()
