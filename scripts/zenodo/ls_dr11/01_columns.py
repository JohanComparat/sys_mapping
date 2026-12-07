#!/usr/bin/env python
"""Column store of the summary table (one .npy per column) and the derived columns.

Derived columns (float32 unless stated):
  MAG_<B>          dereddened AB magnitude, B in G R I Z W1 W2 (NaN for flux <= 0)
  SNR_<B>          FLUX * sqrt(FLUX_IVAR)
  MAG_FIB_R, MAG_FIBTOT_R   dereddened fibre / fibre-total r magnitudes
  GALDEPTH_MAG_<B> 5-sigma galaxy depth (B in G R I Z), PSFDEPTH_MAG_W1
  EXT_REX          (DCHISQ_REX - DCHISQ_PSF) / DCHISQ_PSF: > 0 when the round exponential fits better
  PLX_SNR, PM_SNR  Gaia parallax and proper-motion significance (0 without astrometry)
  HAS_ZSPEC        (bool) 0.001 < Z_SPEC < 6
  PIX256           (int32) HEALPix RING pixel, nside 256
"""

import argparse
import time
from pathlib import Path

import healpy as hp
import numpy as np
from ls11samples.photometry import depth_mag, mag

from ls11rmag import common, table

BANDS = ["G", "R", "I", "Z", "W1", "W2"]


def derived(t):
    out = {}
    for b in BANDS:
        out[f"MAG_{b}"] = mag(t[f"FLUX_{b}"], t[f"MW_TRANSMISSION_{b}"]).astype(np.float32)
        out[f"SNR_{b}"] = (np.asarray(t[f"FLUX_{b}"], np.float64)
                          * np.sqrt(np.clip(t[f"FLUX_IVAR_{b}"], 0, None))).astype(np.float32)
    out["MAG_FIB_R"] = mag(t["FIBERFLUX_R"], t["MW_TRANSMISSION_R"]).astype(np.float32)
    out["MAG_FIBTOT_R"] = mag(t["FIBERTOTFLUX_R"], t["MW_TRANSMISSION_R"]).astype(np.float32)
    for b in "GRIZ":
        out[f"GALDEPTH_MAG_{b}"] = depth_mag(t[f"GALDEPTH_{b}"]).astype(np.float32)
    out["PSFDEPTH_MAG_W1"] = depth_mag(t["PSFDEPTH_W1"]).astype(np.float32)
    dc = np.asarray(t["DCHISQ"], np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["EXT_REX"] = np.where(dc[:, 0] > 0, (dc[:, 1] - dc[:, 0]) / dc[:, 0], np.nan).astype(np.float32)
    out["PLX_SNR"] = (np.asarray(t["PARALLAX"], np.float64)
                      * np.sqrt(np.clip(t["PARALLAX_IVAR"], 0, None))).astype(np.float32)
    out["PM_SNR"] = np.sqrt(np.asarray(t["PMRA"], np.float64) ** 2 * np.clip(t["PMRA_IVAR"], 0, None)
                            + np.asarray(t["PMDEC"], np.float64) ** 2 * np.clip(t["PMDEC_IVAR"], 0, None)
                            ).astype(np.float32)
    z = np.asarray(t["Z_SPEC"])
    out["HAS_ZSPEC"] = (z > 0.001) & (z < 6)
    out["PIX256"] = hp.ang2pix(256, t["RA"], t["DEC"], lonlat=True).astype(np.int32)
    return out


INPUTS = ([f"{p}_{b}" for p in ("FLUX", "FLUX_IVAR", "MW_TRANSMISSION") for b in BANDS]
          + ["FIBERFLUX_R", "FIBERTOTFLUX_R", "PSFDEPTH_W1", "DCHISQ", "PARALLAX", "PARALLAX_IVAR",
             "PMRA", "PMRA_IVAR", "PMDEC", "PMDEC_IVAR", "Z_SPEC", "RA", "DEC"]
          + [f"GALDEPTH_{b}" for b in "GRIZ"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-convert", action="store_true")
    ap.add_argument("--chunk", type=int, default=10_000_000)
    ap.add_argument("--summary", type=Path, default=common.SUMMARY)
    ap.add_argument("--store", type=Path, default=table.STORE)
    args = ap.parse_args()
    if not args.skip_convert:
        table.convert(args.summary, args.store)
    n = table.meta(args.store)["nrows"]
    t_in = table.load(INPUTS, args.store)
    parts = {}
    t0 = time.time()
    for start in range(0, n, args.chunk):
        sl = slice(start, min(n, start + args.chunk))
        d = derived({k: np.asarray(v[sl]) for k, v in t_in.items()})
        for k, v in d.items():
            if k not in parts:
                parts[k] = np.lib.format.open_memmap(args.store / f"{k}.npy", mode="w+", dtype=v.dtype, shape=(n,))
            parts[k][sl] = v
        print(f"derived {sl.stop}/{n} ({time.time() - t0:.0f}s)", flush=True)
    for v in parts.values():
        v.flush()


if __name__ == "__main__":
    main()
