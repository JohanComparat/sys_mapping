#!/usr/bin/env python
"""Random subsample of the catalogues of 05_bin_catalogues.py, to study the colour distributions.

Keeps a fraction --frac of the sources at |b| > --b-min of every catalogue ``catalogues/stars_*.fits``
(the same random draw for a given --seed) and writes them in one file,
``$STARS_OUT_DIR/subsample/stars_sub_<frac>.fits``, with the column GBIN naming the catalogue.
At 1 per cent the file holds about 2 million sources, small enough to copy and plot elsewhere.

    python 07_subsample.py                 # 1 per cent, |b| > 20 deg
    python 07_subsample.py --frac 0.001
"""

from __future__ import annotations

import argparse

import fitsio
import numpy as np

import common

COLUMNS = ["SOURCE_ID", "ra", "dec", "l", "b", "parallax", "parallax_error", "pmra", "pmdec", "ruwe",
           "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp", "classprob_dsc_combmod_star",
           "LS_TYPE", "LS_MATCHED", "LS_MASKBITS", "LS_EBV",
           "MAG_G", "MAG_R", "MAG_I", "MAG_Z", "MAG_W1", "MAG_W2", "PLX_SNR", "PM_SNR", "IS_STAR", "G95", "REGION"]
CHUNK = 5_000_000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frac", type=float, default=0.01)
    p.add_argument("--b-min", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    outdir = common.OUT_DIR / "subsample"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"stars_sub_{a.frac:.3f}.fits"
    rng = np.random.default_rng(a.seed)
    parts = []
    for cat in sorted((common.OUT_DIR / "catalogues").glob("stars_*.fits")):
        gbin = cat.stem.removeprefix("stars_")
        kept = []
        with fitsio.FITS(str(cat)) as f:
            n = f[1].get_nrows()
            for i0 in range(0, n, CHUNK):
                t = f[1].read(columns=COLUMNS, rows=np.arange(i0, min(i0 + CHUNK, n)))
                sel = (np.abs(t["b"]) > a.b_min) & (rng.random(len(t)) < a.frac)
                kept.append(t[sel])
        t = np.concatenate(kept)
        gb = np.full(len(t), gbin, dtype="S12")
        parts.append((t, gb))
        print(f"{cat.name}: {len(t)} of {n} kept", flush=True)
    t = np.concatenate([x for x, _ in parts])
    gb = np.concatenate([g for _, g in parts])
    dt = t.dtype.descr + [("GBIN", "S12")]
    res = np.empty(len(t), dtype=dt)
    for name in t.dtype.names:
        res[name] = t[name]
    res["GBIN"] = gb
    fitsio.write(str(out), res, clobber=True,
                 header=[{"name": "FRAC", "value": a.frac, "comment": "fraction kept"},
                         {"name": "B_MIN", "value": a.b_min, "comment": "|b| > B_MIN [deg]"},
                         {"name": "SEED", "value": a.seed, "comment": "random seed"}])
    print(f"{out}: {len(res)} rows", flush=True)


if __name__ == "__main__":
    main()
