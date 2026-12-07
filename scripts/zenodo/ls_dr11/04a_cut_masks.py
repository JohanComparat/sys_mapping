#!/usr/bin/env python
"""Elementary cut masks and truth labels, computed chunk by chunk and stored in the column store
as boolean columns CUT_<name> (see ls11rmag.cuts.components) and SPEC_GAL, SPEC_QSO, SPEC_ANY."""

import argparse
import time
from pathlib import Path

import numpy as np

from ls11rmag import cuts, table

INPUTS = list(dict.fromkeys(cuts.COLUMNS_BGS + ["MAG_G", "MAG_R", "MAG_Z", "MAG_W1", "MAG_W2", "MAG_FIB_R", "PLX_SNR", "PM_SNR",
                                                 "SURVEY", "Z_SPEC"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", type=Path, default=table.STORE)
    ap.add_argument("--chunk", type=int, default=5_000_000)
    args = ap.parse_args()
    n = table.meta(args.store)["nrows"]
    src = table.load(INPUTS, args.store)
    out = {}
    t0 = time.time()
    for start in range(0, n, args.chunk):
        sl = slice(start, min(n, start + args.chunk))
        t = {k: np.asarray(v[sl]) for k, v in src.items()}
        res = {f"CUT_{k.upper()}": v for k, v in cuts.components(t).items()}
        res["SPEC_ANY"] = cuts.spectra(t)
        res["SPEC_GAL"] = cuts.spec_galaxy(t)
        res["SPEC_QSO"] = cuts.spec_qso(t)
        for k, v in res.items():
            if k not in out:
                out[k] = np.lib.format.open_memmap(args.store / f"{k}.npy", mode="w+", dtype=bool, shape=(n,))
            out[k][sl] = v
        print(f"{sl.stop}/{n} ({time.time() - t0:.0f}s)", flush=True)
    for v in out.values():
        v.flush()
    print("written:", sorted(out))


if __name__ == "__main__":
    main()
