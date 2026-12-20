#!/usr/bin/env python
"""Star catalogues in bins of G and Gaia BP - RP, from the G catalogues of 05_bin_catalogues.py.

Splits every ``catalogues/stars_G<lo>_<hi>.fits`` in BP - RP (``common.COLOUR``):

* G >= 14: four bins, edges 0.7, 1.1 and 1.8 (white dwarfs and horizontal branch, F-G turn-off,
  K dwarfs, M dwarfs), ``common.COLOUR_EDGES_FAINT``;
* G < 14: two bins, edge 1.1, ``common.COLOUR_EDGES_BRIGHT``;
* sources without BP - RP go to a ``nan`` file, so that the colour files add up to the G file.

In the faint blue bin (G >= 20, BP - RP < 0.7) only the sources with PLX_SNR or PM_SNR above 3 are
kept (``common.FAINT_BLUE``): quasars, which pass IS_STAR on their point-source morphology, have
neither parallax nor proper motion.

Writes ``$STARS_OUT_DIR/catalogues_colour/stars_G<lo>_<hi>_BPRP<lo>_<hi>.fits`` (``min``/``max`` for
open edges) and ``..._BPRPnan.fits``.

    python 05b_colour_split.py
"""

from __future__ import annotations

import argparse
import re

import fitsio
import numpy as np

import common

CHUNK = 4_000_000


def edge(x: float, open_name: str) -> str:
    return open_name if not np.isfinite(x) else f"{x:.1f}"


def g_range(name: str) -> tuple[float, float]:
    m = re.match(r"stars_G(min|[\d.]+)_([\d.]+)$", name)
    if m is None:
        raise ValueError(name)
    return (-np.inf if m.group(1) == "min" else float(m.group(1))), float(m.group(2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args()
    outdir = common.OUT_DIR / "catalogues_colour"
    outdir.mkdir(parents=True, exist_ok=True)
    for old in outdir.glob("stars_*.fits"):
        old.unlink()
    fb = common.FAINT_BLUE

    for cat in sorted((common.OUT_DIR / "catalogues").glob("stars_G*.fits")):
        g_lo, _ = g_range(cat.stem)
        edges = common.COLOUR_EDGES_FAINT if g_lo >= common.G_COLOUR_SPLIT else common.COLOUR_EDGES_BRIGHT
        names = [f"BPRP{edge(lo, 'min')}_{edge(hi, 'max')}" for lo, hi in zip(edges[:-1], edges[1:])] + ["BPRPnan"]
        paths = [outdir / f"{cat.stem}_{n}.fits" for n in names]
        handles = [fitsio.FITS(str(pth), "rw") for pth in paths]
        counts = np.zeros(len(paths), np.int64)
        n_in, n_dropped = 0, 0
        try:
            with fitsio.FITS(str(cat)) as f:
                n = f[1].get_nrows()
                for i0 in range(0, n, CHUNK):
                    t = f[1].read(rows=np.arange(i0, min(i0 + CHUNK, n)))
                    n_in += len(t)
                    c = t[common.COLOUR].astype(float)
                    k = np.where(np.isfinite(c), np.digitize(c, edges[1:-1]), len(names) - 1)
                    if g_lo >= fb["g_min"]:
                        blue = np.isfinite(c) & (c < fb["colour_max"])
                        moving = (t["PLX_SNR"] > fb["snr_min"]) | (t["PM_SNR"] > fb["snr_min"])
                        drop = blue & ~moving
                        n_dropped += drop.sum()
                        k[drop] = -1
                    for j in range(len(names)):
                        sel = k == j
                        if not sel.any():
                            continue
                        if counts[j] == 0:
                            handles[j].write(t[sel])
                        else:
                            handles[j][-1].append(t[sel])
                        counts[j] += sel.sum()
        finally:
            for h in handles:
                h.close()
        for pth, cnt in zip(paths, counts):
            if cnt == 0:
                pth.unlink(missing_ok=True)
        summary = ", ".join(f"{nm} {cnt}" for nm, cnt in zip(names, counts))
        print(f"{cat.name}: {n_in} rows -> {summary}; {n_dropped} faint blue without motion dropped", flush=True)
        assert counts.sum() + n_dropped == n_in


if __name__ == "__main__":
    main()
