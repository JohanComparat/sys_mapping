#!/usr/bin/env python
"""Compare the star masks measured on several galaxy samples (RED, BLUE, ALL) cell by cell.

Reads the summary.json written by fit_star_mask_by_colour.py in each directory.
It writes:
- cells.csv: one row per (G bin, star class), one radius column per sample;
- fig_cells.png: radius against G, one panel per star class, one line per sample.
It prints the masked area fraction of each sample.

    python scripts/masks/compare_colour_masks.py --dirs RED=out/red BLUE=out/blue ALL=out/all \\
        --out-dir out/compare
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.table import Table  # noqa: E402

SAMPLE_STYLE = {"RED": ("#D55E00", "o"), "BLUE": ("#0072B2", "s"), "ALL": ("0.3", "^")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", required=True, help="NAME=directory, one per sample")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    samples = dict(d.split("=", 1) for d in args.dirs)
    summaries = {k: json.load(open(os.path.join(v, "summary.json"))) for k, v in samples.items()}
    keys = []
    for s in summaries.values():
        for c in s["cells"]:
            k = (c["mag_lo"], c["mag_hi"], c["class"])
            if k not in keys:
                keys.append(k)
    t = Table(rows=keys, names=("mag_lo", "mag_hi", "class"))
    for name, s in summaries.items():
        cell = {(c["mag_lo"], c["mag_hi"], c["class"]): c for c in s["cells"]}
        t[f"R_{name}"] = [cell[k]["radius_arcsec"] if k in cell else np.nan for k in keys]
        t[f"n_src_{name}"] = [cell[k]["n_src"] if k in cell else 0 for k in keys]
        t[f"fallback_{name}"] = [cell[k]["from_fallback"] if k in cell else True for k in keys]
        print(f"{name:6s} masked fraction: galaxies {s['masked_fraction_galaxies']:.4f}, "
              f"randoms {s['masked_fraction_randoms']:.4f}, {s['n_circles']} circles")
    t.write(os.path.join(args.out_dir, "cells.csv"), overwrite=True)

    classes = list(dict.fromkeys(t["class"]))
    ncol = min(4, len(classes))
    nrow = int(np.ceil(len(classes) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.8 * nrow), squeeze=False,
                             sharey=True)
    for ax, c in zip(axes.flat, classes):
        sub = t[t["class"] == c]
        g = 0.5 * (np.asarray(sub["mag_lo"]) + np.asarray(sub["mag_hi"]))
        for name in summaries:
            col, mk = SAMPLE_STYLE.get(name, ("k", "o"))
            r = np.asarray(sub[f"R_{name}"], float)
            fb = np.asarray(sub[f"fallback_{name}"], bool)
            ax.plot(g, np.maximum(r, 1.0), color=col, lw=1, label=name)
            ax.plot(g[~fb], np.maximum(r[~fb], 1.0), mk, color=col, ms=4)
            ax.plot(g[fb], np.maximum(r[fb], 1.0), mk, mfc="none", color=col, ms=4)
        ax.set_yscale("log")
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("Gaia G")
    for ax in axes.flat[len(classes):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("extra radius [arcsec] (1 = none)")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig_cells.png"), dpi=130)


if __name__ == "__main__":
    main()
