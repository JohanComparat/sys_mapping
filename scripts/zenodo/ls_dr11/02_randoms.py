#!/usr/bin/env python
"""Footprint randoms of the summary table and the HEALPix footprint / systematics maps.

A DR11 random is kept when it lies in a bgsr21 sweep box, passes the bgsr21 footprint
(``ls11samples.selection.footprint_mask``: NOBS, GALDEPTH, MASKBITS 0,1,11,12,13, E(B-V) < 0.1,
south) and the summary region cuts (Dec >= -85, |b| >= 20, E(B-V) <= 0.15). The kept randoms keep
their depth / PSF / NOBS columns so that any later mask can be applied to them exactly as to the
galaxies. AREA = N_kept / DENSITY.

Outputs in $LS11_RUN (default ~/data/legacysurvey/dr11/south/bgsr21s/):
  LS11_bgsr21s_RAND.fits
  footprint/LS11_FRACAREA_NSIDE_<nside>.fits, systematics/<nside>/LS11_<Q>_NSIDE_<nside>.fits
  (+ Gaia nstar_faint), as written by ls11samples.maps.MapAccumulator.
"""

import argparse
import logging
import time

import numpy as np
from ls11samples import io, randoms, selection
from ls11samples.config import config_hash
from ls11samples.maps import MapAccumulator

from ls11rmag import common

log = logging.getLogger("ls11rmag.randoms")
KEEP = (["RA", "DEC", "EBV", "MASKBITS", "WISEMASK_W1", "PSFDEPTH_W1"]
        + [f"{p}_{b}" for p in ("NOBS", "GALDEPTH", "PSFDEPTH", "PSFSIZE") for b in "GRIZ"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunk", type=int, default=5_000_000)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = common.parent_config()
    out = common.RUN / "LS11_bgsr21s_RAND.fits"
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists (use --overwrite)")
    sweeps = common.sweep_names()
    boxes = randoms.BoxSet([io.sweep_box(s) for s in sweeps])
    acc = MapAccumulator(cfg)
    fcols = selection.footprint_columns(cfg)
    cols = list(dict.fromkeys([*fcols, *KEEP, *acc.columns()]))
    parts, density, counts = [], 0.0, dict(read=0, box=0, footprint=0, region=0)
    for path in common.RANDOM_FILES:
        t0 = time.time()
        density += randoms.file_density(path, cfg)
        for start, t in io.iter_rows(path, cols, args.chunk):
            inb = boxes.contains(t["RA"], t["DEC"])
            fp = inb.copy()
            fp[inb] = selection.footprint_mask(io.take(t, inb), cfg)
            ok = fp & common.region_mask(t["RA"], t["DEC"], t["EBV"])
            counts["read"] += len(inb)
            counts["box"] += int(inb.sum())
            counts["footprint"] += int(fp.sum())
            counts["region"] += int(ok.sum())
            sub = io.take(t, ok)
            acc.add(sub)
            parts.append({k: sub[k] for k in KEEP})
            log.info("%s rows %d-%d: kept %d", path.name, start, start + len(inb), int(ok.sum()))
        log.info("%s done in %.0fs", path.name, time.time() - t0)
    rand = io.concat(parts)
    rand["RA"], rand["DEC"] = rand["RA"].astype(np.float64), rand["DEC"].astype(np.float64)
    rand["GLAT"] = common.galactic_b(rand["RA"], rand["DEC"]).astype(np.float32)
    area = counts["region"] / density
    hdr = {"DENSITY": density, "NRAND": counts["region"], "AREA": area, "BOXAREA": boxes.area,
           "NREAD": counts["read"], "NINBOX": counts["box"], "NFOOTPR": counts["footprint"],
           "NSWEEPS": len(sweeps), "SWPHASH": randoms.sweeps_hash([f"{s}.fits" for s in sweeps]),
           "FPHASH": config_hash(cfg, "footprint"), "PARENT": "bgsr21",
           "MASKREJ": ",".join(selection.maskbits_reject(cfg)),
           "DEC_MIN": common.DEC_MIN, "ABSB_MIN": common.ABS_B_MIN, "EBV_MAX": common.EBV_MAX}
    for i, f in enumerate(common.RANDOM_FILES):
        hdr[f"RFILE{i}"] = f.name
    io.write_table(out, rand, header=hdr, extname="RANDOMS")
    log.info("%s: %d randoms, area %.2f deg2 (footprint before region cuts %.2f deg2)",
             out, counts["region"], area, counts["footprint"] / density)
    written = acc.write(common.RUN, density, common.GAIA_MAPS)
    log.info("%d maps written under %s", len(written), common.RUN)


if __name__ == "__main__":
    main()
