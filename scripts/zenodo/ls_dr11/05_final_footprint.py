#!/usr/bin/env python
"""Final footprint and selection flag.

* randoms: LS11_bgsr21s_RAND.fits restricted by ls11rmag.masks (LMC 10 deg, SMC 5 deg, Gaia
  stellar density > 3000 deg^-2) -> $LS11_RUN/LS11_bgsr21s_final_RAND.fits (AREA = N / 2500) and
  footprint / systematics maps of that footprint under $LS11_RUN/final/;
* galaxies: SEL_FINAL = <selection> & masks.keep(RA, DEC) in the column store (default selection
  BGS+SVq+FMCext+SG, see ls11rmag.cuts), and MASK_KEEP = masks.keep(RA, DEC).
"""

import argparse
import logging

import fitsio
import numpy as np
from ls11samples import io
from ls11samples.maps import MapAccumulator

from ls11rmag import common, cuts, masks, table

log = logging.getLogger("ls11rmag.final")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", default="BGS+SVq+FMCext+SG")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = common.parent_config()
    src = common.RUN / "LS11_bgsr21s_RAND.fits"
    hdr = dict(fitsio.read_header(str(src), "RANDOMS"))
    rand = io.read_table(src)
    k = masks.keep(rand["RA"], rand["DEC"])
    rand = io.take(rand, k)
    dens = float(hdr["DENSITY"])
    area = len(rand["RA"]) / dens
    acc = MapAccumulator(cfg)
    acc.add(rand)
    out = {k_: v for k_, v in hdr.items() if k_ not in ("NRAND", "AREA") and not k_.startswith(("TTYPE", "TFORM", "NAXIS",
                                                                                                    "TFIELDS", "XTENSION", "BITPIX", "PCOUNT", "GCOUNT", "EXTNAME", "TDIM"))}
    out.update({"NRAND": len(rand["RA"]), "AREA": area, "AREA0": float(hdr["AREA"]), "LMC": f"{masks.LMC}",
                "SMC": f"{masks.SMC}", "NSTARMAX": masks.NSTAR_MAX, "SELECT": args.selection})
    io.write_table(common.RUN / "LS11_bgsr21s_final_RAND.fits", rand, header=out, extname="RANDOMS")
    written = acc.write(common.RUN / "final", dens, common.GAIA_MAPS)
    log.info("final randoms: %d, area %.2f deg2 (before masks %.2f); %d maps", len(rand["RA"]), area, hdr["AREA"], len(written))

    comp = {n[4:].lower(): np.asarray(v) for n, v in table.load([p.stem for p in table.STORE.glob("CUT_*.npy")]).items()}
    pos = table.load(["RA", "DEC"])
    mk = masks.keep(np.asarray(pos["RA"]), np.asarray(pos["DEC"]))
    sel = cuts.candidates(comp)[args.selection] & mk
    table.save({"MASK_KEEP": mk, "SEL_FINAL": sel})
    log.info("SEL_FINAL: %d galaxies (%.1f per deg2)", int(sel.sum()), sel.sum() / area)


if __name__ == "__main__":
    main()
