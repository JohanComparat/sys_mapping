#!/usr/bin/env python
"""Two more systematics templates at nside 64 on the final footprint, and a 17-template set for sys_mapping.

* LS11_NOIBAND_FRAC: fraction of the final-selection galaxies (SEL_FINAL & MASK_KEEP) whose BEST_Z is the
  photo-z without the i band (Z_SOURCE = 3); traces where the i-band imaging is missing.
* LS11_PSF_DENS: surface density [deg^-2] of the point sources (TYPE = PSF) at 20 < r <= 21 inside the final
  footprint (MASK_KEEP), area from the final randoms (2500 deg^-2); traces the faint stellar population.
Pixels outside the footprint of the existing templates are UNSEEN. Writes $LS11_RUN/final/systematics_plus/0064/
(the 15 existing maps linked, the two new ones written) and reports/figures/audit/map_extra_templates.png.
"""

import fitsio
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np

from ls11rmag import common, plotstyle, table

NSIDE = 64
SRC = common.RUN / "final" / "systematics" / "0064"
DST = common.RUN / "final" / "systematics_plus" / "0064"
RAND_DENS = 2500.0


def to64(pix256_ring):
    nest = hp.ring2nest(256, pix256_ring) // 16
    return hp.nest2ring(NSIDE, nest)


def main():
    plotstyle.setup()
    DST.mkdir(parents=True, exist_ok=True)
    seen = hp.read_map(str(SRC / "LS11_EBV_NSIDE_0064.fits")) != hp.UNSEEN
    t = table.load(["PIX256", "SEL_FINAL", "MASK_KEEP", "Z_SOURCE", "TYPE", "MAG_R"])
    keep = np.asarray(t["MASK_KEEP"])
    pix = to64(np.asarray(t["PIX256"]))
    npix = hp.nside2npix(NSIDE)

    sel = np.asarray(t["SEL_FINAL"]) & keep
    n_all = np.bincount(pix[sel], minlength=npix).astype(float)
    n_noi = np.bincount(pix[sel & (np.asarray(t["Z_SOURCE"]) == 3)], minlength=npix).astype(float)
    frac = np.full(npix, hp.UNSEEN)
    ok = seen & (n_all > 0)
    frac[ok] = n_noi[ok] / n_all[ok]

    rd = fitsio.read(str(common.RUN / "LS11_bgsr21s_final_RAND.fits"), columns=["RA", "DEC"], ext="RANDOMS")
    n_r = np.bincount(hp.ang2pix(NSIDE, rd["RA"], rd["DEC"], lonlat=True), minlength=npix).astype(float)
    ty = np.char.strip(np.asarray(t["TYPE"]).astype("U3"))
    r = np.asarray(t["MAG_R"])
    psf = keep & (ty == "PSF") & (r > 20) & (r <= 21)
    n_psf = np.bincount(pix[psf], minlength=npix).astype(float)
    dens = np.full(npix, hp.UNSEEN)
    ok2 = seen & (n_r > 0)
    dens[ok2] = n_psf[ok2] / (n_r[ok2] / RAND_DENS)

    for f in sorted(SRC.glob("*.fits")):
        link = DST / f.name
        if not link.exists():
            link.symlink_to(f)
    hp.write_map(str(DST / "LS11_NOIBAND_FRAC_NSIDE_0064.fits"), frac, overwrite=True, column_names=["NOIBAND_FRAC"],
                 dtype=np.float64)
    hp.write_map(str(DST / "LS11_PSF_DENS_NSIDE_0064.fits"), dens, overwrite=True, column_names=["PSF_DENS"],
                 dtype=np.float64)

    fig = plt.figure(figsize=(11, 3.8))
    hp.mollview(np.where(frac == hp.UNSEEN, hp.UNSEEN, frac), fig=fig.number, sub=(1, 2, 1), min=0, max=0.3,
                title="no-i-band photo-z fraction (final selection)", cmap="seq_blue", unit="fraction")
    hp.mollview(np.where(dens == hp.UNSEEN, hp.UNSEEN, dens), fig=fig.number, sub=(1, 2, 2), min=0,
                max=float(np.percentile(dens[ok2], 99)), title="PSF objects, 20 < r ≤ 21 [deg⁻²]", cmap="seq_blue",
                unit="deg⁻²")
    plotstyle.save(fig, common.REPO / "reports" / "figures" / "audit" / "map_extra_templates.png")
    print(f"footprint pixels {int(seen.sum())}; no-i fraction: median {np.median(frac[ok]):.4f}, "
          f"p99 {np.percentile(frac[ok], 99):.3f}; PSF density: median {np.median(dens[ok2]):.1f}, "
          f"p99 {np.percentile(dens[ok2], 99):.1f} deg^-2; templates in {DST} ({len(list(DST.glob('*.fits')))})")


if __name__ == "__main__":
    main()
