#!/usr/bin/env python
"""Measure masking radii around stars from a galaxy catalogue and build the mask.

Reads a star catalogue (default: the Gaia DR4 G < 16 catalogue with positions at
the epoch of the Legacy Surveys DR11 sweeps), galaxies and randoms over one sky
box, measures the stacked galaxy density profile around the stars in bins of G,
chooses a radius per bin with three criteria, fits R(G), and writes the mask.

Outputs in --out-dir:
  profiles.fits          one HDU per G bin (annuli, DD, DR, delta, sigma)
  radii.csv              one row per G bin, one column per criterion
  relation.json          fitted R(G), the criterion it was fitted on, options
  star_mask.fits         RA, DEC, MAG, RADIUS_ARCSEC of every masked star
  galaxies_veto.fits     RA, DEC, MASKBITS, STAR_MASK of the galaxies
  randoms_veto.fits      RA, DEC, MASKBITS, STAR_MASK of the randoms
  mask_fraction_NSIDE_<n>.fits   unmasked fraction per pixel (RING, C)
  summary.json           areas and masked fractions, ours and Legacy Surveys
  fig_profiles.png, fig_radius_mag.png, fig_area.png, fig_profiles_masked.png

Example (the three local DR11 south sweeps):
  python scripts/masks/fit_star_mask_radii.py \
      --galaxies ~/data/legacysurvey/dr11/south/sweep/11.0/sweep-*.fits \
      --randoms ~/data/legacysurvey/dr11/south/randoms/randoms-south-1-0.fits \
      --out-dir ~/data/sys_mapping_masks/ls_dr11_south_test
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import fitsio
import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.table import Table  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from masks_import import masks  # noqa: E402

REFERENCE_RELATIONS = masks.REFERENCE_RELATIONS
RADIUS_METHODS = masks.RADIUS_METHODS
CircularMask = masks.CircularMask
choose_radii = masks.choose_radii
fit_radius_magnitude = masks.fit_radius_magnitude
radial_profiles_by_magnitude = masks.radial_profiles_by_magnitude

# Okabe-Ito, one colour per criterion
METHOD_STYLE = {
    "threshold": dict(color="#0072B2", marker="o"),
    "asymmetric": dict(color="#E69F00", marker="s"),
    "significance": dict(color="#009E73", marker="^"),
}
REF_STYLE = {
    "legacypipe_medium": dict(color="0.2", ls="-"),
    "legacypipe_bright": dict(color="0.2", ls=":"),
    "hsc_arcturus": dict(color="0.5", ls="--"),
    "eboss_gaia": dict(color="0.5", ls="-."),
    "desi_lrg_south": dict(color="0.65", ls="-"),
}
LS_MEDIUM, LS_BRIGHT = 1 << 11, 1 << 1


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def in_box(ra, dec, box, pad_deg=0.0):
    ra0, ra1, de0, de1 = box
    cosd = np.cos(np.deg2rad(np.clip(np.abs(dec), 0, 89)))
    return ((ra >= ra0 - pad_deg / cosd) & (ra < ra1 + pad_deg / cosd)
            & (dec >= de0 - pad_deg) & (dec < de1 + pad_deg))


def read_galaxies(paths, r_max_mag):
    """Legacy Surveys sweep objects that are not point sources, no MASKBITS cut."""
    cols = ["TYPE", "RA", "DEC", "FLUX_R", "MW_TRANSMISSION_R",
            "NOBS_G", "NOBS_R", "NOBS_Z", "MASKBITS"]
    out = []
    for p in paths:
        d = fitsio.read(p, columns=cols)
        typ = np.char.strip(d["TYPE"].astype(str))
        with np.errstate(divide="ignore", invalid="ignore"):
            rmag = 22.5 - 2.5 * np.log10(d["FLUX_R"] / d["MW_TRANSMISSION_R"])
        sel = ((typ != "PSF") & (typ != "DUP") & (rmag < r_max_mag)
               & (d["NOBS_G"] > 0) & (d["NOBS_R"] > 0) & (d["NOBS_Z"] > 0))
        out.append(d[["RA", "DEC", "MASKBITS"]][sel])
        log(f"  {os.path.basename(p)}: {sel.sum()} of {len(d)}")
    return np.concatenate(out)


def read_randoms(paths, box):
    cols = ["RA", "DEC", "NOBS_G", "NOBS_R", "NOBS_Z", "MASKBITS"]
    out = []
    for p in paths:
        f = fitsio.FITS(p)
        n = f[1].get_nrows()
        step = 5_000_000
        for i in range(0, n, step):
            d = f[1].read(columns=cols, rows=np.arange(i, min(i + step, n)))
            sel = (in_box(d["RA"], d["DEC"], box) & (d["NOBS_G"] > 0)
                   & (d["NOBS_R"] > 0) & (d["NOBS_Z"] > 0))
            out.append(d[["RA", "DEC", "MASKBITS"]][sel])
        log(f"  {os.path.basename(p)}: {sum(len(o) for o in out)} in box")
    return np.concatenate(out)


def read_stars(path, epoch, mag_col, box, pad_deg, mag_max):
    cols = [f"RA_{epoch}", f"DEC_{epoch}", mag_col, "GAIA_CAPPED"]
    f = fitsio.FITS(path)
    n = f[1].get_nrows()
    out = []
    step = 5_000_000
    for i in range(0, n, step):
        d = f[1].read(columns=cols, rows=np.arange(i, min(i + step, n)))
        sel = (in_box(d[cols[0]], d[cols[1]], box, pad_deg)
               & np.isfinite(d[mag_col]) & (d[mag_col] < mag_max))
        out.append(d[sel])
    d = np.concatenate(out)
    log(f"  {len(d)} stars with {mag_col} < {mag_max} in the padded box, "
        f"{int(d['GAIA_CAPPED'].sum())} from capped Gaia files")
    return (d[cols[0]].astype(float), d[cols[1]].astype(float),
            d[mag_col].astype(float))


def write_profiles(path, profiles):
    hdus = fitsio.FITS(path, "rw", clobber=True)
    for p in profiles:
        t = np.zeros(len(p.r_mid), dtype=[("R_LO", "f8"), ("R_HI", "f8"),
                                          ("R_MID", "f8"), ("DD", "f8"),
                                          ("DR", "f8"), ("DELTA", "f8"),
                                          ("SIGMA", "f8")])
        t["R_LO"], t["R_HI"], t["R_MID"] = p.edges[:-1], p.edges[1:], p.r_mid
        t["DD"], t["DR"], t["DELTA"], t["SIGMA"] = p.dd, p.dr, p.delta, p.sigma
        hdr = {"MAG_LO": p.mag_lo, "MAG_HI": p.mag_hi, "MAG_MED": p.mag_med,
               "N_SRC": p.n_src, "N_GAL": p.n_gal, "N_RAN": p.n_ran,
               "R_EXCL": p.meta.get("exclusion_radius", -1.0)}
        name = f"G{p.mag_lo:g}_{p.mag_hi:g}"
        if "class" in p.meta:
            hdr["CLASS"] = p.meta["class"]
            name += f"_{p.meta['class']}"
        hdus.write(t, header=hdr, extname=name)
    hdus.close()


def plot_profiles(path, profiles, radii, methods, args, title, treecorr=None):
    n = len(profiles)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow),
                             sharex=True, squeeze=False)
    for ax, p, row in zip(axes.flat, profiles, radii):
        ok = np.isfinite(p.delta)
        ax.fill_between(p.r_mid[ok], (p.delta - p.sigma)[ok],
                        (p.delta + p.sigma)[ok], color="0.8", lw=0)
        ax.plot(p.r_mid[ok], p.delta[ok], color="k", lw=1.5)
        if treecorr is not None and p.mag_lo in treecorr:
            th, w = treecorr[p.mag_lo]
            ax.plot(th, w, color="0.45", ls="--", lw=1, label="TreeCorr $w_{gs}$")
        ax.axhline(0, color="0.5", lw=0.6)
        for e in (args.eps, -args.eps):
            ax.axhline(e, color="0.6", lw=0.6, ls=":")
        if row is not None:
            for m in methods:
                r = row[f"R_{m}"]
                if np.isfinite(r) and r > 0:
                    ax.axvline(r, lw=1.2, label=m, **{"color": METHOD_STYLE[m]["color"]})
        ax.set_xscale("log")
        ax.set_title(f"{p.mag_lo:g} ≤ G < {p.mag_hi:g}  ({p.n_src} stars)",
                     fontsize=9)
        lim = np.nanmax(np.abs(p.delta[ok])) if ok.any() else 1
        ax.set_ylim(-min(1.05, max(0.25, lim * 1.1)), max(0.25, min(lim * 1.1, 20)))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("separation from star [arcsec]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\delta(r)$")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_radius_mag(path, radii, methods, relation, fit_method, title):
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    g = np.linspace(4, 16.5, 200)
    for name, rel in REFERENCE_RELATIONS.items():
        ax.plot(g, rel(g), lw=1, label=name, **REF_STYLE[name])
    for k, m in enumerate(methods):
        x = np.asarray(radii["mag_med"]) + (k - 1) * 0.08
        r = np.asarray(radii[f"R_{m}"], float)
        e = np.asarray(radii[f"R_{m}_err"], float)
        ok = np.isfinite(r) & (r > 0)
        ax.errorbar(x[ok], r[ok], yerr=np.where(np.isfinite(e[ok]), e[ok], 0),
                    ls="none", ms=6, label=f"{m} (this data)", **METHOD_STYLE[m])
        zero = np.isfinite(r) & (r == 0)
        if zero.any():
            ax.plot(x[zero], np.full(zero.sum(), 1.2), ls="none", mfc="none",
                    ms=6, **METHOD_STYLE[m])
    ax.plot(g, relation(g), color=METHOD_STYLE[fit_method]["color"], lw=2.2,
            label=f"fit ({relation.form}, on {fit_method})")
    ax.set_yscale("log")
    ax.set_ylim(1, 2000)
    ax.set_xlabel("Gaia G")
    ax.set_ylabel("masking radius [arcsec]")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_area(path, curves, box_area, title):
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    for (label, grid, area), style in zip(curves, ({"color": "#0072B2"},
                                                   {"color": "0.2", "ls": "--"})):
        ax.plot(grid, 100 * area / box_area, lw=2, label=label, **style)
    ax.set_xlabel(r"faintest masked star, $G_{\rm max}$")
    ax.set_ylabel("area masked [% of the box]")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stars", default=os.path.expanduser(
        "~/data/GAIA/DR4/gaia_dr4_bright_G16.0.fits"))
    ap.add_argument("--epoch", default="LSDR11",
                    help="suffix of the RA_/DEC_ columns of the star catalogue")
    ap.add_argument("--mag-col", default="phot_g_mean_mag")
    ap.add_argument("--galaxies", nargs="+", required=True)
    ap.add_argument("--randoms", nargs="+", required=True)
    ap.add_argument("--r-mag-max", type=float, default=23.0,
                    help="galaxies with dereddened r below this")
    ap.add_argument("--box", nargs=4, type=float, default=None,
                    metavar=("RA0", "RA1", "DEC0", "DEC1"),
                    help="sky box in degrees (default: extent of the galaxies)")
    ap.add_argument("--mag-edges", nargs="+", type=float,
                    default=[4, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    ap.add_argument("--r-min", type=float, default=2.0, help="arcsec")
    ap.add_argument("--r-max", type=float, default=1800.0, help="arcsec")
    ap.add_argument("--nbins-r", type=int, default=25)
    ap.add_argument("--patches", type=int, default=50)
    ap.add_argument("--methods", nargs="+", default=list(RADIUS_METHODS))
    ap.add_argument("--eps", type=float, default=0.10)
    ap.add_argument("--eps-over", type=float, default=0.05)
    ap.add_argument("--eps-under", type=float, default=0.15)
    ap.add_argument("--nsigma", type=float, default=3.0)
    ap.add_argument("--normalisation", choices=["global", "outer"], default="global")
    ap.add_argument("--no-iterative", action="store_true",
                    help="do not remove the masks of brighter bins")
    ap.add_argument("--fit-method", default="threshold")
    ap.add_argument("--fit-form", choices=["loglinear", "broken", "nodes"],
                    default="loglinear")
    ap.add_argument("--r-floor", type=float, default=0.0,
                    help="minimum radius of the final mask, arcsec")
    ap.add_argument("--nside", type=int, default=1024)
    ap.add_argument("--nside-sub", type=int, default=16384)
    ap.add_argument("--check-treecorr", action="store_true")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    out = os.path.expanduser(args.out_dir)
    os.makedirs(out, exist_ok=True)
    gal_paths = sorted(p for g in args.galaxies for p in glob.glob(os.path.expanduser(g)))
    ran_paths = sorted(p for g in args.randoms for p in glob.glob(os.path.expanduser(g)))

    log("galaxies")
    gal = read_galaxies(gal_paths, args.r_mag_max)
    box = args.box or [float(np.floor(gal["RA"].min())), float(np.ceil(gal["RA"].max())),
                       float(np.floor(gal["DEC"].min())), float(np.ceil(gal["DEC"].max()))]
    gal = gal[in_box(gal["RA"], gal["DEC"], box)]
    log(f"box {box}: {len(gal)} galaxies")
    log("randoms")
    ran = read_randoms(ran_paths, box)
    s0, s1 = np.sin(np.deg2rad(box[2:]))
    box_area = (box[1] - box[0]) * np.rad2deg(s1 - s0)
    log(f"{len(ran)} randoms, {len(gal) / box_area:.0f} galaxies per deg², "
        f"{len(ran) / box_area:.0f} randoms per deg²")
    log("stars")
    pad = args.r_max / 3600.0
    sra, sdec, smag = read_stars(os.path.expanduser(args.stars), args.epoch,
                                 args.mag_col, box, pad, max(args.mag_edges))

    edges = np.geomspace(args.r_min, args.r_max, args.nbins_r + 1)
    method_kwargs = {"threshold": {"eps": args.eps},
                     "asymmetric": {"eps_over": args.eps_over,
                                    "eps_under": args.eps_under},
                     "significance": {"nsigma": args.nsigma}}
    log("profiles")
    profiles = radial_profiles_by_magnitude(
        sra, sdec, smag, gal["RA"], gal["DEC"], ran["RA"], ran["DEC"], edges,
        mag_edges=args.mag_edges, n_patches=args.patches,
        iterative=not args.no_iterative, iterative_method=args.fit_method,
        iterative_kwargs=method_kwargs[args.fit_method],
        normalisation=args.normalisation)
    radii = choose_radii(profiles, args.methods, method_kwargs)
    radii.write(os.path.join(out, "radii.csv"), overwrite=True)
    write_profiles(os.path.join(out, "profiles.fits"), profiles)
    print(radii)

    r = np.asarray(radii[f"R_{args.fit_method}"], float)
    relation = fit_radius_magnitude(
        np.asarray(radii["mag_med"]), r, form=args.fit_form,
        r_min=args.r_floor, r_max=args.r_max)
    relation.reference = (f"fitted by fit_star_mask_radii.py on R_{args.fit_method}, "
                          f"box {box}")
    rel_dict = relation.to_dict()
    rel_dict.update({"fit_method": args.fit_method, "options": vars(args)})
    with open(os.path.join(out, "relation.json"), "w") as fh:
        json.dump(rel_dict, fh, indent=1)
    log(f"relation {relation.params}")

    mask = CircularMask.from_catalogue(
        sra, sdec, smag, relation, mag_max=max(args.mag_edges),
        meta={"epoch": args.epoch, "stars": args.stars, "mag_col": args.mag_col})
    mask.write(os.path.join(out, "star_mask.fits"), overwrite=True)
    ls_mask = CircularMask.from_catalogue(
        sra, sdec, smag, REFERENCE_RELATIONS["legacypipe_medium"],
        mag_max=max(args.mag_edges))

    log("veto")
    gv, rv = mask.veto(gal["RA"], gal["DEC"]), mask.veto(ran["RA"], ran["DEC"])
    for name, d, v in (("galaxies", gal, gv), ("randoms", ran, rv)):
        t = Table({"RA": d["RA"], "DEC": d["DEC"], "MASKBITS": d["MASKBITS"],
                   "STAR_MASK": v})
        t.write(os.path.join(out, f"{name}_veto.fits"), overwrite=True)

    log("HEALPix fraction")
    ran_pix = hp.ang2pix(args.nside, ran["RA"], ran["DEC"], lonlat=True)
    footprint = np.zeros(hp.nside2npix(args.nside), bool)
    footprint[ran_pix] = True
    frac = mask.healpix_fraction(args.nside, args.nside_sub, footprint)
    hp.write_map(os.path.join(out, f"mask_fraction_NSIDE_{args.nside:04d}.fits"),
                 frac, coord="C", overwrite=True, dtype=np.float32)

    log("areas")
    grid = np.arange(min(args.mag_edges), max(args.mag_edges) + 0.25, 0.25)
    # stars inside the box only, so that the area is a fraction of the box
    inside = in_box(mask.ra, mask.dec, box)
    curves = [("this fit", grid,
               mask.subset(inside).area_vs_mag_max(grid, args.nside_sub)),
              ("Legacy Surveys MEDIUM", grid,
               ls_mask.subset(in_box(ls_mask.ra, ls_mask.dec, box))
               .area_vs_mag_max(grid, args.nside_sub))]
    summary = {
        "box": box, "box_area_deg2": box_area,
        "n_galaxies": int(len(gal)), "n_randoms": int(len(ran)),
        "n_stars": int(inside.sum()),
        "masked_fraction_randoms": float(rv.mean()),
        "masked_fraction_galaxies": float(gv.mean()),
        "ls_medium_fraction_randoms": float(np.mean(ran["MASKBITS"] & LS_MEDIUM > 0)),
        "ls_bright_fraction_randoms": float(np.mean(ran["MASKBITS"] & LS_BRIGHT > 0)),
        "ls_medium_fraction_galaxies": float(np.mean(gal["MASKBITS"] & LS_MEDIUM > 0)),
        "galaxy_excess_in_mask": float(gv.mean() / rv.mean() - 1) if rv.any() else None,
        "relation": relation.to_dict(),
    }
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    log(json.dumps({k: v for k, v in summary.items() if k != "relation"}))

    treecorr = None
    if args.check_treecorr:
        from sys_mapping import measure_cross_two_point_function
        log("TreeCorr cross-check")
        treecorr, dr, rr = {}, None, None
        for p in profiles:
            sel = (smag >= p.mag_lo) & (smag < p.mag_hi)
            if sel.sum() < 2:
                continue
            th, w, _, dr, rr = measure_cross_two_point_function(
                gal["RA"], gal["DEC"], sra[sel], sdec[sel], ran["RA"], ran["DEC"],
                min_sep=args.r_min, max_sep=args.r_max, nbins=args.nbins_r,
                sep_units="arcsec", dr=dr, rr=rr)
            treecorr[p.mag_lo] = (th, w)

    title = (f"LS galaxies r < {args.r_mag_max:g}, box {box}, "
             f"{len(gal) / box_area:.0f} deg$^{{-2}}$")
    plot_profiles(os.path.join(out, "fig_profiles.png"), profiles,
                  list(radii), args.methods, args, title, treecorr)
    plot_radius_mag(os.path.join(out, "fig_radius_mag.png"), radii, args.methods,
                    relation, args.fit_method, title)
    plot_area(os.path.join(out, "fig_area.png"), curves, box_area, title)

    log("profiles after masking")
    after = radial_profiles_by_magnitude(
        sra, sdec, smag, gal["RA"][~gv], gal["DEC"][~gv], ran["RA"][~rv],
        ran["DEC"][~rv], edges, mag_edges=args.mag_edges, n_patches=args.patches,
        normalisation=args.normalisation)
    plot_profiles(os.path.join(out, "fig_profiles_masked.png"), after,
                  [None] * len(after), [], args, "after masking: " + title)
    log("done")


if __name__ == "__main__":
    main()
