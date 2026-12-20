#!/usr/bin/env python
"""Masking radii around stars split in Gaia G and BP - RP, measured on one galaxy sample.

Reads a galaxy sample and its randoms as FITS tables (the ``<id>_DATA.fits`` and
``<id>_RAND.fits`` of sum_stat ``tier_ls11_samples.py``, or any table with RA and DEC), and a
Gaia star catalogue with positions at the epoch of the galaxies.
It uses the whole footprint of the randoms, with no box.
The stars are split in the colour bins of ``scripts/stars_gaia_dr4/05b_colour_split.py``.
In each bin of G, it measures the stacked galaxy density around the stars of each colour class.
It chooses the radius per class with the three criteria and fits R(G) per class.

A galaxy sample that is already masked (for example with the Legacy Surveys MASKBITS) gives the
contamination left beyond that mask: its randoms carry the same mask, so the profile is measured
outside it, and a zero radius means that no further masking is needed.

Outputs in --out-dir:
  profiles.fits        one HDU per G bin and colour class
  radii.csv            one row per G bin and class, one column per criterion
  relation.json        fitted R(G) per class, the criterion and the options
  star_mask.fits       RA, DEC, MAG, RADIUS_ARCSEC of every masked star
  data_veto.fits       STAR_MASK, row-aligned with the DATA file
  randoms_veto.fits    STAR_MASK, row-aligned with the RAND file
  summary.json         counts per class, masked fractions
  fig_profiles_by_colour.png, fig_radius_mag_by_colour.png

Example (one cell of the LS11 data vector, at CC):
  python scripts/masks/fit_star_mask_by_colour.py \\
      --data $TIER/samples/gal/LS11_RED_10.80_Mstar_11.75_0.20_z_0.30_N_1239630_DATA.fits \\
      --randoms $TIER/samples/gal/LS11_RED_10.80_Mstar_11.75_0.20_z_0.30_N_1239630_RAND.fits \\
      --stars $STARS_OUT_DIR/bright/gaia_dr4_bright_G16.0.fits \\
      --out-dir $MASKS_OUT_DIR/LS11_RED_10.80_0.20_0.30
"""

from __future__ import annotations

import argparse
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
from fit_star_mask_radii import write_profiles  # noqa: E402

from masks_import import masks  # noqa: E402

RADIUS_METHODS = masks.RADIUS_METHODS
CircularMask = masks.CircularMask
RadiusRelation = masks.RadiusRelation
choose_radii = masks.choose_radii
fit_radius_magnitude = masks.fit_radius_magnitude
radial_profiles_by_magnitude = masks.radial_profiles_by_magnitude

# Colour split of the star catalogues, copied from scripts/stars_gaia_dr4/common.py (branch
# stars-gaia-dr4), as applied by 05b_colour_split.py.
COLOUR = "bp_rp"
G_COLOUR_SPLIT = 14.0
COLOUR_EDGES_FAINT = [-np.inf, 0.7, 1.1, 1.8, np.inf]
COLOUR_EDGES_BRIGHT = [-np.inf, 1.1, np.inf]
FAINT_BLUE = {"g_min": 20.0, "colour_max": 0.7, "snr_min": 3.0}

# Okabe-Ito, one fixed colour per class, blue to red in BP - RP; bright classes (G < 14) dashed
CLASS_STYLE = {
    "BPRPmin_0.7": ("#0072B2", "-"), "BPRP0.7_1.1": ("#56B4E9", "-"),
    "BPRP1.1_1.8": ("#E69F00", "-"), "BPRP1.8_max": ("#D55E00", "-"),
    "BPRPmin_1.1": ("#009E73", "--"), "BPRP1.1_max": ("#CC79A7", "--"),
    "BPRPnan": ("0.55", ":"),
}


def style(cls):
    return CLASS_STYLE.get(cls, ("k", "-"))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def edge_name(x, open_name):
    return open_name if not np.isfinite(x) else f"{x:.1f}"


def colour_class(g, colour, plx_snr=None, pm_snr=None):
    """Class label of each star, as in 05b_colour_split.py; '' for a dropped faint blue source.

    The labels are those of the star catalogues: ``BPRP<lo>_<hi>`` with ``min``/``max`` for open
    edges, and ``BPRPnan`` without BP - RP.
    """
    g, colour = np.asarray(g, float), np.asarray(colour, float)
    out = np.full(len(g), "BPRPnan", dtype="<U16")
    for faint, edges in ((True, COLOUR_EDGES_FAINT), (False, COLOUR_EDGES_BRIGHT)):
        in_range = (g >= G_COLOUR_SPLIT) if faint else (g < G_COLOUR_SPLIT)
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = in_range & np.isfinite(colour) & (colour >= lo) & (colour < hi)
            out[sel] = f"BPRP{edge_name(lo, 'min')}_{edge_name(hi, 'max')}"
    if plx_snr is not None and pm_snr is not None:
        fb = FAINT_BLUE
        blue = (g >= fb["g_min"]) & np.isfinite(colour) & (colour < fb["colour_max"])
        moving = (np.asarray(plx_snr) > fb["snr_min"]) | (np.asarray(pm_snr) > fb["snr_min"])
        out[blue & ~moving] = ""
    return out


def astrometric_snr(d):
    """PLX_SNR and PM_SNR as in 05_bin_catalogues.py."""
    with np.errstate(divide="ignore", invalid="ignore"):
        plx = d["parallax"] / d["parallax_error"]
        pm = np.hypot(d["pmra"], d["pmdec"])
        pm_err = np.hypot(d["pmra"] * d["pmra_error"], d["pmdec"] * d["pmdec_error"]) / pm
        pm_snr = pm / pm_err
    return np.nan_to_num(plx), np.nan_to_num(pm_snr)


def read_table(path, cols, weight_col=None):
    names = fitsio.FITS(path)[1].get_colnames()
    use = list(cols) + ([weight_col] if weight_col and weight_col in names else [])
    d = fitsio.read(path, columns=use)
    w = d[weight_col].astype(float) if weight_col and weight_col in names else None
    return d["RA"].astype(float), d["DEC"].astype(float), w


def footprint_pixels(ra, dec, pad_deg, nside=64):
    """NESTED pixels at nside holding randoms, grown by pad_deg."""
    pix = np.unique(hp.ang2pix(nside, ra, dec, lonlat=True, nest=True))
    vec = np.array(hp.pix2vec(nside, pix, nest=True)).T
    grow = pad_deg + np.rad2deg(hp.max_pixrad(nside))
    out = [pix]
    for v in vec:
        out.append(hp.query_disc(nside, v, np.deg2rad(grow), inclusive=True, nest=True))
    return np.unique(np.concatenate(out))


def read_stars(path, epoch, mag_col, mag_max, pix, nside=64):
    names = fitsio.FITS(path)[1].get_colnames()
    cols = [f"RA_{epoch}", f"DEC_{epoch}", mag_col, COLOUR]
    extra = [c for c in ("parallax", "parallax_error", "pmra", "pmra_error", "pmdec",
                         "pmdec_error") if c in names]
    f = fitsio.FITS(path)
    n = f[1].get_nrows()
    keep = np.zeros(hp.nside2npix(nside), bool)
    keep[pix] = True
    out = []
    for i in range(0, n, 5_000_000):
        d = f[1].read(columns=cols + extra, rows=np.arange(i, min(i + 5_000_000, n)))
        p = hp.ang2pix(nside, d[cols[0]], d[cols[1]], lonlat=True, nest=True)
        out.append(d[keep[p] & np.isfinite(d[mag_col]) & (d[mag_col] < mag_max)])
    d = np.concatenate(out)
    snr = astrometric_snr(d) if len(extra) == 6 else (None, None)
    cls = colour_class(d[mag_col], d[COLOUR], *snr)
    ok = cls != ""
    return (d[cols[0]][ok].astype(float), d[cols[1]][ok].astype(float),
            d[mag_col][ok].astype(float), cls[ok])


def _usable(t, method, min_src):
    r = np.asarray(t[f"R_{method}"], float)
    return r, np.isfinite(r) & (r > 0) & (np.asarray(t["n_src"]) >= min_src)


def fit_independent(radii, method, min_src, min_bins, form, r_max, label):
    """One fit_radius_magnitude per class, for the classes with min_bins usable radii."""
    relations, info = {}, {}
    for c in dict.fromkeys(radii["class"]):
        t = radii[radii["class"] == c]
        r, ok = _usable(t, method, min_src)
        if ok.sum() < min_bins:
            info[c] = {"fit": None, "n_bins_with_radius": int(ok.sum())}
            continue
        err = np.asarray(t[f"R_{method}_err"], float)[ok]
        err = err if np.all(np.isfinite(err) & (err > 0)) else None
        rel = fit_radius_magnitude(np.asarray(t["mag_med"])[ok], r[ok], err, form=form,
                                   r_max=r_max)
        rel.reference = f"fit_star_mask_by_colour.py, {label}, class {c}"
        relations[c] = rel
        info[c] = {"fit": rel.to_dict(), "n_bins_with_radius": int(ok.sum())}
    return relations, info


def fit_shared_slope(radii, method, min_src, r_max, label):
    """Fit log10 R = a_class + b G to the usable radii of all classes at once.

    The weights are (R ln10 / sigma_R)^2 where the jackknife error is finite, and the median
    of those weights elsewhere.
    A class with no usable radius gets no relation, hence no circles.
    """
    r, ok = _usable(radii, method, min_src)
    classes = [c for c in dict.fromkeys(radii["class"]) if np.any(ok & (radii["class"] == c))]
    info = {c: {"fit": None, "n_bins_with_radius": 0} for c in dict.fromkeys(radii["class"])}
    if not classes or ok.sum() < len(classes) + 1:
        return {}, info, None
    g = np.asarray(radii["mag_med"], float)[ok]
    y = np.log10(r[ok])
    lab = np.asarray(radii["class"])[ok]
    X = np.column_stack([g] + [(lab == c).astype(float) for c in classes])
    err = np.asarray(radii[f"R_{method}_err"], float)[ok]
    w = (r[ok] * np.log(10) / err) ** 2
    good = np.isfinite(w) & (w > 0)
    w = np.where(good, w, np.median(w[good]) if good.any() else 1.0)
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - len(beta), 1)
    cov = np.linalg.pinv((X * w[:, None]).T @ X) * max(np.sum(w * resid ** 2) / dof, 1.0)
    b = float(beta[0])
    relations = {}
    for j, c in enumerate(classes, start=1):
        rel = RadiusRelation("loglinear", {"a": float(beta[j]), "b": b},
                             cov=cov[np.ix_([j, 0], [j, 0])], r_max=r_max,
                             reference=f"fit_star_mask_by_colour.py, {label}, class {c}, "
                                       "slope shared by the classes")
        relations[c] = rel
        info[c] = {"fit": rel.to_dict(), "n_bins_with_radius": int(np.sum(lab == c))}
    shared = {"b": b, "b_err": float(np.sqrt(cov[0, 0])), "rms_log10": float(np.sqrt(np.mean(resid ** 2))),
              "n_bins": int(len(y))}
    return relations, info, shared


def binned_radius(radii, method, min_src, smag, scls, mag_edges):
    """Radius of each star: that of its (G bin, class) cell under the criterion ``method``.

    A cell with fewer than ``min_src`` stars, or with an undefined radius, takes the largest
    radius of the other classes in the same G bin.
    Returns the radii (arcsec) and the table of cells as a list of dicts.
    """
    radius = np.zeros(len(smag))
    cells = []
    edges = np.asarray(mag_edges, float)
    for lo, hi in zip(edges[:-1], edges[1:]):
        t = radii[(radii["mag_lo"] == lo) & (radii["mag_hi"] == hi)]
        r, ok = _usable(t, method, min_src)
        r_good = np.where(np.isfinite(r) & (np.asarray(t["n_src"]) >= min_src), r, np.nan)
        fallback = float(np.nanmax(r_good)) if np.isfinite(r_good).any() else 0.0
        for row, rr, good in zip(t, r_good, np.isfinite(r_good)):
            value = float(rr) if good else fallback
            sel = (smag >= lo) & (smag < hi) & (scls == row["class"])
            radius[sel] = value
            cells.append({"mag_lo": float(lo), "mag_hi": float(hi), "class": str(row["class"]),
                          "n_src": int(row["n_src"]), "radius_arcsec": value,
                          "from_fallback": bool(not good)})
    return radius, cells


def plot_profiles(path, profiles, radii, method, title):
    bins = sorted({(p.mag_lo, p.mag_hi) for p in profiles})
    ncol = min(3, len(bins))
    nrow = int(np.ceil(len(bins) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False,
                             sharex=True)
    for ax, (lo, hi) in zip(axes.flat, bins):
        for p, row in zip(profiles, radii):
            if (p.mag_lo, p.mag_hi) != (lo, hi):
                continue
            ok = np.isfinite(p.delta)
            c, ls = style(p.meta["class"])
            eb = ax.errorbar(p.r_mid[ok], p.delta[ok], p.sigma[ok], color=c, lw=1, capsize=0,
                             label=f"{p.meta['class']} ({p.n_src})")
            eb[-1][0].set_linestyle(ls)
            eb[0].set_linestyle(ls)
            r = row[f"R_{method}"]
            if np.isfinite(r) and r > 0:
                ax.axvline(r, color=c, ls="--", lw=0.8)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.axhspan(-0.1, 0.1, color="0.92", lw=0)
        ax.set_xscale("log")
        ax.set_ylim(-1.05, 1.0)
        ax.set_title(f"{lo:g} ≤ G < {hi:g}", fontsize=9)
        ax.legend(fontsize=6, frameon=False)
    for ax in axes.flat[len(bins):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("separation [arcsec]")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\delta(r)$")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_radius_mag(path, radii, relations, method, title):
    classes = list(dict.fromkeys(radii["class"]))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    g = np.linspace(4, 16, 100)
    for c in classes:
        col, ls = style(c)
        t = radii[radii["class"] == c]
        ax.errorbar(t["mag_med"], t[f"R_{method}"], t[f"R_{method}_err"], fmt="o", ms=4,
                    color=col, label=c)
        if c in relations:
            ax.plot(g, relations[c](g), color=col, lw=1.2, ls=ls)
    ax.set_yscale("log")
    ax.set_xlabel("Gaia G")
    ax.set_ylabel(f"radius, {method} [arcsec]")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--randoms", required=True)
    ap.add_argument("--weight-col", default="WEIGHT_SYS",
                    help="galaxy weight column, used when present")
    ap.add_argument("--random-fraction", type=float, default=1.0,
                    help="keep this fraction of the randoms, to bound memory")
    ap.add_argument("--stars", default=os.path.expanduser(
        "~/data/GAIA/DR4/gaia_dr4_bright_G16.0.fits"))
    ap.add_argument("--epoch", default="LSDR11")
    ap.add_argument("--mag-col", default="phot_g_mean_mag")
    ap.add_argument("--mag-edges", nargs="+", type=float,
                    default=[4, 8, 10, 11, 12, 13, 14, 14.5, 15, 15.5, 16],
                    help="G bin edges; half magnitudes at G >= 14, where the four colour "
                         "classes split the stars")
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
    ap.add_argument("--fit-method", default="threshold_significant",
                    help="criterion whose radii are fitted and used in the iteration")
    ap.add_argument("--mask-from", choices=["bins", "fit"], default="bins",
                    help="bins: each star takes the radius of its (G bin, class) cell, zero "
                         "where no annulus violates; fit: the fitted relation of its class")
    ap.add_argument("--fit-classes", choices=["shared-slope", "independent"],
                    default="shared-slope",
                    help="shared-slope: log10 R = a_class + b G, one slope for all classes; "
                         "independent: one fit_radius_magnitude per class")
    ap.add_argument("--fit-form", choices=["loglinear", "broken", "nodes"], default="loglinear",
                    help="form of the independent fits")
    ap.add_argument("--min-src", type=int, default=100,
                    help="bins with fewer stars are reported, but left out of the fit and of "
                         "the bright-to-faint exclusion")
    ap.add_argument("--min-bins-fit", type=int, default=3,
                    help="classes with fewer finite non-zero radii get no fit and no circles")
    ap.add_argument("--label", default=None, help="title of the figures")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    if G_COLOUR_SPLIT not in args.mag_edges:
        ap.error(f"--mag-edges must contain G = {G_COLOUR_SPLIT:g}, where the colour bins change")

    out = os.path.expanduser(args.out_dir)
    os.makedirs(out, exist_ok=True)
    label = args.label or os.path.basename(args.data).replace("_DATA.fits", "")

    log("galaxies and randoms")
    gra, gdec, gw = read_table(os.path.expanduser(args.data), ["RA", "DEC"], args.weight_col)
    rra, rdec, _ = read_table(os.path.expanduser(args.randoms), ["RA", "DEC"])
    n_ran_file = len(rra)
    if args.random_fraction < 1:
        keep = np.random.default_rng(0).uniform(size=len(rra)) < args.random_fraction
        rra, rdec = rra[keep], rdec[keep]
    log(f"  {len(gra)} galaxies, {len(rra)} randoms (of {n_ran_file})"
        f"{', weighted by ' + args.weight_col if gw is not None else ''}")

    log("stars")
    pix = footprint_pixels(rra, rdec, args.r_max / 3600.0)
    sra, sdec, smag, scls = read_stars(os.path.expanduser(args.stars), args.epoch,
                                       args.mag_col, max(args.mag_edges), pix)
    counts = {c: int((scls == c).sum()) for c in dict.fromkeys(scls)}
    log(f"  {len(sra)} stars near the footprint: {counts}")

    edges = np.geomspace(args.r_min, args.r_max, args.nbins_r + 1)
    method_kwargs = {"threshold": {"eps": args.eps},
                     "asymmetric": {"eps_over": args.eps_over, "eps_under": args.eps_under},
                     "significance": {"nsigma": args.nsigma},
                     "threshold_significant": {"eps": args.eps, "nsigma": args.nsigma}}
    log("profiles")
    profiles = radial_profiles_by_magnitude(
        sra, sdec, smag, gra, gdec, rra, rdec, edges, mag_edges=args.mag_edges,
        gal_w=gw, n_patches=args.patches, iterative=True,
        iterative_method=args.fit_method, iterative_kwargs=method_kwargs[args.fit_method],
        normalisation=args.normalisation, src_class=scls, iterative_min_src=args.min_src)
    radii = choose_radii(profiles, args.methods, method_kwargs)
    radii.write(os.path.join(out, "radii.csv"), overwrite=True)
    write_profiles(os.path.join(out, "profiles.fits"), profiles)
    radii.pprint(max_lines=-1, max_width=200)

    rel_json = {"fit_method": args.fit_method, "fit_classes": args.fit_classes,
                "options": vars(args)}
    if args.fit_classes == "shared-slope":
        relations, rel_json["classes"], rel_json["shared"] = fit_shared_slope(
            radii, args.fit_method, args.min_src, args.r_max, label)
    else:
        relations, rel_json["classes"] = fit_independent(
            radii, args.fit_method, args.min_src, args.min_bins_fit, args.fit_form,
            args.r_max, label)
    for c, rel in relations.items():
        log(f"  {c}: {rel.params}")
    with open(os.path.join(out, "relation.json"), "w") as fh:
        json.dump(rel_json, fh, indent=1, default=str)

    summary = {"label": label, "n_galaxies": int(len(gra)), "n_randoms": int(len(rra)),
               "n_stars": counts, "mask_from": args.mask_from,
               "classes_fitted": list(relations)}
    meta = {"epoch": args.epoch, "stars": args.stars, "sample": label,
            "criterion": args.fit_method, "mask_from": args.mask_from}
    if args.mask_from == "bins":
        radius, cells = binned_radius(radii, args.fit_method, args.min_src, smag, scls,
                                      args.mag_edges)
        meta["cells"] = cells
        summary["cells"] = cells
        sel = radius > 0
        mask = CircularMask(sra[sel], sdec[sel], radius[sel], smag[sel], meta)
    elif relations:
        mask = CircularMask.from_catalogue(sra, sdec, smag, relations,
                                           mag_max=max(args.mag_edges), src_class=scls,
                                           meta=meta)
    else:
        mask = CircularMask(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), meta)
    mask.write(os.path.join(out, "star_mask.fits"), overwrite=True)
    log("veto")
    gv, rv = mask.veto(gra, gdec), mask.veto(rra, rdec)
    Table({"STAR_MASK": gv}).write(os.path.join(out, "data_veto.fits"), overwrite=True)
    rv_file = rv if args.random_fraction >= 1 else mask.veto(
        *read_table(os.path.expanduser(args.randoms), ["RA", "DEC"])[:2])
    Table({"STAR_MASK": rv_file}).write(os.path.join(out, "randoms_veto.fits"), overwrite=True)
    summary.update({"n_circles": len(mask),
                    "masked_fraction_galaxies": float(gv.mean()),
                    "masked_fraction_randoms": float(rv.mean())})
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    log(json.dumps(summary))

    plot_profiles(os.path.join(out, "fig_profiles_by_colour.png"), profiles, list(radii),
                  args.fit_method, label)
    plot_radius_mag(os.path.join(out, "fig_radius_mag_by_colour.png"), radii, relations,
                    args.fit_method, label)
    log("done")


if __name__ == "__main__":
    main()
