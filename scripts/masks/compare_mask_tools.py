#!/usr/bin/env python
"""Compare CircularMask with mangle (pymangle) and healsparse on two star masks.

Case 1: the SDSS bright-object mask of E. Rykoff in mangle format (pixelised, not balkanised),
read by pymangle and by CircularMask.from_mangle.
Case 2: the LS DR11 south test mask of fit_star_mask_radii.py, written to mangle format with
CircularMask.to_mangle, and realised as a healsparse map of circles.

For each tool: the veto of a set of points, the masked area and the run time.
healsparse is optional: without it, case 2 reports pymangle only.

Writes summary.json and fig_edge_disagreement.png in --out-dir.

    python scripts/masks/compare_mask_tools.py \
        --sdss-ply ~/data/SDSS/bright_object_mask_rykoff_pix.ply \
        --ls-dir ~/data/sys_mapping_masks/ls_dr11_south_test \
        --out-dir ~/data/sys_mapping_masks/tool_comparison
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time

import fitsio
import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymangle  # noqa: E402

from sys_mapping.masks import CircularMask, angular_separation  # noqa: E402

try:
    import healsparse
except ImportError:  # optional
    healsparse = None

STR_TO_DEG2 = (180.0 / np.pi) ** 2


def timed(fn, *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    return out, time.perf_counter() - t0


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def points_near(mask, n, rng, scale=1.5):
    """n points uniform in discs of scale x radius around random circles of the mask."""
    idx = rng.integers(0, len(mask), n)
    r = np.sqrt(rng.uniform(0, 1, n)) * scale * mask.radius_arcsec[idx] / 3600.0
    phi = rng.uniform(0, 2 * np.pi, n)
    dec = np.clip(mask.dec[idx] + r * np.sin(phi), -90, 90)
    ra = (mask.ra[idx] + r * np.cos(phi) / np.cos(np.deg2rad(mask.dec[idx]))) % 360.0
    return ra, dec


def edge_distance(mask, ra, dec):
    """Distance (arcsec) of each point to the edge of the nearest circle, negative inside."""
    from scipy.spatial import cKDTree

    from sys_mapping.masks import radec_to_xyz
    tree = cKDTree(radec_to_xyz(mask.ra, mask.dec))
    _, j = tree.query(radec_to_xyz(ra, dec), k=1)
    return angular_separation(ra, dec, mask.ra[j], mask.dec[j]) * 3600.0 - mask.radius_arcsec[j]


def healsparse_mask(mask, nside_sparse, nside_coverage=32):
    """Boolean healsparse map of the union of the circles."""
    circles = [healsparse.geom.Circle(ra=a, dec=d, radius=r / 3600.0, value=True)
               for a, d, r in zip(mask.ra, mask.dec, mask.radius_arcsec)]
    m = healsparse.HealSparseMap.make_empty(nside_coverage, nside_sparse, dtype=np.bool_)
    healsparse.geom.realize_geom(circles, m)
    return m


def case_sdss(ply, rng, n_points):
    out = {"file": ply}
    pm = pymangle.Mangle(ply)
    cm = CircularMask.from_mangle(ply)
    out["n_polygons"], out["n_circles"] = int(pm.npoly), len(cm)
    ra, dec = points_near(cm, n_points, rng)
    a, out["time_pymangle_s"] = timed(pm.contains, ra, dec)
    b, out["time_ours_s"] = timed(cm.veto, ra, dec)
    a = a.astype(bool)
    out["n_points"] = n_points
    out["masked_fraction_pymangle"] = float(a.mean())
    out["masked_fraction_ours"] = float(b.mean())
    out["n_disagree"] = int((a != b).sum())
    out["area_mangle_sum_deg2"] = float(pm.area)
    out["area_ours_union_deg2"] = float(cm.area(32768))
    out["area_caps_sum_deg2"] = float(np.sum(2 * np.pi * (1 - np.cos(np.deg2rad(cm.radius_arcsec / 3600))))
                                      * STR_TO_DEG2)
    return out, cm


def case_ls(ls_dir, work, rng, n_points, nsides):
    out = {"dir": ls_dir}
    cm = CircularMask.read(os.path.join(ls_dir, "star_mask.fits"))
    out["n_circles"] = len(cm)
    ply = os.path.join(work, "ls_dr11_star_mask.ply")
    _, out["time_write_ply_s"] = timed(cm.to_mangle, ply)
    pm, out["time_read_ply_s"] = timed(pymangle.Mangle, ply)
    gal = fitsio.read(os.path.join(ls_dir, "galaxies_veto.fits"), columns=["RA", "DEC", "STAR_MASK"])
    ran = fitsio.read(os.path.join(ls_dir, "randoms_veto.fits"), columns=["RA", "DEC", "STAR_MASK"])
    res = {}
    for name, d in (("galaxies", gal), ("randoms", ran)):
        r = {"n": len(d)}
        a, r["time_pymangle_s"] = timed(pm.contains, d["RA"], d["DEC"])
        b, r["time_ours_s"] = timed(cm.veto, d["RA"], d["DEC"])
        a = a.astype(bool)
        r["masked_fraction_pymangle"] = float(a.mean())
        r["masked_fraction_ours"] = float(b.mean())
        r["n_disagree_pymangle"] = int((a != b).sum())
        r["n_disagree_driver_column"] = int((b != d["STAR_MASK"].astype(bool)).sum())
        res[name] = r
    out["catalogues"] = res
    out["area_mangle_sum_deg2"] = float(pm.area)
    out["area_ours_union_deg2"], out["time_area_ours_s"] = timed(cm.area, 16384)
    frac, out["time_healpix_fraction_ours_s"] = timed(cm.healpix_fraction, 1024, 16384)

    ra, dec = points_near(cm, n_points, rng)
    ours = cm.veto(ra, dec)
    dist = edge_distance(cm, ra, dec)
    out["healsparse"] = {}
    hs_veto = {}
    if healsparse is None:
        out["healsparse"]["error"] = "healsparse not installed"
        return out, ra, dec, ours, dist, hs_veto
    for ns in nsides:
        h = {}
        m, h["time_realise_s"] = timed(healsparse_mask, cm, ns)
        h["peak_rss_gb"] = peak_rss_gb()
        v, h["time_veto_s"] = timed(m.get_values_pos, ra, dec, lonlat=True)
        v = v.astype(bool)
        h["pixel_arcsec"] = float(hp.nside2resol(ns, arcmin=True) * 60)
        h["area_deg2"] = float(m.n_valid * hp.nside2pixarea(ns, degrees=True))
        h["n_disagree"] = int((v != ours).sum())
        h["max_edge_distance_of_disagreement_arcsec"] = float(np.abs(dist[v != ours]).max()) if (v != ours).any() else 0.0
        cov = m.fracdet_map(1024)
        sel = cov.valid_pixels
        ours_cov = 1.0 - frac[hp.nest2ring(1024, sel)]
        h["max_abs_diff_masked_fraction_nside1024"] = float(np.abs(cov[sel] - ours_cov).max())
        out["healsparse"][str(ns)] = h
        hs_veto[ns] = v
    return out, ra, dec, ours, dist, hs_veto


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sdss-ply", default=os.path.expanduser("~/data/SDSS/bright_object_mask_rykoff_pix.ply"))
    ap.add_argument("--ls-dir", default=os.path.expanduser("~/data/sys_mapping_masks/ls_dr11_south_test"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/data/sys_mapping_masks/tool_comparison"))
    ap.add_argument("--n-points", type=int, default=1_000_000)
    ap.add_argument("--nside-sparse", type=int, nargs="+", default=[32768, 65536])
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    summary = {"versions": {"pymangle": pymangle.__version__ if hasattr(pymangle, "__version__") else "?",
                            "healsparse": getattr(healsparse, "__version__", None)}}
    summary["sdss_rykoff"], _ = case_sdss(args.sdss_ply, rng, args.n_points)
    summary["ls_dr11"], ra, dec, ours, dist, hs_veto = case_ls(args.ls_dir, args.out_dir, rng,
                                                              args.n_points, args.nside_sparse)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))

    if hs_veto:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        bins = np.linspace(-15, 15, 61)
        colours = ["#0072B2", "#E69F00", "#009E73"]
        for (ns, v), c in zip(hs_veto.items(), colours):
            ax.hist(dist[v != ours], bins=bins, histtype="step", color=c, lw=1.5,
                    label=f"healsparse N_side {ns} ({summary['ls_dr11']['healsparse'][str(ns)]['pixel_arcsec']:.1f}″ pixels)")
        ax.set_xlabel("distance to the circle edge [arcsec] (negative inside)")
        ax.set_ylabel("points where the veto differs")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "fig_edge_disagreement.png"), dpi=150)


if __name__ == "__main__":
    main()
