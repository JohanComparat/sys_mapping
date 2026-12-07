#!/usr/bin/env python
"""Compact summary table of the LS DR11 south bgsr21 selection, one row per kept object.

Inputs, per sweep, under <root>/sweep/:
  11.0-bgsr21/<sweep>-bgsr21.fits       LS_ID_DR11, SWEEP_ROW, BEST_Z, BEST_Z_ERR, Z_SOURCE, STAR_FLAG
  11.0-lephare/<sweep>-lephare.fits     SWEEP_ROW, LOGMSTAR, LOGMSTAR_ERR, MABS_R, MABS_R_ERR
  11.0-kcorrect/<sweep>-kcorrect.fits   same columns
  11.0/<sweep>.fits                     sweep, read at SWEEP_ROW
  11.0-photo-z/<sweep>-pz.fits          photo-z, row-matched to the sweep, read at SWEEP_ROW

Cuts added to bgsr21 (13 < r <= 21 dereddened, NOBS/GALDEPTH grz, MASKBITS 0,1,11,12,13,
FITBITS 1,6,10,11,12,13, E(B-V) < 0.1, DESI south):
  Dec >= -85, |b| >= 20, E(B-V) <= 0.15, TYPE != DUP,
  Gaia star exclusion: GAIA_PHOT_G_MEAN_MAG > 0 and G - r_raw <= 0.6 (r_raw not dereddened).
PSF sources are kept and no colour cut is applied.

  python make_summary_bgsr21.py part  --root R --out D --task I --ntask N [--sweeps s1,s2]
  python make_summary_bgsr21.py merge --root R --out D --ntask N

``part`` processes the sweeps I, I+N, I+2N, ... of the sorted bgsr21 list (or the --sweeps given)
into <out>/part_<I:03d>.fits (HDUs SUMMARY, CUTFLOW); ``merge`` concatenates the N parts into
<out>/LS11_bgsr21_summary.fits (HDUs SUMMARY, CUTFLOW, SWEEPS).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import fitsio
import numpy as np

VER = "11.0"
TAG = "bgsr21"
CODES = {"lephare": "LPH", "kcorrect": "KC"}
DEC_MIN = -85.0
ABS_B_MIN = 20.0
EBV_MAX = 0.15
GAIA_CUT = 0.6
OUT_NAME = "LS11_bgsr21_summary.fits"

PRODUCT_COLUMNS = ["LS_ID_DR11", "SWEEP_ROW", "BEST_Z", "BEST_Z_ERR", "Z_SOURCE", "STAR_FLAG"]
CODE_COLUMNS = ["LOGMSTAR", "LOGMSTAR_ERR", "MABS_R", "MABS_R_ERR"]
_B6 = ["G", "R", "I", "Z", "W1", "W2"]
_GRIZ = ["G", "R", "I", "Z"]
_GRZ = ["G", "R", "Z"]
SWEEP_COLUMNS = (
    ["RELEASE", "BRICKID", "OBJID", "TYPE", "RA", "DEC", "DCHISQ", "EBV"]
    + [f"FLUX_{b}" for b in _B6] + [f"FLUX_IVAR_{b}" for b in _B6] + [f"MW_TRANSMISSION_{b}" for b in _B6]
    + [f"NOBS_{b}" for b in _GRIZ]
    + [f"{p}_{b}" for p in ("RCHISQ", "FRACFLUX", "FRACMASKED", "FRACIN") for b in _GRZ]
    + [f"{p}_{b}" for p in ("PSFSIZE", "PSFDEPTH", "GALDEPTH") for b in _GRIZ]
    + ["PSFDEPTH_W1", "WISEMASK_W1", "SHAPE_R", "SHAPE_E1", "SHAPE_E2", "SERSIC",
       "FIBERFLUX_R", "FIBERFLUX_Z", "FIBERTOTFLUX_R", "REF_CAT",
       "GAIA_PHOT_G_MEAN_MAG", "GAIA_PHOT_BP_MEAN_MAG", "GAIA_PHOT_RP_MEAN_MAG",
       "GAIA_ASTROMETRIC_EXCESS_NOISE", "PARALLAX", "PARALLAX_IVAR", "PMRA", "PMRA_IVAR",
       "PMDEC", "PMDEC_IVAR", "MASKBITS", "FITBITS"])
PZ_COLUMNS = ["Z_SPEC", "SURVEY", "SURVEY_BITMASK",
              "Z_PHOT_MEAN", "Z_PHOT_STD", "Z_PHOT_L68", "Z_PHOT_U68", "TRAINING", "KFOLD",
              "Z_PHOT_MEAN_I", "Z_PHOT_STD_I", "Z_PHOT_L68_I", "Z_PHOT_U68_I", "TRAINING_I", "KFOLD_I"]

# ICRS -> Galactic z axis (Hipparcos / astropy rotation, third row)
_GAL_Z = np.array([-0.8676661490190047, -0.1980763734312015, +0.4559837761750669])


def galactic_b(ra, dec):
    ra, dec = np.radians(np.asarray(ra, np.float64)), np.radians(np.asarray(dec, np.float64))
    z = _GAL_Z[0] * np.cos(dec) * np.cos(ra) + _GAL_Z[1] * np.cos(dec) * np.sin(ra) + _GAL_Z[2] * np.sin(dec)
    return np.degrees(np.arcsin(np.clip(z, -1, 1)))


def ls_id(release, brickid, objid):
    return ((np.asarray(release, np.int64) << 42) | (np.asarray(brickid, np.int64) << 22)
            | np.asarray(objid, np.int64))


def native(a):
    a = np.asarray(a)
    return a.astype(a.dtype.newbyteorder("=")) if a.dtype.byteorder not in ("=", "|") else a


def paths(root, sweep):
    s = Path(root) / "sweep"
    p = {"sweep": s / VER / f"{sweep}.fits", "pz": s / f"{VER}-photo-z" / f"{sweep}-pz.fits",
         TAG: s / f"{VER}-{TAG}" / f"{sweep}-{TAG}.fits"}
    for code in CODES:
        p[code] = s / f"{VER}-{code}" / f"{sweep}-{code}.fits"
    return p


def sweep_list(root):
    d = Path(root) / "sweep" / f"{VER}-{TAG}"
    return sorted(p.name[: -len(f"-{TAG}.fits")] for p in d.glob(f"sweep-*-{TAG}.fits"))


def r_raw(flux_r):
    f = np.asarray(flux_r, np.float64)
    out = np.full(f.shape, np.nan)
    pos = f > 0
    out[pos] = 22.5 - 2.5 * np.log10(f[pos])
    return out


def to_struct(cols):
    dt = [(k, v.dtype, v.shape[1:]) for k, v in cols.items()]
    n = len(next(iter(cols.values())))
    out = np.empty(n, dtype=dt)
    for k, v in cols.items():
        out[k] = v
    return out


def process_sweep(root, sweep, index):
    p = paths(root, sweep)
    prod = native(fitsio.read(str(p[TAG]), ext="SELECTION"))
    rows = prod["SWEEP_ROW"].astype(np.int64)
    if rows.size and not np.all(np.diff(rows) > 0):
        raise ValueError(f"{p[TAG]}: SWEEP_ROW not strictly increasing")
    codes = {}
    for code, short in CODES.items():
        c = native(fitsio.read(str(p[code]), ext=1))
        if not np.array_equal(c["SWEEP_ROW"], prod["SWEEP_ROW"]):
            raise ValueError(f"{p[code]} is not row-aligned with {p[TAG]}")
        codes[short] = c
    with fitsio.FITS(str(p["sweep"])) as f:
        nsweep = f[1].get_nrows()
        s = f[1].read(rows=rows) if rows.size else f[1].read(rows=[0])[:0]
    with fitsio.FITS(str(p["pz"])) as f:
        if f[1].get_nrows() != nsweep:
            raise ValueError(f"{p['pz']} and {p['sweep']} differ in length")
        z = f[1].read(rows=rows) if rows.size else f[1].read(rows=[0])[:0]
    ids = ls_id(s["RELEASE"], s["BRICKID"], s["OBJID"])
    bad = np.count_nonzero((ids != prod["LS_ID_DR11"]) | (z["LS_ID_DR11"] != prod["LS_ID_DR11"]))
    if bad:
        raise ValueError(f"{sweep}: {bad} rows with mismatched LS_ID_DR11 (sweep / photo-z / bgsr21)")

    typ = np.char.strip(np.asarray(s["TYPE"]).astype("U3"))
    dup = typ == "DUP"
    glat = galactic_b(s["RA"], s["DEC"])
    region = (s["DEC"] >= DEC_MIN) & (np.abs(glat) >= ABS_B_MIN) & (s["EBV"] <= EBV_MAX)
    g = np.asarray(s["GAIA_PHOT_G_MEAN_MAG"], np.float64)
    with np.errstate(invalid="ignore"):
        gaia_star = (g > 0) & (g - r_raw(s["FLUX_R"]) <= GAIA_CUT)
    mismatch = int(np.count_nonzero(gaia_star != ((prod["STAR_FLAG"].astype(int) & 2) != 0)))
    keep = ~dup & region & ~gaia_star

    cols = {c: native(prod[c])[keep] for c in PRODUCT_COLUMNS}
    cols["SWEEP_INDEX"] = np.full(int(keep.sum()), index, np.int16)
    cols["GLAT"] = glat[keep].astype(np.float32)
    for c in SWEEP_COLUMNS:
        cols[c] = native(s[c])[keep]
    for c in PZ_COLUMNS:
        cols[c] = native(z[c])[keep]
    for short, c in codes.items():
        for k in CODE_COLUMNS:
            cols[f"{k}_{short}"] = c[k][keep]
    flow = {"SWEEP": sweep, "SWEEP_INDEX": index, "N_SWEEP": nsweep, "N_BGSR21": rows.size,
            "N_DUP": int(dup.sum()), "N_REGION": int((~dup & ~region).sum()),
            "N_GAIA": int((~dup & region & gaia_star).sum()), "N_OUT": int(keep.sum()),
            "N_FLAG_MISMATCH": mismatch}
    return to_struct(cols), flow


def flow_table(flows):
    keys = ["SWEEP_INDEX", "N_SWEEP", "N_BGSR21", "N_DUP", "N_REGION", "N_GAIA", "N_OUT", "N_FLAG_MISMATCH"]
    cols = {"SWEEP": np.array([f["SWEEP"] for f in flows], "S32")}
    for k in keys:
        cols[k] = np.array([f[k] for f in flows], np.int64)
    return to_struct(cols)


def cut_header():
    return [{"name": "DEC_MIN", "value": DEC_MIN, "comment": "Dec >= DEC_MIN"},
            {"name": "ABSB_MIN", "value": ABS_B_MIN, "comment": "|b| >= ABSB_MIN [deg]"},
            {"name": "EBV_MAX", "value": EBV_MAX, "comment": "E(B-V) <= EBV_MAX"},
            {"name": "GAIACUT", "value": GAIA_CUT, "comment": "removed: G>0 and G - r_raw <= GAIACUT"},
            {"name": "NODUP", "value": True, "comment": "TYPE DUP removed"},
            {"name": "PARENT", "value": TAG, "comment": "per-sweep selection products"},
            {"name": "MASSCODE", "value": "LPH=lephare,KC=kcorrect", "comment": "<COL>_<code> suffixes"}]


def run_part(args):
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    allsw = sweep_list(root)
    index = {s: i for i, s in enumerate(allsw)}
    sweeps = args.sweeps.split(",") if args.sweeps else allsw[args.task::args.ntask]
    dest = out / f"part_{args.task:03d}.fits"
    if dest.exists() and not args.overwrite:
        print(f"{dest} exists, skipped")
        return
    tmp = dest.with_name(dest.name + ".tmp")
    flows, first, t_start = [], True, time.time()
    with fitsio.FITS(str(tmp), "rw", clobber=True) as f:
        for i, sw in enumerate(sweeps):
            t0 = time.time()
            data, flow = process_sweep(root, sw, index[sw])
            if len(data):
                if first:
                    f.write(data, extname="SUMMARY", header=cut_header())
                    first = False
                else:
                    f["SUMMARY"].append(data)
            flows.append(flow)
            print(f"[{i + 1}/{len(sweeps)}] {sw}: {flow['N_BGSR21']} -> {flow['N_OUT']} "
                  f"(dup {flow['N_DUP']}, region {flow['N_REGION']}, gaia {flow['N_GAIA']}, "
                  f"flag mismatch {flow['N_FLAG_MISMATCH']}) {time.time() - t0:.1f}s", flush=True)
        f.write(flow_table(flows), extname="CUTFLOW")
    os.replace(tmp, dest)
    print(f"{dest}: {len(sweeps)} sweeps in {time.time() - t_start:.0f}s")


def run_merge(args):
    root, out = Path(args.root), Path(args.out)
    parts = [out / f"part_{i:03d}.fits" for i in range(args.ntask)]
    missing = [str(p) for p in parts if not p.exists()]
    if missing:
        sys.exit(f"missing parts: {missing}")
    dest = out / OUT_NAME
    tmp = dest.with_name(dest.name + ".tmp")
    flows, first, nrows = [], True, 0
    with fitsio.FITS(str(tmp), "rw", clobber=True) as f:
        for p in parts:
            with fitsio.FITS(str(p)) as fp:
                if "SUMMARY" in fp and fp["SUMMARY"].get_nrows() > 0:
                    d = fp["SUMMARY"].read()
                    if first:
                        f.write(d, extname="SUMMARY", header=cut_header())
                        first = False
                    else:
                        f["SUMMARY"].append(d)
                    nrows += len(d)
                flows.append(fp["CUTFLOW"].read())
            print(f"{p.name}: total {nrows}", flush=True)
        flow = np.concatenate(flows)
        flow = flow[np.argsort(flow["SWEEP_INDEX"])]
        tot = {k: int(flow[k].sum()) for k in ("N_SWEEP", "N_BGSR21", "N_DUP", "N_REGION", "N_GAIA",
                                                "N_OUT", "N_FLAG_MISMATCH")}
        if tot["N_OUT"] != nrows:
            sys.exit(f"row count {nrows} != cut-flow total {tot['N_OUT']}")
        keys = {"N_SWEEP": "TSWEEP", "N_BGSR21": "TBGSR21", "N_DUP": "TDUP", "N_REGION": "TREGION",
                "N_GAIA": "TGAIA", "N_OUT": "TOUT", "N_FLAG_MISMATCH": "TFLAGMIS"}
        f["SUMMARY"].write_keys([{"name": "NSWEEPS", "value": len(flow)}]
                                + [{"name": keys[k], "value": v, "comment": f"total {k}"} for k, v in tot.items()])
        f.write(flow, extname="CUTFLOW")
        allsw = sweep_list(root)
        f.write(to_struct({"SWEEP_INDEX": np.arange(len(allsw), dtype=np.int16),
                           "SWEEP": np.array(allsw, "S32")}), extname="SWEEPS")
    os.replace(tmp, dest)
    print(f"{dest}: {nrows} rows; {tot}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["part", "merge"])
    ap.add_argument("--root", required=True, help="<dr11>/south")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntask", type=int, default=1)
    ap.add_argument("--sweeps", default=None, help="comma-separated sweep names (test runs)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_part(args) if args.mode == "part" else run_merge(args)


if __name__ == "__main__":
    main()
