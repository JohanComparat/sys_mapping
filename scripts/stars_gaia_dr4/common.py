"""Shared paths, column lists and helpers of the Gaia DR4 x Legacy Surveys star catalogues.

All paths come from environment variables, so the same code runs on the laptop (a few sweeps)
and at CC-IN2P3 (the full sky):

* ``STARS_GAIA_DIR``  Gaia DR4 slim download, one FITS file per HEALPix level-5 (N_side 32,
  NESTED) pixel: ``<dir>/hpx5_<pix:05d>.fits``.
* ``STARS_LS_DIR``    Legacy Surveys root holding ``<region>/sweep/<version>/sweep-*.fits``.
* ``STARS_OUT_DIR``   outputs: per-sweep matched files, completeness map, binned catalogues.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import fitsio
import healpy as hp
import numpy as np

GAIA_DIR = Path(os.environ.get("STARS_GAIA_DIR", "~/data/gaia/dr4/slim")).expanduser()
LS_DIR = Path(os.environ.get("STARS_LS_DIR", "~/data/legacysurvey/dr11")).expanduser()
OUT_DIR = Path(os.environ.get("STARS_OUT_DIR", "~/data/stars_gaia_dr4")).expanduser()

# Gaia DR4 table and columns (names checked against the archive with 01_gaia_download.py --check-schema).
GAIA_TABLE = os.environ.get("STARS_GAIA_TABLE", "gaiadr4.gaia_source")
GAIA_EPOCH = 2017.5
GAIA_COLUMNS = [
    "source_id", "ref_epoch", "ra", "dec", "ra_error", "dec_error", "l", "b",
    "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
    "ruwe", "astrometric_params", "unreliable_astrometry", "ipd_frac_multi_peak", "blended",
    "phot_g_mean_mag", "phot_g_mean_flux_over_error", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp",
    "unreliable_g_photometry", "classprob_dsc_combmod_star",
]
G_MAX_DOWNLOAD = 21.5
GAIA_CAPPED_ROWS = 50_000  # files cut by the archive row cap (left in the Galactic plane)

# Gaia source_id = HEALPix level-12 NESTED index * 2**35 + running number.
HPX_LEVEL = 5
NSIDE_PART = 2 ** HPX_LEVEL
SID_PER_PIX = 2 ** 35 * 4 ** (12 - HPX_LEVEL)

# Legacy Surveys sweep columns kept for each star (missing ones, e.g. I in the north, are skipped).
LS_BANDS = ["G", "R", "I", "Z", "W1", "W2"]
LS_COLUMNS = (
    ["RELEASE", "BRICKID", "OBJID", "RA", "DEC", "TYPE", "REF_CAT", "REF_ID", "MASKBITS", "FITBITS"]
    + [f"FLUX_{b}" for b in LS_BANDS] + [f"FLUX_IVAR_{b}" for b in LS_BANDS]
    + [f"MW_TRANSMISSION_{b}" for b in LS_BANDS] + [f"NOBS_{b}" for b in ["G", "R", "I", "Z"]]
    + ["EBV"]
)
MATCH_RADIUS_ARCSEC = 1.0

# Magnitude bins in Gaia G only, finer at the bright end; colour splits are chosen later.
G_BINS = [(-np.inf, 10.0), (10.0, 12.0), (12.0, 13.0), (13.0, 14.0), (14.0, 15.0), (15.0, 16.0),
          (16.0, 18.0), (18.0, 19.0), (19.0, 20.0), (20.0, 21.5)]

# Colour bins in Gaia BP - RP (chosen 2026-12-20 from the colour distributions of 07_subsample.py):
# four bins (white dwarfs and horizontal branch / F-G turn-off / K / M dwarfs) at G >= G_COLOUR_SPLIT,
# two below, where the bins hold too few stars. The faint blue bin keeps only the sources whose
# parallax or proper motion is significant (quasars have neither).
COLOUR = "bp_rp"
G_COLOUR_SPLIT = 14.0
COLOUR_EDGES_FAINT = [-np.inf, 0.7, 1.1, 1.8, np.inf]
COLOUR_EDGES_BRIGHT = [-np.inf, 1.1, np.inf]
FAINT_BLUE = {"g_min": 20.0, "colour_max": 0.7, "snr_min": 3.0}

# Regions masked in the templates: name -> (RA, Dec, radius) [deg].
CLOUDS = {"LMC": (80.894, -69.756, 10.0), "SMC": (13.187, -72.829, 5.0)}


LS_STRINGS = {"TYPE": "S4", "REF_CAT": "S2"}


def complete_ls(ls: np.ndarray) -> np.ndarray:
    """Same dtype for every sweep: missing bands (I in the north) as NaN / 0, fixed string widths."""
    dt = []
    for c in LS_COLUMNS:
        if c in LS_STRINGS:
            dt.append((c, LS_STRINGS[c]))
        elif c in ls.dtype.names:
            dt.append((c, ls.dtype[c]))
        else:
            dt.append((c, "i2" if c.startswith("NOBS") else "f4"))
    out = np.zeros(len(ls), dtype=dt)
    for c in out.dtype.names:
        if c in ls.dtype.names:
            out[c] = np.char.strip(ls[c].astype("U")).astype("S") if c in LS_STRINGS else ls[c]
        elif out.dtype[c].kind == "f":
            out[c] = np.nan
    return out


def in_north(dec, b) -> np.ndarray:
    """DESI north/south split: BASS/MzLS photometry at Dec > 32.375 in the Galactic north."""
    return (np.asarray(dec) > 32.375) & (np.asarray(b) > 0)


def gaia_path(pix: int) -> Path:
    return GAIA_DIR / f"hpx5_{pix:05d}.fits"


def sweep_box(name: str | Path) -> tuple[float, float, float, float]:
    """(ra_min, ra_max, dec_min, dec_max) of a sweep file name ``sweep-RRRsDDD-RRRsDDD``."""
    m = re.search(r"sweep-(\d{3})([mp])(\d{3})-(\d{3})([mp])(\d{3})", str(name))
    if m is None:
        raise ValueError(f"not a sweep name: {name}")
    r0, s0, d0, r1, s1, d1 = m.groups()
    sign = {"m": -1.0, "p": 1.0}
    return float(r0), float(r1), sign[s0] * float(d0), sign[s1] * float(d1)


def box_pixels(box, nside: int = NSIDE_PART) -> np.ndarray:
    """NESTED pixels at ``nside`` that overlap a RA/Dec box (inclusive, with a margin)."""
    ra0, ra1, d0, d1 = box
    ras = np.linspace(ra0, ra1, 9)
    decs = np.linspace(max(d0 - 0.5, -90), min(d1 + 0.5, 90), 9)
    rr, dd = np.meshgrid(ras, decs)
    pix = hp.ang2pix(nside, rr.ravel(), dd.ravel(), lonlat=True, nest=True)
    nb = hp.get_all_neighbours(nside, pix, nest=True).ravel()
    return np.unique(np.concatenate([pix, nb[nb >= 0]]))


def in_box(ra, dec, box) -> np.ndarray:
    ra0, ra1, d0, d1 = box
    return (ra >= ra0) & (ra < ra1) & (dec >= d0) & (dec < d1)


def read_fits(path: Path, columns=None, rows=None) -> np.ndarray:
    with fitsio.FITS(str(path)) as f:
        names = f[1].get_colnames()
        cols = None if columns is None else [c for c in columns if c in names]
        return f[1].read(columns=cols, rows=rows)


def unit_vectors(ra, dec) -> np.ndarray:
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def propagate(ra, dec, pmra, pmdec, dt_yr):
    """Linear proper-motion propagation (mas/yr, pmra includes cos dec); NaN pm -> no motion."""
    pmra = np.nan_to_num(np.asarray(pmra, float))
    pmdec = np.nan_to_num(np.asarray(pmdec, float))
    cosd = np.cos(np.radians(dec))
    ra2 = ra + dt_yr * pmra / 3.6e6 / np.where(cosd > 1e-6, cosd, 1e-6)
    dec2 = dec + dt_yr * pmdec / 3.6e6
    return np.mod(ra2, 360.0), dec2


def propagate_sphere(ra, dec, pmra, pmdec, dt_yr):
    """Position after ``dt_yr`` years of uniform proper motion, on the sphere [deg].

    The source moves along the tangent vector ``pmra * e_ra + pmdec * e_dec`` (mas/yr, pmra includes
    cos dec) and the position is renormalised, which is valid at the poles; radial velocity and
    perspective acceleration are neglected. NaN proper motions give no motion.
    """
    ra_r, dec_r = np.radians(ra), np.radians(dec)
    pmra = np.nan_to_num(np.asarray(pmra, float)) * np.radians(1 / 3.6e6)
    pmdec = np.nan_to_num(np.asarray(pmdec, float)) * np.radians(1 / 3.6e6)
    sa, ca, sd, cd = np.sin(ra_r), np.cos(ra_r), np.sin(dec_r), np.cos(dec_r)
    x = cd * ca + dt_yr * (-sa * pmra - sd * ca * pmdec)
    y = cd * sa + dt_yr * (ca * pmra - sd * sa * pmdec)
    z = sd + dt_yr * cd * pmdec
    return np.mod(np.degrees(np.arctan2(y, x)), 360.0), np.degrees(np.arctan2(z, np.hypot(x, y)))


def in_clouds(ra, dec, names) -> np.ndarray:
    """True within the circles of ``CLOUDS[name]`` for the given names."""
    out = np.zeros(np.shape(ra), bool)
    v = unit_vectors(np.atleast_1d(ra), np.atleast_1d(dec))
    for name in names:
        r0, d0, rad = CLOUDS[name]
        out |= (v @ unit_vectors([r0], [d0])[0]) > np.cos(np.radians(rad))
    return out


def flux_to_mag(flux, mw=None) -> np.ndarray:
    flux = np.asarray(flux, float)
    if mw is not None:
        flux = flux / np.asarray(mw, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, 22.5 - 2.5 * np.log10(flux), np.nan)
