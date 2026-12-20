#!/usr/bin/env python
"""Build the sys_mapping template-map package (doi:10.5281/zenodo.24600374) from the source maps.

Every output is one HEALPix map, RING ordering, equatorial coordinates (ICRS), float32, with
hp.UNSEEN outside the coverage. Third-party maps are resampled from their native grid; the maps made
from the Legacy Surveys randoms and the Gaia tables are rewritten with the same header convention.
Writes the maps per survey, one PNG per map in figures/, and MANIFEST.csv, under --out.

    python make_package.py [--src ~/data] [--out ~/data/zenodo/sys_mapping_templates_v1.5.0] [--only SFD,Planck,...]

The Legacy Surveys maps and the summed Gaia fluxes are read, not made, here:

  LS_DR10, Gaia summed fluxes   scripts/archive/build_systematic_maps.py (this repository)
  Gaia_DR4                      scripts/stars_gaia_dr4/06_make_templates.py (this repository)
  LS_DR11                       ls_dr11/05_final_footprint.py and ls_dr11/05b_extra_templates.py (copies,
                                see README.md in this folder)
"""

import argparse
import csv
import hashlib
from pathlib import Path

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates

PACKAGE = "sys_mapping_templates_v1.5.0"
OUT = Path.home() / "data" / "zenodo" / PACKAGE      # overridden by --out
UNSEEN = hp.UNSEEN
NSIDE_EXT = 1024           # output N_side of the third-party maps with arcmin resolution
NSIDE_SAMPLE = 2048        # sampling grid, averaged down to the output N_side

URL = {
    "SFD": "https://lambda.gsfc.nasa.gov/product/foreground/fg_sfd_get.html",
    "PLANCK_DUST": "https://irsa.ipac.caltech.edu/data/Planck/release_1/all-sky-maps/maps/component-maps/foregrounds/HFI_CompMap_ThermalDustModel_2048_R1.20.fits",
    "PLANCK_HFI143": "https://irsa.ipac.caltech.edu/data/Planck/release_2/all-sky-maps/maps/HFI_SkyMap_143_2048_R2.02_full.fits",
    "PLANCK_CIB": "https://irsa.ipac.caltech.edu/data/Planck/release_2/all-sky-maps/maps/component-maps/foregrounds/COM_CompMap_CIB-GNILC-F{nu}_2048_R2.00.fits",
    "HI4PI": "https://cdsarc.cds.unistra.fr/viz-bin/cat/J/A+A/594/A116",
    "LAB": "https://lambda.gsfc.nasa.gov/product/foreground/fg_HI_get.html",
    "DIRBE": "https://lambda.gsfc.nasa.gov/product/cobe/dirbe_products.html",
    "GAIA": "https://gea.esac.esa.int/archive/",
    "GAIA_DR4": "https://www.cosmos.esa.int/web/gaia/data-release-4",
    "LS10": "https://www.legacysurvey.org/dr10/",
    "LS11": "https://www.legacysurvey.org/dr11/",
}

MANIFEST = []


# ----------------------------------------------------------------------------- writing
def write(survey, name, m, unit, quantity, source, url, nside, log=False):
    """Write one map with the common header, its PNG, and a MANIFEST row."""
    m = np.asarray(m, np.float64)
    m[~np.isfinite(m)] = UNSEEN
    d = OUT / survey
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}_NSIDE_{nside:04d}.fits"
    hdr = [("QUANTITY", quantity[:68]), ("UNIT", unit), ("SOURCE", source[:68]), ("SRC_URL", url[:68]),
           ("PACKAGE", PACKAGE)]
    hp.write_map(path, m.astype(np.float32), nest=False, coord="C", column_names=[name[:68]],
                 column_units=unit, extra_header=hdr, overwrite=True, dtype=np.float32)
    good = m != UNSEEN
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)
    v = np.where(good, m, np.nan)
    if log:
        v = np.where(v > 0, np.log10(v), np.nan)
    lo, hi = np.nanpercentile(v, [2, 98]) if np.isfinite(v).any() else (0, 1)
    hp.mollview(v, title=f"{name} [{('log10 ' if log else '') + unit}]", min=lo, max=hi, cmap="viridis",
                badcolor="lightgrey", nest=False)
    hp.graticule(dpar=30, dmer=60, alpha=0.3)
    plt.savefig(fig_dir / f"{name}_NSIDE_{nside:04d}.png", dpi=90, bbox_inches="tight")
    plt.close("all")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    MANIFEST.append(dict(file=str(path.relative_to(OUT)), survey=survey, quantity=quantity, unit=unit,
                         nside=nside, coverage_fraction=f"{good.mean():.4f}", source=source, url=url, sha256=sha))
    print(f"{path.relative_to(OUT)}  coverage {good.mean():.3f}")


# ----------------------------------------------------------------------------- resampling
def sample_angles(nside=NSIDE_SAMPLE):
    """Galactic (l, b) in degrees of the equatorial RING pixel centres at nside."""
    ra, dec = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), lonlat=True)
    g = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs").galactic
    return g.l.deg, g.b.deg


def interp_healpix(src, l, b, nest):
    """Bilinear interpolation of a Galactic HEALPix map; UNSEEN where less than half the weight is valid."""
    nside = hp.get_nside(src)
    p, w = hp.get_interp_weights(nside, l, b, nest=nest, lonlat=True)
    v = src[p]
    ok = np.isfinite(v) & (v != UNSEEN) & (v > -1e30)
    ws = (w * ok).sum(0)
    out = np.where(ok, w * v, 0.0).sum(0) / np.where(ws > 0, ws, 1)
    out[ws < 0.5] = UNSEEN
    return out


def degrade(m, nside_out):
    """UNSEEN-aware average of an equatorial RING map to nside_out."""
    return hp.ud_grade(m, nside_out, order_in="RING", order_out="RING")


def from_galactic_healpix(src, nest, nside_out=NSIDE_EXT, lb=None):
    l, b = lb if lb is not None else sample_angles()
    return degrade(interp_healpix(src, l, b, nest), nside_out)


def from_wcs_image(data, header, l, b, nside_sample, nside_out):
    """Bilinear sampling of a Galactic WCS image at (l, b); NaN outside the image."""
    w = WCS(header)
    x, y = w.all_world2pix(l, b, 0)
    out = map_coordinates(np.asarray(data, np.float64), [y, x], order=1, mode="constant", cval=np.nan)
    bad = ~np.isfinite(x) | ~np.isfinite(y)
    out[bad] = np.nan
    out[~np.isfinite(out)] = UNSEEN
    return degrade(out, nside_out) if nside_out != nside_sample else out


# ----------------------------------------------------------------------------- surveys
def do_sfd(src, lb):
    l, b = lb
    out = np.full(l.size, UNSEEN)
    for cap, sel in (("ngp", b >= 0), ("sgp", b < 0)):
        f = src / "dust_maps" / "sfd" / f"SFD_dust_4096_{cap}.fits"
        with fits.open(f) as h:
            w = WCS(h[0].header)
            x, y = w.all_world2pix(l[sel], b[sel], 0)
            out[sel] = map_coordinates(h[0].data.astype(np.float64), [y, x], order=1, mode="nearest")
    write("SFD", "SFD_EBV", degrade(out, NSIDE_EXT), "mag", "E(B-V), Schlegel, Finkbeiner & Davis (1998), uncalibrated",
          "SFD_dust_4096_ngp.fits, SFD_dust_4096_sgp.fits", URL["SFD"], NSIDE_EXT)


def do_planck(src, lb):
    f = src / "dust_maps" / "planck" / "HFI_CompMap_ThermalDustModel_2048_R1.20.fits"
    d = fits.open(f, memmap=True)[1].data
    for col, unit, q in (("EBV", "mag", "E(B-V) from the Planck thermal-dust model (radiance calibration)"),
                         ("TAU353", "", "dust optical depth at 353 GHz"),
                         ("TEMP", "K", "dust temperature"),
                         ("BETA", "", "dust spectral index")):
        m = from_galactic_healpix(np.asarray(d[col], np.float64), nest=True, lb=lb)
        write("Planck", f"PLANCK_DUST_{col}", m, unit, q, f.name, URL["PLANCK_DUST"], NSIDE_EXT,
              log=col in ("EBV", "TAU353"))
    f = src / "Planck" / "hfi_maps" / "HFI_SkyMap_143_2048_R2.02_full.fits"
    m = from_galactic_healpix(np.asarray(fits.open(f, memmap=True)[1].data["I_STOKES"], np.float64), nest=True, lb=lb)
    write("Planck", "PLANCK_HFI143_I", m, "K_CMB", "HFI 143 GHz intensity, full mission", f.name,
          URL["PLANCK_HFI143"], NSIDE_EXT)
    for nu in (353, 545, 857):
        f = src / "cog-prop-wp3-feasibility" / "cib" / "planck" / f"COM_CompMap_CIB-GNILC-F{nu}_2048_R2.00.fits"
        cib = hp.read_map(f, nest=False, dtype=np.float64)
        cib[cib == 0] = UNSEEN          # GNILC CIB is set to exactly 0 outside its 63 % clean-sky region
        m = from_galactic_healpix(cib, nest=False, lb=lb)
        write("Planck", f"PLANCK_CIB_GNILC_{nu}", m, "MJy/sr", f"cosmic infrared background at {nu} GHz, GNILC",
              f.name, URL["PLANCK_CIB"].format(nu=nu), NSIDE_EXT)


def do_hi(src, lb):
    f = src / "h1_maps" / "H14PI" / "NHI_HPX.fits"
    d = fits.open(f, memmap=True)[1].data
    full = np.full(hp.nside2npix(1024), UNSEEN)
    full[np.asarray(d["HPXINDEX"])] = np.asarray(d["NHI"], np.float64)
    write("HI", "HI4PI_NHI", from_galactic_healpix(full, nest=False, lb=lb), "cm^-2", "HI column density, HI4PI",
          f.name, URL["HI4PI"], NSIDE_EXT, log=True)
    f = src / "h1_maps" / "LAB" / "h1_nh_LAB.fits"
    with fits.open(f) as h:
        l, b = sample_angles(512)
        m = from_wcs_image(h[0].data, h[0].header, l, b, 512, 128)
    write("HI", "LAB_NHI", m, "cm^-2", "HI column density, Leiden/Argentine/Bonn survey", f.name, URL["LAB"], 128, log=True)


def do_dirbe(src):
    for band, lam in (("08", 100), ("09", 140), ("10", 240)):
        f = src / "cog-prop-wp3-feasibility" / "cib" / f"dirbe_band{band}_nside128.fits"
        m = hp.reorder(hp.read_map(f, nest=True, dtype=np.float64), n2r=True)   # equatorial already
        write("DIRBE", f"DIRBE_BAND{band}_{lam}UM", m, "MJy/sr",
              f"DIRBE zodi-subtracted mission average at {lam} micron", f"DIRBE_BAND{band}_ZSMA.FITS",
              URL["DIRBE"], 128, log=True)


def do_gaia(src):
    """Summed Gaia DR2 fluxes (N_side 256); the star densities are those of Gaia DR4 (do_gaia_dr4)."""
    for q in ("g", "bp", "rp"):
        f = src / "legacysurvey" / "dr10" / "systematics" / "0256" / f"GAIA_phot_{q}_mean_flux_NSIDE_00256.fits"
        write("Gaia", f"GAIA_DR2_SUM_PHOT_{q.upper()}_MEAN_FLUX", hp.read_map(f, dtype=np.float64), "e-/s",
              f"sum over Gaia DR2 sources (G<17) of phot_{q}_mean_flux", "Gaia DR2 gaia_source, G < 17",
              URL["GAIA"], 256, log=True)


def gaia_dr4_label(stem):
    """'STARS_G16.0_18.0_BPRP0.7_1.1' -> ('GAIA_DR4_STARS_G16.0_18.0_BPRP0.7_1.1', '16.0<=G<18.0, 0.7<=BP-RP<1.1')."""
    parts = stem.split("_")
    g_lo, g_hi = parts[1][1:], parts[2]
    text = f"G<{g_hi}" if g_lo == "MIN" else f"{g_lo}<=G<{g_hi}"
    if len(parts) > 3:
        c_lo, c_hi = parts[3][4:], parts[4] if len(parts) > 4 else ""
        if c_lo == "NAN":
            text += ", no BP-RP"
        elif c_lo == "MIN":
            text += f", BP-RP<{c_hi}"
        elif c_hi == "MAX":
            text += f", BP-RP>={c_lo}"
        else:
            text += f", {c_lo}<=BP-RP<{c_hi}"
    return "GAIA_DR4_" + stem.replace("GMIN", "Gmin").replace("BPRPMIN", "BPRPmin").replace("MAX", "max").replace("NAN", "nan"), text


def do_gaia_dr4(src):
    """Gaia DR4 star densities per G and G x BP-RP bin, at N_side 1024, from scripts/stars_gaia_dr4."""
    nside = 1024
    d = src / "stars_gaia_dr4" / "templates" / f"{nside:04d}"
    frac = hp.read_map(d / f"FOOTPRINT_FRAC_NSIDE_{nside:04d}.fits", dtype=np.float64)
    write("Gaia_DR4", "GAIA_DR4_FOOTPRINT_FRAC", frac, "",
          "fraction of the pixel in the Legacy Surveys DR11 footprint (randoms), |b|>20, LMC masked",
          "Legacy Surveys DR11 randoms, 4 files per region", URL["LS11"], nside)
    files = sorted(d.glob(f"STARS_*_NSIDE_{nside:04d}.fits")) + sorted((d / "catalogues_colour").glob(f"STARS_*_NSIDE_{nside:04d}.fits"))
    files = [f for f in files if "_COUNT_" not in f.name]
    assert any("BPRP" in f.name for f in files) and any("BPRP" not in f.name for f in files), d
    for f in files:
        name, text = gaia_dr4_label(f.name.replace(f"_NSIDE_{nside:04d}.fits", ""))
        write("Gaia_DR4", name, hp.read_map(f, dtype=np.float64), "deg-2",
              f"Gaia DR4 stars per deg2, {text}, below G95",
              "Gaia DR4 gaia_source x LS DR11 sweeps", URL["GAIA_DR4"], nside, log=True)


LS10_Q = {"EBV": ("mag", "mean E(B-V) (SFD) of the DR10 south randoms"),
          "GALDEPTH_G": ("nanomaggy^-2", "mean galaxy-depth inverse variance, g"),
          "GALDEPTH_R": ("nanomaggy^-2", "mean galaxy-depth inverse variance, r"),
          "GALDEPTH_Z": ("nanomaggy^-2", "mean galaxy-depth inverse variance, z"),
          "NOBS_R": ("", "mean number of exposures, r"),
          "PSFSIZE_R": ("arcsec", "mean PSF FWHM, r")}


def do_ls10(src):
    d = src / "legacysurvey" / "dr10" / "systematics" / "0256"
    for q, (unit, desc) in LS10_Q.items():
        write("LS_DR10", f"LS10_{q}", hp.read_map(d / f"LS10_{q}_NSIDE_0256.fits", dtype=np.float64), unit, desc,
              "Legacy Surveys DR10 south randoms", URL["LS10"], 256, log=q.startswith("GALDEPTH"))


def do_ls11(src):
    root = src / "legacysurvey" / "dr11" / "south" / "bgsr21s" / "final"
    m = hp.read_map(root / "footprint" / "LS11_FRACAREA_NSIDE_0256.fits", dtype=np.float64)
    write("LS_DR11", "LS11_FRACAREA", m, "",
          "fraction of the pixel in the footprint (randoms per pixel / expected)", "Legacy Surveys DR11 south randoms",
          URL["LS11"], 256)
    for f in sorted((root / "systematics" / "0256").glob("LS11_*_NSIDE_0256.fits")):
        q = f.name.replace("LS11_", "").replace("_NSIDE_0256.fits", "")
        b = q.split("_")[-1].lower()
        unit, desc = {"EBV": ("mag", "mean E(B-V) (SFD) of the DR11 south randoms"),
                      "GALDEPTH": ("AB mag", f"mean 5-sigma galaxy depth, {b}"),
                      "PSFDEPTH": ("AB mag", f"mean 5-sigma point-source depth, {b.upper()}"),
                      "NOBS": ("", f"mean number of exposures, {b}"),
                      "PSFSIZE": ("arcsec", f"mean PSF FWHM, {b}")}[q.split("_")[0]]
        write("LS_DR11", f"LS11_{q}", hp.read_map(f, dtype=np.float64), unit, desc,
              "Legacy Surveys DR11 south randoms", URL["LS11"], 256)
    f = root / "systematics_plus" / "0064" / "LS11_PSF_DENS_NSIDE_0064.fits"
    write("LS_DR11", "LS11_PSF_DENS", hp.read_map(f, dtype=np.float64), "deg^-2",
          "density of DR11 point sources (TYPE=PSF) with 20<r<=21", "Legacy Surveys DR11 south catalogues",
          URL["LS11"], 64)


ALL = ["SFD", "Planck", "HI", "DIRBE", "Gaia", "Gaia_DR4", "LS_DR10", "LS_DR11"]


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path.home() / "data"), help="root of the source maps")
    ap.add_argument("--out", default=str(OUT), help="directory of the package")
    ap.add_argument("--only", default=",".join(ALL))
    a = ap.parse_args()
    OUT = Path(a.out).expanduser()
    src = Path(a.src).expanduser()
    only = a.only.split(",")
    lb = sample_angles() if {"SFD", "Planck", "HI"} & set(only) else None
    if "SFD" in only: do_sfd(src, lb)
    if "Planck" in only: do_planck(src, lb)
    if "HI" in only: do_hi(src, lb)
    if "DIRBE" in only: do_dirbe(src)
    if "LS_DR10" in only: do_ls10(src)
    if "LS_DR11" in only: do_ls11(src)
    if "Gaia" in only: do_gaia(src)
    if "Gaia_DR4" in only: do_gaia_dr4(src)
    path = OUT / f"MANIFEST_{'_'.join(only)}.csv" if set(only) != set(ALL) else OUT / "MANIFEST.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(MANIFEST[0]))
        w.writeheader()
        w.writerows(MANIFEST)


if __name__ == "__main__":
    main()
