"""Candidate object-level cuts on the summary table and the truth labels used to score them.

The starting point is the DESI BGS Bright selection (Hahn et al. 2023, AJ 165, 253, Sect. 3.1),
as implemented in make-sample-ls11 (``ls11samples.selection.galaxy_cuts`` with
``config/default.yaml``, so the definitions are the pipeline's):

* star-galaxy separation: no Gaia match or G_Gaia - r_raw > 0.6 (already applied in the summary);
* fibre-magnitude cut (FMC): r_fib < 22.9 + (r - 17.8) for r < 17.8, r_fib < 22.9 for
  17.8 < r < 20 (set on GAMA galaxies at the bright end and by visual inspection at the faint end);
* NOBS > 0 in g, r, z (footprint) and -1 < g-r < 4, -1 < r-z < 4;
* bright limit: not (r > 12 and r_fibtot < 15);
* make-sample-ls11 adds the DESI SV quality cuts (FRACMASKED < 0.4, FRACIN > 0.3, FRACFLUX < 5 in
  g, r, z; Ruiz-Macias et al. 2021) and FLUX_IVAR > 0.

The BGS Faint r_fib-colour cut (19.5 < r < 20.175) selects for redshift efficiency, not for
photometric purity, and is not used. Extensions to r = 21 tested here:

* FMC beyond r = 20: r_fib < 22.9 + s (r - 20) (s = 1 keeps r_fib - r < 2.9, the r = 20 value);
* faint star rejection: the Gaia test loses stars fainter than the Gaia limit (G ~ 20.7), so a
  PSF object without a Gaia match is kept only if its WISE colours are those of a galaxy
  (z - W1 > 0.8 (r - z) - 0.6) and not of an AGN (W1 - W2 < 0.16 AB).

Every function takes a mapping of columns (the column store, see :mod:`ls11rmag.table`) and
returns a boolean array.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

COLUMNS_BGS = ["RA", "TYPE", "FITBITS", "FLUX_G", "FLUX_R", "FLUX_Z", "MW_TRANSMISSION_G", "MW_TRANSMISSION_R",
               "MW_TRANSMISSION_Z", "FIBERFLUX_R", "FIBERTOTFLUX_R", "GAIA_PHOT_G_MEAN_MAG",
               "FLUX_IVAR_G", "FLUX_IVAR_R", "FLUX_IVAR_Z"] + [
    f"{p}_{b}" for p in ("FRACMASKED", "FRACIN", "FRACFLUX") for b in "GRZ"]
NOT_SPECTRA = ("COSMOS2015",)          # photometric reference redshifts in the photo-z files
QSO_SURVEYS = ("SDSS-QSO",)


def bgs_cuts(t: Mapping) -> dict[str, np.ndarray]:
    """DESI BGS object cuts of make-sample-ls11 default.yaml: colour, quality, fiber, rfibtot,
    flux_ivar (the r range, TYPE, FITBITS and Gaia cuts are already applied in the summary)."""
    from ls11samples.config import load_config
    from ls11samples.selection import galaxy_cuts

    from .common import MSL
    cfg = load_config(MSL / "config" / "default.yaml")
    cfg["galaxy"]["r_range"] = [13.0, 21.0]
    c = galaxy_cuts(t, cfg)
    return {k: c[k] for k in ("colour", "quality", "fiber", "rfibtot", "flux_ivar")}


def fiber_extended(t: Mapping, r_break: float = 20.0, slope: float = 1.0, rfib_max: float = 22.9,
                   r_pivot: float = 17.8) -> np.ndarray:
    """BGS FMC with a faint extension: r_fib < rfib_max + slope (r - r_break) for r > r_break."""
    r = np.asarray(t["MAG_R"], np.float64)
    rf = np.asarray(t["MAG_FIB_R"], np.float64)
    lim = np.where(r < r_pivot, rfib_max + (r - r_pivot), rfib_max)
    lim = np.where(r > r_break, rfib_max + slope * (r - r_break), lim)
    with np.errstate(invalid="ignore"):
        return rf < lim


def gaia_matched(t: Mapping) -> np.ndarray:
    return np.asarray(t["GAIA_PHOT_G_MEAN_MAG"]) > 0


def colour_c25(t: Mapping) -> np.ndarray:
    """Comparat et al. (2025) colour box: -0.2 < g-r < 2, -0.2 < r-z < 1.6."""
    gr = np.asarray(t["MAG_G"]) - np.asarray(t["MAG_R"])
    rz = np.asarray(t["MAG_R"]) - np.asarray(t["MAG_Z"])
    with np.errstate(invalid="ignore"):
        return (gr > -0.2) & (gr < 2.0) & (rz > -0.2) & (rz < 1.6)


def psf(t: Mapping) -> np.ndarray:
    return np.asarray(t["TYPE"]) == b"PSF"


def wise_galaxy(t: Mapping, slope: float = 0.8, offset: float = -0.6) -> np.ndarray:
    """Galaxy side of the DESI LRG star cut: z - W1 > slope (r - z) + offset (AB, dereddened).
    False when W1 or z is not measured."""
    z, w1, r = (np.asarray(t[k], np.float64) for k in ("MAG_Z", "MAG_W1", "MAG_R"))
    with np.errstate(invalid="ignore"):
        return np.isfinite(w1) & np.isfinite(z) & ((z - w1) > slope * (r - z) + offset)


def wise_agn(t: Mapping, w12_min: float = 0.16) -> np.ndarray:
    """Mid-infrared AGN colour: W1 - W2 > 0.16 AB (W1 - W2 > 0.8 Vega, Stern et al. 2012)."""
    w1, w2 = np.asarray(t["MAG_W1"], np.float64), np.asarray(t["MAG_W2"], np.float64)
    with np.errstate(invalid="ignore"):
        return np.isfinite(w1) & np.isfinite(w2) & (w1 - w2 > w12_min)


def astrometric_star(t: Mapping, snr: float = 5.0) -> np.ndarray:
    """Gaia parallax or proper motion detected at > ``snr`` sigma."""
    with np.errstate(invalid="ignore"):
        return (np.asarray(t["PLX_SNR"]) > snr) | (np.asarray(t["PM_SNR"]) > snr)


def spectra(t: Mapping) -> np.ndarray:
    surv = np.char.strip(np.asarray(t["SURVEY"]).astype("U11"))
    z = np.asarray(t["Z_SPEC"])
    return (z > 0.001) & (z < 6) & ~np.isin(surv, NOT_SPECTRA)


def spec_galaxy(t: Mapping, zmax: float = 1.0) -> np.ndarray:
    surv = np.char.strip(np.asarray(t["SURVEY"]).astype("U11"))
    return spectra(t) & (np.asarray(t["Z_SPEC"]) < zmax) & ~np.isin(surv, QSO_SURVEYS)


def spec_qso(t: Mapping, zmin: float = 1.0) -> np.ndarray:
    surv = np.char.strip(np.asarray(t["SURVEY"]).astype("U11"))
    return spectra(t) & ((np.asarray(t["Z_SPEC"]) >= zmin) | np.isin(surv, QSO_SURVEYS))


def components(t: Mapping) -> dict[str, np.ndarray]:
    """All elementary cut masks (True = kept / flagged as named)."""
    out = {"psf": psf(t), "wise_gal": wise_galaxy(t), "wise_agn": wise_agn(t), "astro_star": astrometric_star(t),
           "gaia_matched": gaia_matched(t), "colour_c25": colour_c25(t),
           "fiber_ext1": fiber_extended(t, slope=1.0), "fiber_ext05": fiber_extended(t, slope=0.5)}
    out.update({f"bgs_{k}": v for k, v in bgs_cuts(t).items()})
    return out


def candidates(c: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Ladder of selections from the BGS Bright cuts applied to r <= 21 to their faint extensions
    (True = kept). The summary already holds the BGS star-galaxy separation, TYPE != DUP, the bits."""
    n = len(c["psf"])
    bgs = c["bgs_colour"] & c["bgs_fiber"] & c["bgs_rfibtot"] & c["bgs_flux_ivar"]
    bgs_noFMC = c["bgs_colour"] & c["bgs_rfibtot"] & c["bgs_flux_ivar"]
    sv = bgs_noFMC & c["bgs_quality"]
    # faint star rejection: PSF objects without a Gaia match need galaxy (and not AGN) WISE colours
    sg = ~(c["psf"] & ~c["gaia_matched"] & ~(c["wise_gal"] & ~c["wise_agn"])) & ~c["astro_star"]
    return {
        "parent": np.ones(n, bool),
        "BGS": bgs,
        "BGS+SVq": bgs & c["bgs_quality"],
        "BGS+SVq+FMCext": sv & c["fiber_ext1"],
        "BGS+SVq+FMCext05": sv & c["fiber_ext05"],
        "BGS+SVq+noFMC": sv,
        "BGS+SVq+FMCext+SG": sv & c["fiber_ext1"] & sg,
        "BGS+FMCext+SG": bgs_noFMC & c["fiber_ext1"] & sg,
        "BGS+SVq+FMCext+noPSF": sv & c["fiber_ext1"] & ~c["psf"] & ~c["astro_star"],
        "C25col+SVq+FMCext+SG": c["colour_c25"] & c["bgs_rfibtot"] & c["bgs_flux_ivar"] & c["bgs_quality"]
                                & c["fiber_ext1"] & sg,
    }
