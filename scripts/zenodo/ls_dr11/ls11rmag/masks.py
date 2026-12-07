"""Footprint masks added to the summary footprint, applied identically to galaxies and randoms.

Set from the faint end (20.25 < r <= 21) of the BGS+SVq+FMCext+SG selection:

* Large Magellanic Cloud, 10 deg radius: overdensity +358% at 4-6 deg, +105% at 6-8 deg, +7% at
  8-10 deg, flat beyond (LMC stars and members missed by the Gaia test);
* Small Magellanic Cloud, 5 deg radius: deficit -25% inside 4 deg (crowding), flat beyond;
* Gaia stellar density (14 < G < 17, nside-128 map) above 3000 deg^-2: +9% (3000-4000) and +26%
  (> 4000) overdensity, flat (< 0.5%) below 2500 deg^-2.
"""

from __future__ import annotations

from functools import lru_cache

import healpy as hp
import numpy as np

from .common import GAIA_MAPS

LMC = (80.894, -69.756, 10.0)
SMC = (13.187, -72.829, 5.0)
NSTAR_MAX = 3000.0          # Gaia 14 < G < 17 stars per deg^2
NSTAR_NSIDE = 128


def angsep(ra, dec, ra0, dec0):
    ra, dec, ra0, dec0 = (np.radians(np.asarray(v, np.float64)) for v in (ra, dec, ra0, dec0))
    c = np.sin(dec) * np.sin(dec0) + np.cos(dec) * np.cos(dec0) * np.cos(ra - ra0)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


@lru_cache(maxsize=1)
def nstar_density_map(nside: int = NSTAR_NSIDE) -> np.ndarray:
    m = hp.read_map(str(GAIA_MAPS / f"{nside:04d}" / f"GAIA_nstar_faint_NSIDE_{nside:05d}.fits"), dtype=np.float64)
    return m / hp.nside2pixarea(nside, degrees=True)


def keep(ra, dec) -> np.ndarray:
    """True outside the LMC / SMC discs and the high stellar-density pixels."""
    ra, dec = np.asarray(ra, np.float64), np.asarray(dec, np.float64)
    ok = np.ones(ra.shape, bool)
    for ra0, dec0, rad in (LMC, SMC):
        near = np.abs(dec - dec0) < rad          # cheap pre-selection
        ok[near] = angsep(ra[near], dec[near], ra0, dec0) > rad
    dens = nstar_density_map()[hp.ang2pix(NSTAR_NSIDE, ra, dec, lonlat=True)]
    return ok & (dens <= NSTAR_MAX)
