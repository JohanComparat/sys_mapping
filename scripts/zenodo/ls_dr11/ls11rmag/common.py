"""Paths, configuration and the summary-table cuts shared by the scripts.

The region / star cuts of the summary table are defined once, in ``cc/make_summary_bgsr21.py``
(the script run on CC); they are imported from there so that galaxies and randoms use the same
numbers.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MSL = Path(os.environ.get("MSL_REPO", REPO))          # config/ of make-sample-ls11, copied in this folder
DR11 = Path(os.environ.get("LS11_DIR", Path.home() / "data" / "legacysurvey" / "dr11")) / "south"
SUMMARY = DR11 / "bgsr21" / "summary" / "LS11_bgsr21_summary.fits"
RUN = Path(os.environ.get("LS11_RUN", DR11 / "bgsr21s"))          # products of this analysis
RANDOM_FILES = [DR11 / "randoms" / "randoms-south-1-0.fits"]
GAIA_MAPS = Path(os.environ.get("LS11_GAIA_MAPS", Path.home() / "data" / "legacysurvey" / "dr10" / "systematics"))
SWEEP_LIST = REPO / "config" / "bgsr21_sweeps.txt"
PARENT_CONFIG = MSL / "config" / "bgs_r21_dr10bits.yaml"


def _load_cc_module():
    spec = importlib.util.spec_from_file_location("make_summary_bgsr21", REPO / "cc" / "make_summary_bgsr21.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cc = _load_cc_module()
DEC_MIN, ABS_B_MIN, EBV_MAX = cc.DEC_MIN, cc.ABS_B_MIN, cc.EBV_MAX
galactic_b = cc.galactic_b


def region_mask(ra, dec, ebv) -> np.ndarray:
    """Dec >= -85, |b| >= 20, E(B-V) <= 0.15: the cuts added to the bgsr21 footprint."""
    return ((np.asarray(dec) >= DEC_MIN) & (np.abs(galactic_b(ra, dec)) >= ABS_B_MIN)
            & (np.asarray(ebv) <= EBV_MAX))


def parent_config() -> dict:
    from ls11samples.config import load_config
    return load_config(PARENT_CONFIG)


def sweep_names() -> list[str]:
    return [s.strip() for s in SWEEP_LIST.read_text().split() if s.strip()]
