"""Circular masks around foreground sources, with radii measured from the data.

This module takes a catalogue of foreground sources (bright stars, galaxy clusters,
large galaxies, X-ray sources), a galaxy catalogue and its randoms, and returns
the radius to mask around each source.
It measures the stacked galaxy density profile around the sources in bins of
magnitude, chooses a radius in each bin with one of three criteria, fits the
radius as a function of magnitude, and builds the circular mask.
The mask gives a veto flag for any list of positions, the unmasked fraction of
each HEALPix pixel and the masked area.

The estimator follows Kitanidis et al. (2020, Sec. 3) and Zhou et al. (2023,
App. D): the density of galaxies in annuli around the sources, normalised by
the density of randoms in the same annuli, so that the footprint, its edges and
the other masks cancel.
All geometry uses ``scipy.spatial.cKDTree`` on unit vectors and ``healpy``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

import healpy as hp
import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "radec_to_xyz",
    "arcsec_to_chord",
    "angular_separation",
    "RadialProfile",
    "stacked_radial_profile",
    "radial_profiles_by_magnitude",
    "radius_threshold",
    "radius_asymmetric",
    "radius_significance",
    "radius_threshold_significant",
    "RADIUS_METHODS",
    "choose_radii",
    "RadiusRelation",
    "fit_radius_magnitude",
    "REFERENCE_RELATIONS",
    "CircularMask",
]

_ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def radec_to_xyz(ra, dec) -> np.ndarray:
    """Return the unit vectors of equatorial positions, shape ``(n, 3)``.

    Parameters
    ----------
    ra, dec : array_like
        Right ascension and declination in degrees.

    Examples
    --------
    >>> from sys_mapping.masks import radec_to_xyz
    >>> radec_to_xyz([0.0, 90.0], [0.0, 0.0]).round(12)
    array([[1., 0., 0.],
           [0., 1., 0.]])
    """
    ra = np.deg2rad(np.atleast_1d(np.asarray(ra, dtype=float)))
    dec = np.deg2rad(np.atleast_1d(np.asarray(dec, dtype=float)))
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def arcsec_to_chord(r_arcsec) -> np.ndarray:
    """Return the chord length on the unit sphere of an angle in arcsec.

    The chord of an angle :math:`\\theta` is :math:`2\\sin(\\theta/2)`.
    A k-d tree on unit vectors counts pairs within a chord.

    Examples
    --------
    >>> from sys_mapping.masks import arcsec_to_chord
    >>> float(arcsec_to_chord(3600.0 * 60.0).round(12))
    1.0
    """
    theta = np.asarray(r_arcsec, dtype=float) * _ARCSEC_TO_RAD
    return 2.0 * np.sin(0.5 * theta)


def angular_separation(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Return the great-circle separation in degrees (haversine formula).

    Examples
    --------
    >>> from sys_mapping.masks import angular_separation
    >>> float(angular_separation(10.0, 0.0, 10.0, 1.0).round(12))
    1.0
    """
    ra1, dec1, ra2, dec2 = (np.deg2rad(np.asarray(x, dtype=float))
                            for x in (ra1, dec1, ra2, dec2))
    s = (np.sin(0.5 * (dec2 - dec1)) ** 2
         + np.cos(dec1) * np.cos(dec2) * np.sin(0.5 * (ra2 - ra1)) ** 2)
    return np.rad2deg(2.0 * np.arcsin(np.sqrt(np.clip(s, 0.0, 1.0))))


# --------------------------------------------------------------------------
# Stacked radial profiles
# --------------------------------------------------------------------------


@dataclass
class RadialProfile:
    """Stacked density contrast of galaxies around a set of sources.

    Parameters
    ----------
    edges : (n_r + 1,) annulus edges in arcsec
    r_mid : (n_r,) geometric centre of each annulus in arcsec
    dd, dr : (n_r,) weighted galaxy and random counts in each annulus, summed
        over the sources
    n_gal, n_ran : total weights of the galaxies and of the randoms
    n_src : number of sources stacked
    delta : (n_r,) density contrast :math:`\\delta(r)`, NaN where an annulus
        holds no random
    sigma : (n_r,) uncertainty of ``delta``: jackknife when patches were used,
        Poisson otherwise
    delta_jk : (K, n_r) leave-one-patch-out contrasts, or ``None``
    cov : (n_r, n_r) jackknife covariance, or ``None``
    mag_lo, mag_hi, mag_med : magnitude range and median of the sources
        (NaN when not binned in magnitude)
    meta : free-form dictionary
    """

    edges: np.ndarray
    r_mid: np.ndarray
    dd: np.ndarray
    dr: np.ndarray
    n_gal: float
    n_ran: float
    n_src: int
    delta: np.ndarray
    sigma: np.ndarray
    delta_jk: np.ndarray | None = None
    cov: np.ndarray | None = None
    mag_lo: float = np.nan
    mag_hi: float = np.nan
    mag_med: float = np.nan
    meta: dict = field(default_factory=dict)


def _patch_labels(xyz: np.ndarray, n_patches: int) -> np.ndarray:
    """Split sources into ``n_patches`` compact groups of equal size.

    Sources are sorted along the NESTED HEALPix curve at N_side 1024, whose
    consecutive pixels are close on the sky, and cut into equal-count groups.
    """
    n = len(xyz)
    k = int(max(1, min(n_patches, n)))
    pix = hp.vec2pix(1024, xyz[:, 0], xyz[:, 1], xyz[:, 2], nest=True)
    order = np.argsort(pix, kind="stable")
    labels = np.empty(n, dtype=int)
    labels[order] = (np.arange(n) * k) // max(n, 1)
    return labels


class _PairCounter:
    """Galaxy and random trees, built once and queried for many source sets."""

    def __init__(self, gal_xyz, ran_xyz, gal_w=None, ran_w=None):
        self.gal_tree = cKDTree(gal_xyz)
        self.ran_tree = cKDTree(ran_xyz)
        self.gal_w = None if gal_w is None else np.asarray(gal_w, dtype=float)
        self.ran_w = None if ran_w is None else np.asarray(ran_w, dtype=float)
        self.n_gal = float(len(gal_xyz) if gal_w is None else np.sum(gal_w))
        self.n_ran = float(len(ran_xyz) if ran_w is None else np.sum(ran_w))

    def _annulus_counts(self, src_xyz, chords, other, w_other):
        src_tree = cKDTree(src_xyz)
        weights = None if w_other is None else (None, w_other)
        cum = src_tree.count_neighbors(other, chords, weights=weights,
                                       cumulative=True)
        return np.diff(np.asarray(cum, dtype=float))

    def profile(self, src_xyz, edges, n_patches=None, normalisation="global",
                n_outer=2) -> RadialProfile:
        edges = np.asarray(edges, dtype=float)
        chords = arcsec_to_chord(edges)
        n_r = len(edges) - 1
        r_mid = np.sqrt(edges[:-1] * edges[1:])
        n_src = len(src_xyz)
        if n_src == 0:
            nan = np.full(n_r, np.nan)
            return RadialProfile(edges, r_mid, np.zeros(n_r), np.zeros(n_r),
                                 self.n_gal, self.n_ran, 0, nan, nan.copy())

        if n_patches is not None and n_patches >= 2 and n_src >= 2:
            labels = _patch_labels(src_xyz, n_patches)
            k = labels.max() + 1
            dd_p = np.zeros((k, n_r))
            dr_p = np.zeros((k, n_r))
            for p in range(k):
                sel = labels == p
                dd_p[p] = self._annulus_counts(src_xyz[sel], chords,
                                               self.gal_tree, self.gal_w)
                dr_p[p] = self._annulus_counts(src_xyz[sel], chords,
                                               self.ran_tree, self.ran_w)
            dd, dr = dd_p.sum(0), dr_p.sum(0)
        else:
            k = 1
            dd = self._annulus_counts(src_xyz, chords, self.gal_tree, self.gal_w)
            dr = self._annulus_counts(src_xyz, chords, self.ran_tree, self.ran_w)

        def norm(dd_, dr_):
            if normalisation == "global":
                return self.n_ran / self.n_gal
            if normalisation == "outer":
                d = np.sum(dd_[-n_outer:])
                return np.sum(dr_[-n_outer:]) / d if d > 0 else np.nan
            raise ValueError(f"unknown normalisation {normalisation!r}")

        with np.errstate(divide="ignore", invalid="ignore"):
            delta = np.where(dr > 0, dd / dr * norm(dd, dr) - 1.0, np.nan)
            sigma = (1.0 + delta) * np.sqrt(1.0 / np.maximum(dd, 1.0)
                                            + 1.0 / np.maximum(dr, 1.0))
        delta_jk = cov = None
        if k >= 2:
            with np.errstate(divide="ignore", invalid="ignore"):
                ddk, drk = dd - dd_p, dr - dr_p
                delta_jk = np.array([
                    np.where(b > 0, a / b * norm(a, b) - 1.0, np.nan)
                    for a, b in zip(ddk, drk)])
            with np.errstate(invalid="ignore"):
                n_ok = np.sum(np.isfinite(delta_jk), axis=0)
                mean = np.nansum(delta_jk, axis=0) / np.maximum(n_ok, 1)
            dev = np.nan_to_num(delta_jk - mean)
            cov = (k - 1) / k * dev.T @ dev
            sigma = np.where(np.isfinite(delta), np.sqrt(np.diag(cov)), np.nan)
        return RadialProfile(edges, r_mid, dd, dr, self.n_gal, self.n_ran,
                             n_src, delta, sigma, delta_jk, cov)


def stacked_radial_profile(
    src_ra, src_dec, gal_ra, gal_dec, ran_ra, ran_dec, r_edges_arcsec,
    gal_w=None, ran_w=None, n_patches: int | None = None,
    exclude: "CircularMask | None" = None,
    normalisation: str = "global", n_outer: int = 2,
) -> RadialProfile:
    """Return the stacked density contrast of galaxies around sources.

    In each annulus :math:`[r_i, r_{i+1}]` the contrast is

    .. math::

        \\delta(r) = \\frac{DD(r)/N_D}{DR(r)/N_R} - 1,

    with :math:`DD` the galaxy counts and :math:`DR` the random counts around
    all sources, and :math:`N_D`, :math:`N_R` the total (weighted) numbers of
    galaxies and randoms (Kitanidis et al. 2020, Sec. 3).
    The randoms carry the footprint and every other mask, so annuli cut by an
    edge are normalised correctly.
    A profile consistent with zero at all radii means no contamination.

    The global normalisation assumes the sources sample the footprint like
    the galaxies.
    Far from the sources the profile then tends to zero, since the excess
    around the other sources is part of :math:`N_D`.
    When the sources sit where the mean galaxy density differs from that of
    the footprint (a sub-region, a depth gradient), the far profile tends to a
    constant instead.
    With ``normalisation="outer"`` the ratio :math:`N_R/N_D` is taken from the
    ``n_outer`` outermost annuli, as Coupon et al. (2018) normalise to an
    outer annulus.
    The outer edge must then lie beyond the contamination.

    Parameters
    ----------
    src_ra, src_dec : source positions in degrees, at the epoch of the galaxy
        catalogue
    gal_ra, gal_dec, ran_ra, ran_dec : galaxy and random positions in degrees
    r_edges_arcsec : increasing annulus edges in arcsec (log-spaced is usual)
    gal_w, ran_w : optional weights (neutral value: 1)
    n_patches : number of jackknife patches of sources; ``None`` gives
        Poisson errors only
    exclude : objects vetoed by this mask are removed from the galaxies and
        the randoms before counting
    normalisation : ``"global"`` (default) or ``"outer"``
    n_outer : number of outer annuli used by ``normalisation="outer"``

    Returns
    -------
    RadialProfile

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping.masks import stacked_radial_profile
    >>> rng = np.random.default_rng(1)
    >>> def box(n):
    ...     return rng.uniform(0, 5, n), np.rad2deg(np.arcsin(rng.uniform(0, np.sin(np.deg2rad(5)), n)))
    >>> gal, ran, src = box(40_000), box(80_000), box(200)
    >>> prof = stacked_radial_profile(*src, *gal, *ran, np.geomspace(30, 1800, 7))
    >>> bool(np.all(np.abs(prof.delta) < 4 * prof.sigma))
    True
    """
    gal_xyz, ran_xyz = radec_to_xyz(gal_ra, gal_dec), radec_to_xyz(ran_ra, ran_dec)
    if exclude is not None:
        kg = ~exclude.veto(gal_ra, gal_dec)
        kr = ~exclude.veto(ran_ra, ran_dec)
        gal_xyz, ran_xyz = gal_xyz[kg], ran_xyz[kr]
        gal_w = None if gal_w is None else np.asarray(gal_w)[kg]
        ran_w = None if ran_w is None else np.asarray(ran_w)[kr]
    counter = _PairCounter(gal_xyz, ran_xyz, gal_w, ran_w)
    return counter.profile(radec_to_xyz(src_ra, src_dec), r_edges_arcsec,
                           n_patches, normalisation, n_outer)


def radial_profiles_by_magnitude(
    src_ra, src_dec, src_mag, gal_ra, gal_dec, ran_ra, ran_dec, r_edges_arcsec,
    mag_edges: Sequence[float] | None = None, n_bins: int | None = None,
    gal_w=None, ran_w=None, n_patches: int | None = None,
    iterative: bool = False, iterative_method: str = "threshold",
    iterative_kwargs: dict | None = None,
    normalisation: str = "global", n_outer: int = 2,
    src_class=None, iterative_min_src: int = 0,
) -> list[RadialProfile]:
    """Return one stacked profile per magnitude bin of the sources, and per class.

    With ``iterative=True`` the bins are processed from bright to faint.
    After each bin, a radius is chosen with ``iterative_method`` and the
    galaxies and randoms within that radius of the bin's sources are removed
    before the fainter bins are measured, so the halo of a bright star does
    not leak into the profile of a fainter neighbour.
    A bin whose radius reaches the outer edge is masked at the outer edge.

    Parameters
    ----------
    src_mag : source magnitudes (any band; Gaia G for stars)
    mag_edges : magnitude bin edges; or
    n_bins : number of bins with equal numbers of sources (Kitanidis et al.
        2020), used when ``mag_edges`` is ``None``
    iterative_method : key of :data:`RADIUS_METHODS`
    iterative_kwargs : keyword arguments of that method
    src_class : one label per source (e.g. a colour bin), optional.
        Each magnitude bin is then profiled once per class present in it.
        With ``iterative=True`` the area at each class's radius is removed
        after the bin, before the fainter bins are measured.
    iterative_min_src : with ``iterative=True``, profiles of fewer sources are
        left out of the exclusion, since noise dominates their radius
        (neutral: 0)
    src_ra, src_dec, gal_ra, gal_dec, ran_ra, ran_dec, r_edges_arcsec, gal_w, ran_w, n_patches, normalisation, n_outer
        as in :func:`stacked_radial_profile`

    Returns
    -------
    list of RadialProfile
        From bright to faint, with ``mag_lo``, ``mag_hi`` and ``mag_med`` set.
        With ``src_class``, the class of each profile is in ``meta["class"]``,
        in the order of first appearance of the labels.
        With ``iterative=True``, ``meta["exclusion_radius"]`` holds the radius
        used for the sources of the profile.
    """
    src_mag = np.asarray(src_mag, dtype=float)
    src_ra, src_dec = np.asarray(src_ra, float), np.asarray(src_dec, float)
    if mag_edges is None:
        if n_bins is None:
            raise ValueError("give mag_edges or n_bins")
        mag_edges = np.quantile(src_mag, np.linspace(0, 1, n_bins + 1))
        mag_edges[-1] = np.nextafter(mag_edges[-1], np.inf)
    mag_edges = np.asarray(mag_edges, dtype=float)
    edges = np.asarray(r_edges_arcsec, dtype=float)
    src_xyz = radec_to_xyz(src_ra, src_dec)
    gal_ra, gal_dec = np.asarray(gal_ra, float), np.asarray(gal_dec, float)
    ran_ra, ran_dec = np.asarray(ran_ra, float), np.asarray(ran_dec, float)
    gal_xyz, ran_xyz = radec_to_xyz(gal_ra, gal_dec), radec_to_xyz(ran_ra, ran_dec)
    keep_g = np.ones(len(gal_xyz), bool)
    keep_r = np.ones(len(ran_xyz), bool)
    gw = None if gal_w is None else np.asarray(gal_w, float)
    rw = None if ran_w is None else np.asarray(ran_w, float)
    method = RADIUS_METHODS[iterative_method]
    kwargs = iterative_kwargs or {}

    def counter():
        return _PairCounter(gal_xyz[keep_g], ran_xyz[keep_r],
                            None if gw is None else gw[keep_g],
                            None if rw is None else rw[keep_r])

    if src_class is None:
        labels = np.zeros(len(src_mag), dtype="<U1")
    else:
        labels = np.asarray(src_class).astype(str)
        if labels.shape != src_mag.shape:
            raise ValueError("src_class must have one label per source")
    classes = list(dict.fromkeys(labels.tolist())) if src_class is not None else [""]

    pc = counter()
    profiles = []
    for lo, hi in zip(mag_edges[:-1], mag_edges[1:]):
        in_bin = (src_mag >= lo) & (src_mag < hi)
        excl_ra, excl_dec, excl_r = [], [], []
        for cls in classes:
            sel = in_bin & (labels == cls)
            if src_class is not None and not sel.any():
                continue
            prof = pc.profile(src_xyz[sel], edges, n_patches, normalisation, n_outer)
            prof.mag_lo, prof.mag_hi = float(lo), float(hi)
            prof.mag_med = float(np.median(src_mag[sel])) if sel.any() else np.nan
            if src_class is not None:
                prof.meta["class"] = cls
            if iterative and sel.sum() >= max(iterative_min_src, 1):
                r = method(prof, **kwargs)[0]
                if not np.isfinite(r):
                    r = edges[-1]
                prof.meta["exclusion_radius"] = float(r)
                if r > 0:
                    excl_ra.append(src_ra[sel])
                    excl_dec.append(src_dec[sel])
                    excl_r.append(np.full(sel.sum(), r))
            profiles.append(prof)
        if excl_r:
            mask = CircularMask(np.concatenate(excl_ra), np.concatenate(excl_dec),
                                np.concatenate(excl_r))
            keep_g &= ~mask.veto(gal_ra, gal_dec)
            keep_r &= ~mask.veto(ran_ra, ran_dec)
            pc = counter()
    return profiles


# --------------------------------------------------------------------------
# Radius criteria
# --------------------------------------------------------------------------


def _outermost_crossing(r_mid, excess) -> tuple[float, bool]:
    """Radius beyond which ``excess <= 0`` everywhere.

    ``excess`` is positive where an annulus violates the criterion; NaN counts
    as no violation.
    The radius is where ``excess`` crosses zero between the outermost
    violating annulus and the next one, interpolated linearly in log r.
    Returns ``(radius, reached_outer_edge)``; the radius is 0 when nothing
    violates and NaN when the outermost annulus violates.
    """
    viol = np.nan_to_num(excess, nan=-1.0) > 0
    if not viol.any():
        return 0.0, False
    k = int(np.flatnonzero(viol)[-1])
    if k == len(r_mid) - 1:
        return np.nan, True
    e0 = excess[k]
    e1 = excess[k + 1] if np.isfinite(excess[k + 1]) else 0.0
    x0, x1 = np.log10(r_mid[k]), np.log10(r_mid[k + 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = e0 / (e0 - e1) if e0 != e1 else 1.0
    frac = float(np.clip(frac, 0.0, 1.0)) if np.isfinite(frac) else 1.0
    return float(10 ** (x0 + frac * (x1 - x0))), False


def _with_jackknife(profile: RadialProfile, excess_fn) -> tuple[float, float, bool]:
    r, flag = _outermost_crossing(profile.r_mid, excess_fn(profile.delta,
                                                           profile.sigma))
    err = np.nan
    if profile.delta_jk is not None and np.isfinite(r):
        rk = np.array([_outermost_crossing(profile.r_mid,
                                           excess_fn(d, profile.sigma))[0]
                       for d in profile.delta_jk])
        if np.all(np.isfinite(rk)):
            k = len(rk)
            err = float(np.sqrt((k - 1) / k * np.sum((rk - rk.mean()) ** 2)))
    return r, err, flag


def radius_threshold(profile: RadialProfile, eps: float = 0.10):
    """Return the radius beyond which :math:`|\\delta(r)| \\le \\varepsilon`.

    This is the criterion of Zhou et al. (2023, App. D), with
    :math:`\\varepsilon = 0.10`.
    It catches over- and under-densities alike.

    Returns
    -------
    radius : float  in arcsec; 0 when no annulus violates; NaN when the
        outermost annulus violates (the outer edge is too small)
    radius_err : float  jackknife uncertainty, NaN without patches
    flag : bool  True when the outermost annulus violates

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping.masks import RadialProfile, radius_threshold
    >>> r = np.array([10., 20., 40., 80.])
    >>> d = np.array([0.5, 0.3, 0.0, 0.0])
    >>> prof = RadialProfile(None, r, None, None, 1, 1, 1, d, np.full(4, .01))
    >>> round(radius_threshold(prof)[0], 2)
    31.75
    """
    return _with_jackknife(profile, lambda d, s: np.abs(d) - eps)


def radius_asymmetric(profile: RadialProfile, eps_over: float = 0.05,
                      eps_under: float = 0.15):
    """Return the radius beyond which :math:`-\\varepsilon_- \\le \\delta \\le \\varepsilon_+`.

    Lopez et al. (2025) use :math:`\\varepsilon_+ = 0.05` for the excess and
    :math:`\\varepsilon_- = 0.15` for the deficit, the defaults here.
    Returns ``(radius, radius_err, flag)`` as :func:`radius_threshold`.
    """
    return _with_jackknife(
        profile, lambda d, s: np.maximum(d - eps_over, -d - eps_under))


def radius_significance(profile: RadialProfile, nsigma: float = 3.0):
    """Return the radius beyond which :math:`|\\delta| \\le n_\\sigma\\,\\sigma`.

    The radius grows with the size of the catalogue, since smaller residuals
    become significant.
    Returns ``(radius, radius_err, flag)`` as :func:`radius_threshold`.
    """
    def excess(d, s):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.abs(d) / s - nsigma

    return _with_jackknife(profile, excess)


def radius_threshold_significant(profile: RadialProfile, eps: float = 0.10,
                                 nsigma: float = 3.0):
    """Return the radius beyond which :math:`|\\delta| \\le \\max(\\varepsilon, n_\\sigma\\,\\sigma)`.

    An annulus violates when its contrast exceeds the threshold of
    :func:`radius_threshold` and is also significant.
    Annuli where the threshold is crossed by noise alone, in a sparse sample
    or a small region, then leave the radius unchanged.
    Returns ``(radius, radius_err, flag)`` as :func:`radius_threshold`.

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping.masks import RadialProfile, radius_threshold_significant
    >>> r = np.array([10.0, 20.0, 40.0, 80.0])
    >>> p = RadialProfile(np.r_[7.0, 14, 28, 56, 112], r, r, r, 1.0, 1.0, 1,
    ...                   np.array([0.5, 0.3, 0.2, 0.0]), np.array([0.05, 0.05, 0.1, 0.05]))
    >>> round(radius_threshold_significant(p)[0], 2)  # the 0.2 at 40" is 2 sigma only
    30.31
    """
    def excess(d, s):
        return np.abs(d) - np.maximum(eps, nsigma * s)

    return _with_jackknife(profile, excess)


RADIUS_METHODS: dict[str, Callable] = {
    "threshold": radius_threshold,
    "asymmetric": radius_asymmetric,
    "significance": radius_significance,
    "threshold_significant": radius_threshold_significant,
}
"""The radius criteria, by name."""


def choose_radii(profiles: Sequence[RadialProfile],
                 methods: Sequence[str] = ("threshold", "asymmetric",
                                           "significance"),
                 method_kwargs: dict[str, dict] | None = None):
    """Return a table of radii, one row per profile, one column per method.

    Parameters
    ----------
    profiles : output of :func:`radial_profiles_by_magnitude`
    methods : keys of :data:`RADIUS_METHODS`
    method_kwargs : per-method keyword arguments, e.g.
        ``{"threshold": {"eps": 0.05}}``

    Returns
    -------
    astropy.table.Table
        Columns ``mag_lo``, ``mag_hi``, ``mag_med``, ``n_src``, ``class``
        (when the profiles carry one) and, per
        method, ``R_<method>`` and ``R_<method>_err`` (arcsec) and
        ``flag_<method>`` (True when the outer edge is too small).
    """
    from astropy.table import Table

    method_kwargs = method_kwargs or {}
    tab = Table()
    tab["mag_lo"] = [p.mag_lo for p in profiles]
    tab["mag_hi"] = [p.mag_hi for p in profiles]
    tab["mag_med"] = [p.mag_med for p in profiles]
    tab["n_src"] = [p.n_src for p in profiles]
    if any("class" in p.meta for p in profiles):
        tab["class"] = [str(p.meta.get("class", "")) for p in profiles]
    for m in methods:
        fn = RADIUS_METHODS[m]
        out = [fn(p, **method_kwargs.get(m, {})) if p.n_src > 0
               else (np.nan, np.nan, False) for p in profiles]
        tab[f"R_{m}"] = [o[0] for o in out]
        tab[f"R_{m}_err"] = [o[1] for o in out]
        tab[f"flag_{m}"] = [o[2] for o in out]
    return tab


# --------------------------------------------------------------------------
# Radius-magnitude relations
# --------------------------------------------------------------------------


@dataclass
class RadiusRelation:
    """Masking radius in arcsec as a function of magnitude.

    Parameters
    ----------
    form : ``"loglinear"``, ``"broken"``, ``"nodes"`` or ``"callable"``
    params : parameters of the form (see :func:`fit_radius_magnitude`)
    cov : covariance of the fitted parameters, or ``None``
    r_min, r_max : floor and cap of the radius in arcsec (neutral: 0, inf)
    reference : where the relation comes from
    """

    form: str
    params: dict
    cov: np.ndarray | None = None
    r_min: float = 0.0
    r_max: float = np.inf
    reference: str = ""
    func: Callable | None = None

    def log10_radius(self, mag) -> np.ndarray:
        m = np.asarray(mag, dtype=float)
        p = self.params
        if self.form == "loglinear":
            return p["a"] + p["b"] * m
        if self.form == "broken":
            x = m - p["m_break"]
            return p["a"] + p["b_bright"] * np.minimum(x, 0) + p["b_faint"] * np.maximum(x, 0)
        if self.form == "nodes":
            return np.interp(m, p["mag"], np.log10(p["radius"]))
        if self.form == "callable":
            return np.log10(self.func(m))
        raise ValueError(f"unknown form {self.form!r}")

    def __call__(self, mag) -> np.ndarray:
        return np.clip(10 ** self.log10_radius(mag), self.r_min, self.r_max)

    def to_dict(self) -> dict:
        """Return a JSON-serialisable description (not for ``callable``)."""
        params = {k: (np.asarray(v).tolist()) for k, v in self.params.items()}
        return {"form": self.form, "params": params,
                "cov": None if self.cov is None else np.asarray(self.cov).tolist(),
                "r_min": self.r_min,
                "r_max": None if np.isinf(self.r_max) else self.r_max,
                "reference": self.reference}

    @classmethod
    def from_dict(cls, d: dict) -> "RadiusRelation":
        params = {k: (np.asarray(v) if isinstance(v, list) else v)
                  for k, v in d["params"].items()}
        cov = None if d.get("cov") is None else np.asarray(d["cov"])
        r_max = np.inf if d.get("r_max") is None else d["r_max"]
        return cls(d["form"], params, cov, d.get("r_min", 0.0), r_max,
                   d.get("reference", ""))


def _wls(X, y, w, known_errors):
    """Weighted least squares; without known errors the scatter sets the covariance."""
    W = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(X * W, y * W[:, 0], rcond=None)
    res = y - X @ coef
    chi2 = float(np.sum(w * res ** 2))
    dof = max(len(y) - X.shape[1], 1)
    scale = max(chi2 / dof, 1.0) if known_errors else chi2 / dof
    cov = np.linalg.pinv((X * W).T @ (X * W)) * scale
    return coef, cov, chi2


def fit_radius_magnitude(mag, radius, radius_err=None, form: str = "loglinear",
                         m_break: float | None = None, r_min: float = 0.0,
                         r_max: float = np.inf) -> RadiusRelation:
    """Fit the masking radius as a function of magnitude.

    The forms are, with :math:`R` in arcsec,

    * ``"loglinear"``: :math:`\\log_{10} R = a + b\\,m`, as the Legacy
      Surveys relation :math:`R = 1630 \\times 1.396^{-G}`, i.e.
      :math:`a = 3.212`, :math:`b = -0.145`;
    * ``"broken"``: two slopes meeting at :math:`m_{\\rm b}`,
      :math:`\\log_{10} R = a + b_{\\rm bright}\\min(m - m_{\\rm b}, 0)
      + b_{\\rm faint}\\max(m - m_{\\rm b}, 0)`, as the HSC relation of
      Coupon et al. (2018) breaks at G = 9, and with ``m_break=None`` the
      break is chosen on a grid by least :math:`\\chi^2`;
    * ``"nodes"``: linear interpolation of :math:`\\log_{10} R` between the
      measured points, as in Zhou et al. (2023, App. D), constant beyond them.

    Bins with no radius (0, no contamination) or no finite radius are left out.
    The least-squares fit is weighted by :math:`(R \\ln 10/\\sigma_R)^2` when
    ``radius_err`` is given.
    The parameter covariance is then scaled by the reduced :math:`\\chi^2`
    when it exceeds one.
    Without ``radius_err``, the covariance comes from the scatter of the
    residuals in :math:`\\log_{10} R`.

    Parameters
    ----------
    mag, radius : bin magnitudes and radii (arcsec)
    radius_err : uncertainties of the radii (arcsec), optional
    form : ``"loglinear"``, ``"broken"`` or ``"nodes"``
    m_break : break magnitude of ``"broken"``
    r_min, r_max : floor and cap applied when the relation is evaluated

    Returns
    -------
    RadiusRelation

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping.masks import fit_radius_magnitude
    >>> g = np.arange(8.0, 16.0)
    >>> rel = fit_radius_magnitude(g, 1630 * 1.396 ** -g)
    >>> round(rel.params["a"], 3), round(rel.params["b"], 3)
    (3.212, -0.145)
    """
    mag = np.asarray(mag, dtype=float)
    radius = np.asarray(radius, dtype=float)
    ok = np.isfinite(radius) & (radius > 0) & np.isfinite(mag)
    if radius_err is not None:
        radius_err = np.asarray(radius_err, dtype=float)
        ok &= np.isfinite(radius_err) & (radius_err > 0)
    m, y = mag[ok], np.log10(radius[ok])
    known = radius_err is not None
    w = (np.ones_like(y) if radius_err is None
         else (radius[ok] * np.log(10) / radius_err[ok]) ** 2)
    if form == "nodes":
        order = np.argsort(m)
        return RadiusRelation("nodes", {"mag": m[order],
                                        "radius": radius[ok][order]},
                              None, r_min, r_max)
    if form == "loglinear":
        if len(y) < 2:
            raise ValueError("loglinear fit needs at least two radii")
        coef, cov, _ = _wls(np.column_stack([np.ones_like(m), m]), y, w, known)
        return RadiusRelation("loglinear", {"a": float(coef[0]),
                                            "b": float(coef[1])},
                              cov, r_min, r_max)
    if form == "broken":
        if len(y) < 4:
            raise ValueError("broken fit needs at least four radii")

        def design(mb):
            x = m - mb
            return np.column_stack([np.ones_like(m), np.minimum(x, 0),
                                    np.maximum(x, 0)])

        if m_break is None:
            grid = np.linspace(np.sort(m)[1], np.sort(m)[-2], 41)
            chi2 = [_wls(design(mb), y, w, known)[2] for mb in grid]
            m_break = float(grid[int(np.argmin(chi2))])
        coef, cov, _ = _wls(design(m_break), y, w, known)
        return RadiusRelation("broken", {"a": float(coef[0]),
                                         "b_bright": float(coef[1]),
                                         "b_faint": float(coef[2]),
                                         "m_break": float(m_break)},
                              cov, r_min, r_max)
    raise ValueError(f"unknown form {form!r}")


_ZHOU_LRG_SOUTH_G = np.array([4, 9, 10, 10.5, 11.5, 12, 12.5, 13.5, 14, 14.5,
                              15, 15.5, 16, 17, 18], dtype=float)
_ZHOU_LRG_SOUTH_R = np.array([429, 81, 58, 36.8, 26.4, 25.3, 21.4, 15.3, 13.7,
                              13.6, 12.0, 11.1, 9.8, 7.0, 5.0])

REFERENCE_RELATIONS: dict[str, RadiusRelation] = {
    "legacypipe_medium": RadiusRelation(
        "loglinear", {"a": float(np.log10(1630.0)), "b": float(-np.log10(1.396))},
        reference="Legacy Surveys MEDIUM, R = 1630 x 1.396^-G arcsec "
                  "(legacypipe reference.py, mask_radius_for_mag)"),
    "legacypipe_bright": RadiusRelation(
        "loglinear", {"a": float(np.log10(815.0)), "b": float(-np.log10(1.396))},
        reference="Legacy Surveys BRIGHT, half the MEDIUM radius, G < 13"),
    "hsc_arcturus": RadiusRelation(
        "callable", {},
        func=lambda g: np.where(g < 9, 708.9 * np.exp(-g / 8.41),
                                694.7 * np.exp(-g / 4.04)),
        reference="HSC Arcturus masks, Coupon et al. (2018)"),
    "eboss_gaia": RadiusRelation(
        "loglinear", {"a": 2.32, "b": -0.07},
        reference="eBOSS ELG Gaia mask, Raichoor et al. (2021)"),
    "desi_lrg_south": RadiusRelation(
        "nodes", {"mag": _ZHOU_LRG_SOUTH_G, "radius": _ZHOU_LRG_SOUTH_R},
        reference="DESI LRG Gaia mask (South), Zhou et al. (2023, App. D, Fig. 20); "
                  "approximate nodes for comparison, the mask itself uses the "
                  "radius_south column of the DESI reference star catalogue"),
}
"""Published radius-magnitude relations for Gaia stars, in arcsec of G."""


# --------------------------------------------------------------------------
# Circular masks
# --------------------------------------------------------------------------


@dataclass
class CircularMask:
    """A union of circles on the sky.

    Parameters
    ----------
    ra, dec : centres in degrees
    radius_arcsec : radii in arcsec
    mag : magnitudes of the sources, optional
    meta : JSON-serialisable description (relation, epoch, catalogue)
    """

    ra: np.ndarray
    dec: np.ndarray
    radius_arcsec: np.ndarray
    mag: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.ra = np.atleast_1d(np.asarray(self.ra, dtype=float))
        self.dec = np.atleast_1d(np.asarray(self.dec, dtype=float))
        self.radius_arcsec = np.broadcast_to(
            np.asarray(self.radius_arcsec, dtype=float), self.ra.shape).copy()
        if self.mag is not None:
            self.mag = np.atleast_1d(np.asarray(self.mag, dtype=float))

    def __len__(self) -> int:
        return len(self.ra)

    @classmethod
    def from_catalogue(cls, ra, dec, mag, relation,
                       mag_max: float | None = None,
                       mag_min: float | None = None,
                       meta: dict | None = None,
                       src_class=None) -> "CircularMask":
        """Return the mask of the sources with ``mag_min <= mag < mag_max``.

        Parameters
        ----------
        ra, dec : centres in degrees
        mag : magnitudes of the sources
        relation : callable giving the radius in arcsec from the magnitude, or
            a dict ``{class: callable}`` used with ``src_class``
        mag_max, mag_min : magnitude range of the masked sources (``None``: open)
        meta : description stored with the mask
        src_class : one label per source, required when ``relation`` is a dict;
            sources whose class has no relation get no circle
        """
        ra, dec, mag = (np.asarray(x, dtype=float) for x in (ra, dec, mag))
        sel = np.isfinite(mag)
        if mag_max is not None:
            sel &= mag < mag_max
        if mag_min is not None:
            sel &= mag >= mag_min
        meta = dict(meta or {})
        meta.setdefault("mag_max", mag_max)
        if isinstance(relation, dict):
            if src_class is None:
                raise ValueError("a dict of relations needs src_class")
            labels = np.asarray(src_class).astype(str)
            sel &= np.isin(labels, list(relation))
            radius = np.zeros(len(mag))
            for key, rel in relation.items():
                k = sel & (labels == key)
                radius[k] = rel(mag[k])
            meta.setdefault("relation", {key: rel.to_dict() for key, rel in relation.items()
                                         if isinstance(rel, RadiusRelation) and rel.form != "callable"})
            return cls(ra[sel], dec[sel], radius[sel], mag[sel], meta)
        if isinstance(relation, RadiusRelation) and relation.form != "callable":
            meta.setdefault("relation", relation.to_dict())
        return cls(ra[sel], dec[sel], relation(mag[sel]), mag[sel], meta)

    def subset(self, sel) -> "CircularMask":
        """Return the mask restricted to the circles selected by ``sel``."""
        return CircularMask(self.ra[sel], self.dec[sel], self.radius_arcsec[sel],
                            None if self.mag is None else self.mag[sel],
                            dict(self.meta))

    @staticmethod
    def union(*masks: "CircularMask") -> "CircularMask":
        """Return the union of several masks."""
        mags = [m.mag if m.mag is not None else np.full(len(m), np.nan)
                for m in masks]
        return CircularMask(np.concatenate([m.ra for m in masks]),
                            np.concatenate([m.dec for m in masks]),
                            np.concatenate([m.radius_arcsec for m in masks]),
                            np.concatenate(mags),
                            {"union": [m.meta for m in masks]})

    def veto(self, ra, dec, chunk: int = 100_000) -> np.ndarray:
        """Return True for the positions inside at least one circle.

        The test is exact, on the chord distance on the unit sphere.
        The circles are processed in chunks of ``chunk`` to bound memory.

        Examples
        --------
        >>> from sys_mapping.masks import CircularMask
        >>> m = CircularMask([10.0], [0.0], [3600.0])
        >>> m.veto([10.0, 10.0, 12.0], [0.5, 0.0, 0.0]).tolist()
        [True, True, False]
        """
        ra = np.atleast_1d(np.asarray(ra, dtype=float))
        out = np.zeros(len(ra), dtype=bool)
        good = self.radius_arcsec > 0
        if len(ra) == 0 or not good.any():
            return out
        tree = cKDTree(radec_to_xyz(ra, dec))
        cx = radec_to_xyz(self.ra[good], self.dec[good])
        chords = arcsec_to_chord(self.radius_arcsec[good])
        for i in range(0, len(cx), chunk):
            hits = tree.query_ball_point(cx[i:i + chunk], chords[i:i + chunk],
                                         return_sorted=False)
            idx = [np.asarray(h, dtype=np.intp) for h in hits if len(h)]
            if idx:
                out[np.concatenate(idx)] = True
        return out

    def _disc_hits(self, nside_sub: int):
        """NESTED sub-pixels whose centres lie in each circle, with the circle index."""
        good = np.flatnonzero(self.radius_arcsec > 0)
        if len(good) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        vec = radec_to_xyz(self.ra[good], self.dec[good])
        rad = self.radius_arcsec[good] * _ARCSEC_TO_RAD
        pix, who = [], []
        for j, (v, r) in enumerate(zip(vec, rad)):
            p = hp.query_disc(nside_sub, v, r, inclusive=False, nest=True)
            if len(p):
                pix.append(p)
                who.append(np.full(len(p), good[j]))
        if not pix:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(pix), np.concatenate(who)

    def healpix_fraction(self, nside: int, nside_sub: int | None = None,
                         footprint: np.ndarray | None = None) -> np.ndarray:
        """Return the unmasked fraction of each HEALPix pixel (RING order).

        Each pixel is divided into ``(nside_sub/nside)**2`` sub-pixels.
        A sub-pixel is masked when its centre lies in a circle.
        Circles smaller than a sub-pixel are missed, so ``nside_sub`` should
        resolve the smallest radius (N_side 16384 has 12.9 arcsec pixels).

        Parameters
        ----------
        nside : output N_side
        nside_sub : sub-pixel N_side, a power-of-two multiple of ``nside``
            (default ``16 * nside``)
        footprint : boolean RING map at ``nside``; pixels outside are set to
            ``healpy.UNSEEN``

        Examples
        --------
        >>> import numpy as np, healpy as hp
        >>> from sys_mapping.masks import CircularMask
        >>> m = CircularMask([45.0], [30.0], [2 * 3600.0])
        >>> f = m.healpix_fraction(64, 1024)
        >>> lost = np.sum(1 - f) * hp.nside2pixarea(64, degrees=True)
        >>> bool(abs(lost / (np.pi * 4) - 1) < 0.01)
        True
        """
        nside_sub = 16 * nside if nside_sub is None else int(nside_sub)
        ratio = nside_sub // nside
        if ratio < 1 or nside_sub != ratio * nside or ratio & (ratio - 1):
            raise ValueError("nside_sub must be a power-of-two multiple of nside")
        pix, _ = self._disc_hits(nside_sub)
        pix = np.unique(pix)
        parent = pix // (ratio * ratio)
        n_masked = np.bincount(parent, minlength=hp.nside2npix(nside))
        frac_nest = 1.0 - n_masked / float(ratio * ratio)
        frac = hp.reorder(frac_nest, n2r=True)
        if footprint is not None:
            frac = np.where(np.asarray(footprint, bool), frac, hp.UNSEEN)
        return frac

    def area(self, nside_sub: int = 16384) -> float:
        """Return the area of the union of the circles in deg²."""
        pix, _ = self._disc_hits(nside_sub)
        return len(np.unique(pix)) * hp.nside2pixarea(nside_sub, degrees=True)

    def area_vs_mag_max(self, mag_grid, nside_sub: int = 16384) -> np.ndarray:
        """Return the masked area (deg²) of the circles with ``mag < m``, for each ``m``.

        A sub-pixel covered by several circles counts once, at the brightest
        magnitude covering it.
        """
        if self.mag is None:
            raise ValueError("the mask carries no magnitudes")
        pix, who = self._disc_hits(nside_sub)
        grid = np.asarray(mag_grid, dtype=float)
        if len(pix) == 0:
            return np.zeros(len(grid))
        order = np.lexsort((self.mag[who], pix))
        pix, mags = pix[order], self.mag[who][order]
        first = np.r_[True, pix[1:] != pix[:-1]]
        min_mag = np.sort(mags[first])
        return (np.searchsorted(min_mag, grid, side="left")
                * hp.nside2pixarea(nside_sub, degrees=True))

    def write(self, path: str, overwrite: bool = False) -> None:
        """Write the circles to a FITS table with the description in the header."""
        from astropy.table import Table

        t = Table()
        t["RA"] = self.ra
        t["DEC"] = self.dec
        t["RADIUS_ARCSEC"] = self.radius_arcsec
        if self.mag is not None:
            t["MAG"] = self.mag
        t.meta["MASKMETA"] = json.dumps(self.meta, default=_json_default)
        t.write(path, overwrite=overwrite)

    @classmethod
    def read(cls, path: str) -> "CircularMask":
        """Read a mask written by :meth:`write`."""
        from astropy.table import Table

        t = Table.read(path)
        meta = json.loads(t.meta.get("MASKMETA", "{}"))
        mag = np.asarray(t["MAG"]) if "MAG" in t.colnames else None
        return cls(np.asarray(t["RA"]), np.asarray(t["DEC"]),
                   np.asarray(t["RADIUS_ARCSEC"]), mag, meta)

    def to_mangle(self, path: str) -> None:
        """Write the circles as a mangle polygon file, one single-cap polygon each.

        A cap is the unit vector of the centre and :math:`1 - \\cos\\theta`, with
        :math:`\\theta` the radius (Hamilton & Tegmark 2004, Sec. 2).
        The file is neither pixelised nor balkanised, so overlapping circles
        stay separate polygons.
        ``pymangle.Mangle`` reads it.

        Examples
        --------
        >>> import os, tempfile
        >>> from sys_mapping.masks import CircularMask
        >>> path = os.path.join(tempfile.mkdtemp(), "m.ply")
        >>> CircularMask([10.0, 20.0], [0.0, 5.0], [60.0, 120.0]).to_mangle(path)
        >>> CircularMask.from_mangle(path).radius_arcsec.round(6).tolist()
        [60.0, 120.0]
        """
        good = np.flatnonzero(self.radius_arcsec > 0)
        xyz = radec_to_xyz(self.ra[good], self.dec[good])
        cm = 1.0 - np.cos(self.radius_arcsec[good] * _ARCSEC_TO_RAD)
        lines = [f"{len(good)} polygons"]
        for i, (v, c) in enumerate(zip(xyz, cm)):
            lines.append(f"polygon {i} ( 1 caps, 1 weight, 0 pixel, "
                         f"{2 * np.pi * c:.15g} str):")
            lines.append(f" {v[0]:.16f} {v[1]:.16f} {v[2]:.16f} {c:.16g}")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    @classmethod
    def from_mangle(cls, path: str) -> "CircularMask":
        """Read the circles of a mangle polygon file.

        Each polygon id gives one circle, its first cap with a positive
        :math:`1 - \\cos\\theta`.
        The pieces of a pixelised file share the id and the first cap, the
        other caps being pixel boundaries, so they merge back into one circle.
        Polygons whose first cap is a complement (negative value) are skipped
        and counted in ``meta["n_skipped"]``.
        """
        circles: dict[int, tuple] = {}
        n_poly = n_skipped = 0
        with open(path) as f:
            lines = f.read().splitlines()
        header = re.compile(r"^\s*polygon\s+(-?\d+)\s*\(\s*(\d+)\s+caps")
        i = 0
        while i < len(lines):
            match = header.match(lines[i])
            if match is None:
                i += 1
                continue
            n_poly += 1
            pid, ncap = int(match.group(1)), int(match.group(2))
            if ncap == 0:
                i += 1
                continue
            x, y, z, c = (float(w) for w in lines[i + 1].split()[:4])
            if c <= 0:
                n_skipped += 1
            elif pid not in circles:
                circles[pid] = (x, y, z, c)
            i += 1 + ncap
        if not circles:
            return cls(np.zeros(0), np.zeros(0), np.zeros(0),
                       meta={"source": str(path), "n_polygons": n_poly,
                             "n_skipped": n_skipped, "polygon_id": []})
        v = np.array(list(circles.values()))
        ra = np.rad2deg(np.arctan2(v[:, 1], v[:, 0])) % 360.0
        dec = np.rad2deg(np.arcsin(np.clip(v[:, 2] / np.linalg.norm(v[:, :3], axis=1), -1, 1)))
        radius = np.arccos(1.0 - v[:, 3]) / _ARCSEC_TO_RAD
        return cls(ra, dec, radius, None,
                   {"source": str(path), "n_polygons": n_poly, "n_skipped": n_skipped,
                    "polygon_id": list(circles)})


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")
