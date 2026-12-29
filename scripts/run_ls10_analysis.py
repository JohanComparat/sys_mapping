"""Full sys_mapping pipeline on Legacy Survey DR10 BGS galaxy catalogs.

Loads DATA+RAND FITS files, builds the overdensity field, runs MCMC for the
additive and combined models, applies debiasing + 2PCF correction, writes
per-galaxy systematic weights and diagnostic plots.

This script extends compute_sys_weights.py by adding w(θ) measurement and
systematic-correction plots for each sample.

Usage
-----
# All BGS VLIM samples in a catalog directory
python scripts/run_ls10_analysis.py --catalog-dir /path/to/BGS_VLIM_Mstar

# Single sample
python scripts/run_ls10_analysis.py \\
    --catalog-dir /path/to/BGS_VLIM_Mstar \\
    --sample LS10_VLIM_ANY_10.5_Mstar_12.0_0.05_z_0.26_N_3263228

# With external template maps
python scripts/run_ls10_analysis.py \\
    --catalog-dir /path/to/BGS_VLIM_Mstar \\
    --template-dir /path/to/systematics/ \\
    --nside 64 --output-dir results/ls10/
"""
import os
# Force JAX float64 BEFORE any (possibly stale/site-packages) sys_mapping/jax import.
# The combined model's 1+Σ bᵢtᵢ on near-degenerate templates goes non-positive under
# float32 → log(≤0) → NaN at NUTS init → "comb: nan" acceptance and no chain. jax reads
# this env var at startup independent of which sys_mapping is installed, so it fixes the
# remote comb:nan even when the repo's __init__ x64 call is shadowed by a stale install.
os.environ.setdefault("JAX_ENABLE_X64", "1")

import argparse
import json
import re
import warnings
from pathlib import Path

import healpy as hp
import jax.numpy as jnp
import numpy as np
import yaml
from astropy.io import fits
from scipy.stats import chi2 as _chi2

import sys_mapping as sm
from sys_mapping.plotting import METHOD_COLORS, METHOD_LINESTYLES, METHOD_LABELS
from sys_mapping.correction import correct_two_point_function

# Silence the third-party noise this pipeline generates by the thousand -- numpy
# divide-by-zero on empty pixels, healpy's UNSEEN handling -- but NOT
# sys_mapping's own warnings.  A blanket ignore here made the package unable to
# report its own problems in the one script that matters: the negative-lambda_LR
# warning and refine_to_mle's non-convergence warning were both being swallowed,
# which is why a null distribution with 15 of 50 draws negative produced no
# diagnostic at all.
warnings.filterwarnings("ignore", category=UserWarning, module=r"(?!sys_mapping)")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"(?!sys_mapping)")
warnings.filterwarnings("always", category=RuntimeWarning, module=r"sys_mapping.*")


def _parse_z_range(sample_id: str) -> tuple[float, float]:
    """Extract z_min, z_max from a sample_id like …_0.05_z_0.22_…."""
    m = re.search(r'_(\d+\.\d+)_z_(\d+\.\d+)_', sample_id)
    if m:
        return float(m.group(1)), float(m.group(2))
    return 0.05, 0.35  # BGS fallback


def method_weight_map(result, good_pix, n_pix, label=""):
    """Full-sky weight map for one method, taken from the library.

    ``run_decontamination`` already returns the canonical per-pixel weight in
    ``result["weights"]``, and it is not always ``1/(1 + a_hat . t)``: for ISD it
    is the cumulative product of the per-step corrections
    ``prod_j 1/(1 + F_j(t_j))``, and for MCMC-comb it is the exact inverse
    ``(1 + delta_clean)/(1 + delta_obs)``, which uses ``b_hat`` *and* ``a_hat``.
    Rebuilding a linear approximation from ``a_hat`` alone discards the curvature
    ISD found and the additive term the combined model fitted, so this reads the
    library's value instead of recomputing one.

    Weights outside the fitted footprint are 1 (no correction applied).
    """
    w = result.get("weights")
    if w is None:
        warnings.warn(f"no weights returned for {label}; writing unity",
                      RuntimeWarning, stacklevel=2)
        return np.ones(n_pix)
    w = np.asarray(w, dtype=float)
    n_good = int(np.count_nonzero(good_pix))
    if w.shape != (n_good,):
        raise ValueError(
            f"{label}: weights have shape {w.shape}, expected ({n_good},) -- one "
            "per fitted pixel. A mismatch here means the weight was computed on a "
            "different footprint than the one being written."
        )
    wm = np.ones(n_pix)
    wm[good_pix] = w
    return wm


def expand_preselected_params(
    params: np.ndarray,
    n_sys: int,
    presel_indices: list[int] | None,
    label: str = "",
) -> np.ndarray:
    """Map fitted amplitudes back onto the full template basis.

    With ``--preselect`` only ``delta_t[presel_indices]`` is fitted, so ``a_hat`` /
    ``b_hat`` come back with length ``len(presel_indices) < n_sys`` while the weight
    map is built against all ``n_sys`` templates.  The selected amplitudes are
    scattered into a full-length vector; unselected templates carry amplitude 0.

    Discarding the short vector instead (the previous behaviour) drove the
    contamination field to 0 and therefore wrote ``w = 1`` — no correction at all —
    into *every* method column of the weights FITS, silently.

    Parameters
    ----------
    params : ``(n_sys,)`` or ``(len(presel_indices),)`` fitted amplitudes.
    n_sys : number of templates the weight map is built from.
    presel_indices : indices selected by Stage 1, or ``None`` when not pre-selecting.
    label : identifier used in the warning message for an unusable shape.

    Returns
    -------
    ``(n_sys,)`` amplitude vector.
    """
    params = np.asarray(params, dtype=float)
    if params.shape == (n_sys,):
        return params
    if presel_indices is not None and params.shape == (len(presel_indices),):
        full = np.zeros(n_sys)
        full[np.asarray(presel_indices, dtype=int)] = params
        return full
    warnings.warn(
        f"{label or 'params'}: shape {params.shape} matches neither the full basis "
        f"({n_sys},) nor the pre-selected subset; writing unit weights.",
        stacklevel=2,
    )
    return np.zeros(n_sys)


# ── Template loading ───────────────────────────────────────────────────────

def load_templates_from_dir(template_dir, nside):
    """Return (n_sys, n_pix) template array from all *.fits files in template_dir."""
    fits_files = sorted(Path(template_dir).glob("*.fits"))
    if not fits_files:
        return None, []
    maps, names = [], []
    for f in fits_files:
        m = hp.read_map(str(f))
        if len(m) != hp.nside2npix(nside):
            m = hp.ud_grade(m, nside)
        good = m != hp.UNSEEN
        if good.any():
            m[~good] = 0.0
            m -= np.mean(m[good])
            std = np.std(m[good])
            if std > 0:
                m /= std
        maps.append(m)
        names.append(f.stem)
    return np.array(maps), names


def synthetic_templates(nside, n_families=5, seed=0):
    families = list(range(n_families))
    tmpl = sm.generate_systematic_maps(nside, families=families, seed=seed)
    names = [f"synth_family_{i}" for i in families]
    return tmpl, names




def _read_positions(path):
    """RA and Dec of a catalogue, read without loading the other columns."""
    with fits.open(path, memmap=True) as hdul:
        d = hdul[1].data
        return np.asarray(d["RA"], dtype=np.float64), np.asarray(d["DEC"], dtype=np.float64)


def _subsample(lon, lat, k, n_max, seed=0):
    """At most ``n_max`` points, drawn without replacement; all of them when fewer."""
    lon, lat, k = np.asarray(lon), np.asarray(lat), np.asarray(k)
    if n_max is None or lon.size <= n_max:
        return lon, lat, k
    idx = np.sort(np.random.default_rng(seed).choice(lon.size, int(n_max), replace=False))
    return lon[idx], lat[idx], k[idx]


def isd_debiased_wtheta(result, method, ra_gal, dec_gal, ra_rand, dec_rand, gal_slot,
                        delta_t, mock_fields=None, isd_kwargs=None, w_fields=None,
                        max_points=200_000, wtheta_kw=None):
    """Corrected w(theta) of a weighting method (ISD): weighted pairs, minus a mock bias.

    The galaxies carry the weight of their pixel (``result["weights"]``; 1 outside
    the fitted footprint) and w(theta) is measured with those pair weights.  The
    over-correction bias is the mean change the same method makes to the
    correlation of uncontaminated mock fields, measured as the KK correlation of
    the field at (at most ``max_points``) galaxy positions, the estimator of the
    template correlations, over the same bins.

    Returns a dict with ``w_weighted``, ``w_corr`` (debiased), ``w_corr_err`` (the
    one-sigma error of the subtracted mean), ``bias``, ``bias_scatter``,
    ``n_mocks`` and ``w_fields`` (the KK of the raw mocks, reusable by the next
    method).  Without ``mock_fields`` the bias is zero and ``n_mocks`` is 0.
    """
    wtheta_kw = {"min_sep": 0.5, "max_sep": 300.0, "nbins": 30, "sep_units": "arcmin",
                 **(wtheta_kw or {})}
    in_fp = gal_slot >= 0
    w_pix = np.asarray(result["weights"], dtype=float)
    w_gal = np.ones(len(ra_gal))
    w_gal[in_fp] = w_pix[gal_slot[in_fp]]
    _, w_weighted = sm.measure_two_point_function(
        ra_gal, dec_gal, ra_rand, dec_rand, weights=w_gal, **wtheta_kw)
    out = {"w_weighted": w_weighted, "n_mocks": 0, "w_fields": w_fields,
           "bias": np.zeros_like(w_weighted), "bias_scatter": np.zeros_like(w_weighted)}
    if mock_fields is None or len(mock_fields) < 2:
        out.update(w_corr=w_weighted, w_corr_err=np.zeros_like(w_weighted))
        return out

    lon, lat, slot = _subsample(ra_gal[in_fp], dec_gal[in_fp], gal_slot[in_fp], max_points)
    kk_kw = {k: wtheta_kw[k] for k in ("min_sep", "max_sep", "nbins", "sep_units")}

    def w_est(field):
        return sm.measure_kk_correlation_treecorr(lon, lat, field[slot], **kk_kw)[1]

    if w_fields is None:
        w_fields = np.array([w_est(f) for f in mock_fields])
    bias, scatter = sm.estimate_overcorrection_bias(
        mock_fields, delta_t, w_est, method=method, return_scatter=True,
        w_fields=w_fields, **(isd_kwargs or {}))
    w_corr, var = sm.debias_two_point_function(
        w_weighted, bias, scatter=scatter, n_mocks=len(mock_fields))
    out.update(w_corr=w_corr, w_corr_err=np.sqrt(var), bias=bias,
               bias_scatter=scatter, n_mocks=len(mock_fields), w_fields=w_fields)
    return out



def null_overdensity_fields(n_mocks, nside, good_pix, n_total_footprint, z_edges, nz, seed,
                            *, rand_factor=2, k_start=0, cl_amplitude=None, cl_input=None,
                            draw="pixel"):
    """Uncontaminated GLASS overdensity realisations on the sample's footprint.

    Surface density matched to the data and clustering set by ``cl_input``, the sample's
    matched spectrum.  Realisation ``k`` always uses ``seed + k``, so a top-up of indices
    ``[k_start, k_start + n_mocks)`` reproduces exactly the realisations a longer run would
    have drawn.  ``draw="pixel"`` draws counts per footprint pixel
    (:func:`sys_mapping.generate_glass_null_overdensity`); ``"catalogue"`` generates and
    pixelises full-sky position catalogues.

    Returns ``(n_mocks, n_good)``.
    """
    if draw == "pixel":
        return sm.generate_glass_null_overdensity(
            n_mocks, nside, good_pix, n_total_footprint, float(np.asarray(z_edges)[-1]),
            seed=seed, k_start=k_start, rand_factor=rand_factor,
            cl_amplitude=cl_amplitude, cl_input=cl_input)
    if draw != "catalogue":
        raise ValueError(f"draw must be 'pixel' or 'catalogue', got {draw!r}")
    from sys_mapping.glass_mocks import generate_glass_fullsky_mock
    n_full = hp.nside2npix(nside)
    n_good = int(good_pix.sum())
    n_total = int(n_total_footprint * n_full / n_good)
    fields = np.empty((n_mocks, n_good))
    for i, k in enumerate(range(k_start, k_start + n_mocks)):
        cat = generate_glass_fullsky_mock(nside, n_total, z_edges, nz,
                                          cl_input=cl_input, cl_amplitude=cl_amplitude,
                                          seed=seed + k, rand_factor=rand_factor)
        ng = sm.pixelize_catalog(cat["ra"], cat["dec"], nside)[good_pix].astype(float)
        nr = sm.pixelize_catalog(cat["ra_rand"], cat["dec_rand"], nside)[good_pix].astype(float)
        norm = ng.sum() / max(nr.sum(), 1e-9)
        with np.errstate(divide="ignore", invalid="ignore"):
            dg = ng / (nr * norm) - 1.0
        dg[~np.isfinite(dg)] = 0.0
        fields[i] = dg
    return fields


def build_lrt_null(n_mocks, nside, good_pix, delta_t, z_edges, nz, n_total_footprint,
                   seed, sampler, nuts_warmup, nuts_samples, n_chains, rand_factor=2,
                   k_start=0, cl_amplitude=None, cl_input=None, use_skewed=False,
                   draw="pixel", method="maxima"):
    """Empirical λ_LR null from uncontaminated GLASS mocks (additive against combined), matched to
    the sample, for a mock-calibrated LRT p-value; the Wilks χ² is overconfident on a correlated
    field.  Returns an ``(n_mocks,)`` array.

    ``method="maxima"`` (default) finds both maxima of every mock together with
    :func:`sys_mapping.lrt_from_maxima`.  ``method="nuts"`` fits each mock with
    :func:`~sys_mapping.regression.run_decontamination` for both models, refines both points to
    their maxima and differences the log-likelihoods with
    :func:`sys_mapping.lrt_null_distribution`; it costs a full fit per mock.

    ``delta_t`` is the **original** (unrotated) template basis — the same array the data fit
    receives.  ``λ_LR`` is rotation-invariant, so the null (computed here in the original basis) is
    directly comparable to the data ``λ_LR`` (computed in the rotated basis in :func:`run_sample`).
    Mock surface density is matched to the data footprint exactly as
    :func:`~sys_mapping.diagnostics.isd_template_significance`
    (``n_total = n_total_footprint × n_full_pix / n_good_pix``), and the overdensity is reconstructed
    on ``good_pix``.

    ``cl_input`` is the sample's matched spectrum and sets the null's clustering.
    ``cl_amplitude`` selects a parametric power law instead, reachable only under
    ``--allow-parametric-null``.
    """
    mock_fields = null_overdensity_fields(
        n_mocks, nside, good_pix, n_total_footprint, z_edges, nz, seed,
        rand_factor=rand_factor, k_start=k_start,
        cl_amplitude=cl_amplitude, cl_input=cl_input, draw=draw)        # (n_mocks, n_good)

    if method == "maxima":
        # Both maxima of every mock found together (closed-form additive, batched L-BFGS
        # for combined): the statistic the NUTS path below reaches, without a posterior
        # per mock.
        return sm.lrt_from_maxima(mock_fields, delta_t, use_skewed=use_skewed)["lambda"]
    if method != "nuts":
        raise ValueError(f"method must be 'maxima' or 'nuts', got {method!r}")
    mock_fields = mock_fields.T                                     # (n_good, n_mocks)

    def fit_theta(model, dg, dt):
        method = "MCMC-add" if model == "additive" else "MCMC-comb"
        res = sm.run_decontamination(method, dg, dt, sampler=sampler,
                                     nuts_n_warmup=nuts_warmup, nuts_n_samples=nuts_samples,
                                     n_chains=n_chains, use_skewed=use_skewed)
        # Original-basis theta (lambda_LR is rotation-invariant), refined to a true
        # maximum.  A likelihood ratio between nested models is only guaranteed
        # non-negative when both points are maxima; a posterior median is not one,
        # and on this grid that produced null ensembles that were majority-negative.
        # The data path below refines identically, so the two remain comparable.
        if model == "additive":
            theta0 = sm.pack_params(np.asarray(res["a_hat"]), None,
                                    float(res["sigma_hat"]), model="additive")
            return sm.refine_to_mle(theta0, dg, dt, model="additive")
        theta0 = sm.pack_params(np.asarray(res["a_hat"]), np.asarray(res["b_hat"]),
                                float(res["sigma_hat"]),
                                float(res.get("gamma_hat") or 0.0) if use_skewed else None,
                                model="combined")
        return sm.refine_to_mle(theta0, dg, dt, model="combined",
                                use_skewed=use_skewed)

    return sm.lrt_null_distribution(mock_fields, delta_t, fit_theta)


def _resolve_null_cl(args, sample_id, nside):
    """The matched spectrum for THIS sample at THIS resolution, or None.

    There is no universal spectrum: what the null has to reproduce is the
    large-scale clustering of the particular sample on the particular footprint,
    so the artefact is per setup and is looked up per setup.  Falling back to the
    power law is allowed but is announced, because a null built on it is not
    calibrated to this sample's clustering.
    """
    src = getattr(args, "lrt_null_cl_file", None)
    cl = None
    if src:
        import sys_mapping as _sm
        cl = _sm.load_matched_cl(src, sample_id, nside)
    if cl is not None:
        print(f"  null spectrum: matched, {len(cl)} multipoles "
              f"({sample_id} NSIDE{nside:04d})")
        return cl
    where = (f"no matched spectrum for {sample_id} NSIDE{nside:04d} in {src}"
             if src else "no --null-cl-file given")
    if getattr(args, "allow_parametric_null", False):
        print(f"  !! {where}; --allow-parametric-null, so every null is a fixed-slope "
              f"power law and is NOT calibrated to this sample's clustering")
        return None
    raise SystemExit(
        f"{where}.  A GLASS null built on the default power law under-clusters this "
        f"sample and its p-values are anticonservative.  Pass --null-cl-file with a "
        f"matched spectrum (match_glass_to_data.py), or --allow-parametric-null to "
        f"accept an uncalibrated null knowingly.")


def _resume_lrt_null(sample_id, nside, good_pix, delta_t, n_total_footprint, outdir, args):
    null_cl_input = _resolve_null_cl(args, sample_id, nside)
    """Top up an existing mock-calibrated LRT null **in place**, without a data re-fit.

    Reads the sample's ``params.json``, runs only the mocks missing to reach
    ``args.lrt_null_mocks`` (deterministic seeds ``seed+k`` via ``build_lrt_null(k_start=…)``),
    merges them into ``lrt.null_lambda`` and recomputes the empirical p-value against the
    **stored** ``lrt.lambda_lr`` — then rewrites only the ``lrt`` block and returns.  Everything
    downstream (weights, w(θ)) is left untouched.  Idempotent: re-running with the same or a
    smaller ``--lrt-null-mocks`` is a no-op.  Use the **same** ``--nuts-* / --sampler`` as the
    original run so the added mocks are statistically identical to the existing ones.
    """
    json_path = outdir / f"{sample_id}_NSIDE{nside:04d}_params.json"
    if not json_path.exists():
        print(f"[resume-null] no params.json at {json_path} — run without --resume-null first.")
        return {"sample_id": sample_id}
    params = json.loads(json_path.read_text())
    lrt = params.get("lrt", {})
    old_null, lam = lrt.get("null_lambda"), lrt.get("lambda_lr")
    if lrt.get("calibration") != "mock" or old_null is None or lam is None or not np.isfinite(lam):
        print(f"[resume-null] {json_path.name} has no usable mock null "
              f"(calibration={lrt.get('calibration')!r}, λ_LR={lam}) — run the full LRT first.")
        return params
    old_null = np.asarray([float(x) for x in old_null], dtype=float)
    m, target = old_null.size, int(args.lrt_null_mocks)
    if target <= m:
        print(f"[resume-null] {sample_id}: already have {m} mocks ≥ target {target}; nothing to add.")
        return params
    print(f"[resume-null] {sample_id}: null {m} → {target} "
          f"({target - m} new mocks, seeds {args.lrt_null_seed}+[{m}..{target - 1}]) …", flush=True)
    _z_min, _z_max = _parse_z_range(sample_id)
    new_null = build_lrt_null(
        target - m, nside, good_pix, delta_t,
        np.array([_z_min, _z_max]), np.array([float(n_total_footprint)]), n_total_footprint,
        args.lrt_null_seed, args.sampler, args.nuts_warmup, args.nuts_samples, args.n_chains,
        k_start=m, cl_amplitude=args.lrt_null_cl_amplitude,
        cl_input=null_cl_input, use_skewed=bool(getattr(args, "skewed", False)),
        draw=getattr(args, "null_draw", "pixel"),
        method=getattr(args, "lrt_null_method", "maxima"),
    )
    merged = np.concatenate([old_null, np.asarray(new_null, dtype=float)])
    n_ge = int(np.sum(merged >= lam))
    p_mock = (1.0 + n_ge) / (1.0 + merged.size)
    lrt.update({
        "p_value": float(p_mock),
        "reject_null": bool(p_mock < 0.05),
        "n_null": int(merged.size),
        # The amplitude is recorded only when it set the spectrum: with a
        # matched spectrum it was ignored, and grouping on it groups on a no-op.
        "null_cl_source": ("matched spectrum: " + str(args.lrt_null_cl_file))
                          if null_cl_input is not None else
                          "parametric power law (not calibrated)",
        "null_cl_amplitude": (None if null_cl_input is not None else
                              args.lrt_null_cl_amplitude),
        "null_lambda_mean": float(np.mean(merged)),
        "null_lambda_max": float(np.max(merged)),
        "null_lambda": [float(x) for x in merged],
    })
    params["lrt"] = lrt
    json_path.write_text(json.dumps(params, indent=2))
    print(f"[resume-null] λ_LR={lam:.1f}  N={merged.size}  #{{null≥λ}}={n_ge}  "
          f"p_mock={p_mock:.4f} (floor {1.0 / (merged.size + 1):.4f})  reject={p_mock < 0.05}"
          f"  → {json_path.name}")
    return params


# ── Per-sample pipeline ────────────────────────────────────────────────────

_DOCS_STATIC_LS10 = Path(__file__).resolve().parent.parent / "docs" / "_static" / "results_ls10"


def _copy_to_docs(src, docs_dir):
    """Copy a figure into the docs tree, skipping the no-op when src == dst (``--no-rst`` sets
    ``docs_dir`` to the run's output dir, so the figure is already there)."""
    dst = Path(docs_dir) / Path(src).name
    if Path(src).resolve() != dst.resolve():
        _shutil.copy(src, dst)


def _regen_weight_figures(sample_id, nside, templates, good_pix,
                          all_method_results, n_sys, n_pix, outdir, docs_dir):
    """Regenerate weight-map and weight-histogram figures from saved a_hat/b_hat."""
    import matplotlib
    import matplotlib.pyplot as plt
    import shutil as _shutil

    _METHOD_ORDER_FIG = ["OLS", "ElasticNet", "ISD-1", "ISD-3", "MCMC-add", "MCMC-comb"]
    _wmap_full = {}
    for _mf in _METHOD_ORDER_FIG:
        _rf = all_method_results.get(_mf, {})
        _params = np.asarray(_rf.get("b_hat" if _mf == "MCMC-comb" else "a_hat",
                                     np.zeros(n_sys)))
        if len(_params) != n_sys:
            _params = np.zeros(n_sys)
        # Visualisation only: a linear reconstruction from a_hat, on the library's
        # denominator floor (1/20).  The weight actually written to the FITS file
        # comes from method_weight_map, which reads the library's own value; for
        # ISD and MCMC-comb the two differ, and this map is the approximation.
        _t_full = np.einsum("i,ij->j", _params, templates)
        _wm = np.full(n_pix, np.nan)
        _wm[good_pix] = 1.0 / np.maximum(1.0 + _t_full[good_pix], 1.0 / 20.0)
        _wmap_full[_mf] = _wm

    _all_weights_good = np.concatenate([
        _wmap_full[m][good_pix] for m in _METHOD_ORDER_FIG
        if np.any(np.isfinite(_wmap_full[m][good_pix]))
    ])
    _vabs = max(abs(np.nanpercentile(_all_weights_good, 2) - 1),
                abs(np.nanpercentile(_all_weights_good, 98) - 1), 0.05)
    _vmin_map, _vmax_map = 1.0 - _vabs, 1.0 + _vabs

    # Weight map 2×3 mollview
    fig12, axes12 = plt.subplots(2, 3, figsize=(18, 8))
    for _ax12, _mf in zip(axes12.flat, _METHOD_ORDER_FIG):
        _wm = _wmap_full[_mf].copy()
        _wm[~good_pix] = hp.UNSEEN
        plt.sca(_ax12)
        hp.mollview(_wm, title=METHOD_LABELS.get(_mf, _mf),
                    min=_vmin_map, max=_vmax_map,
                    cmap="RdBu_r", hold=True, notext=True, unit="")
    if "LS10_VLIM_ANY_" in sample_id:
        _mlabel = sample_id.split("LS10_VLIM_ANY_")[-1].split("_Mstar")[0]
        _title = rf"Weight per pixel, $\log M_\star\geq{_mlabel}$, NSIDE {nside}"
    else:   # a sample that is not an LS10 stellar-mass threshold: its name, outside math mode
        _title = f"Weight per pixel, {sample_id}, NSIDE {nside}"
    plt.suptitle(_title, fontsize=13)
    wmap_path = outdir / f"{sample_id}_NSIDE{nside:04d}_weight_map.png"
    plt.savefig(str(wmap_path), dpi=110, bbox_inches="tight")
    _copy_to_docs(wmap_path, docs_dir)
    plt.close()
    print(f"Plot saved: {wmap_path}")

    # Weight histogram
    fig13, ax13 = plt.subplots(figsize=(9, 5))
    for _mf in _METHOD_ORDER_FIG:
        _wg = _wmap_full[_mf][good_pix]
        _wg = _wg[np.isfinite(_wg)]
        ax13.hist(_wg, bins=60, range=(_vmin_map, _vmax_map),
                  color=METHOD_COLORS.get(_mf, "grey"),
                  ls=METHOD_LINESTYLES.get(_mf, "-"),
                  histtype="step", lw=1.5, alpha=0.85,
                  label=METHOD_LABELS.get(_mf, _mf))
    ax13.axvline(1.0, color="k", lw=0.8, ls="--")
    ax13.set_xlabel("Pixel weight")
    ax13.set_ylabel("Number of pixels")
    ax13.set_yscale("log")
    ax13.set_title(f"Weight distributions — {sample_id}  NSIDE={nside}")
    ax13.legend(fontsize=9, ncol=2)
    plt.tight_layout()
    whist_path = outdir / f"{sample_id}_NSIDE{nside:04d}_weight_hist.png"
    plt.savefig(str(whist_path), dpi=130, bbox_inches="tight")
    _copy_to_docs(whist_path, docs_dir)
    plt.close()
    print(f"Plot saved: {whist_path}")


def _plot_wtheta_figure(theta_arcmin, w_obs, all_w_corr, sample_id, nside, n_gal,
                        outdir, docs_dir, w_corr_err=None):
    """Log-log w(θ) comparison for all 6 methods.

    Top panel: log-log scale, positive values only.
    Bottom panel: fractional correction δw/w = (w_corr - w_obs)/w_obs on linear scale.
    """
    import matplotlib.pyplot as plt
    import shutil as _shutil

    _METHOD_ORDER_FIG = ["OLS", "ElasticNet", "ISD-1", "ISD-3", "MCMC-add", "MCMC-comb"]
    w_sig = np.abs(w_obs) > 1e-5 * np.abs(w_obs).max()

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1.5]})
    ax = axes[0]
    ax.set_xscale("log")
    ax.set_yscale("log")
    _wobs_pos = np.where(w_obs > 0, w_obs, np.nan)
    ax.plot(theta_arcmin, _wobs_pos,
            color=METHOD_COLORS['observed'], ls='-.', lw=2.5, label='Observed', zorder=10)
    for _m in _METHOD_ORDER_FIG:
        _wc = all_w_corr.get(_m)
        if _wc is None:
            continue
        ax.plot(theta_arcmin, np.where(_wc > 0, _wc, np.nan),
                color=METHOD_COLORS.get(_m, 'grey'),
                ls=METHOD_LINESTYLES.get(_m, '-'), lw=1.5,
                label=METHOD_LABELS.get(_m, _m))
        _err = None if w_corr_err is None else w_corr_err.get(_m)
        if _err is not None:
            _e = np.asarray(_err, dtype=float)
            ax.fill_between(theta_arcmin,
                            np.where(_wc - _e > 0, _wc - _e, np.nan),
                            np.where(_wc + _e > 0, _wc + _e, np.nan),
                            color=METHOD_COLORS.get(_m, 'grey'), alpha=0.15, lw=0)
    ax.set_ylabel(r"$w(\theta)$")
    ax.set_title(f"{sample_id}\nNSIDE={nside}  n_gal={n_gal:,}")
    ax.legend(fontsize=8, ncol=2)

    ax2 = axes[1]
    ax2.set_xscale("log")
    ax2.axhline(0, color='k', lw=0.8, ls='--', zorder=1)
    _w_ref = np.where(np.abs(w_obs) > 1e-8, w_obs, np.nan)
    for _m in _METHOD_ORDER_FIG:
        _wc = all_w_corr.get(_m)
        if _wc is None:
            continue
        _frac = (_wc - w_obs) / _w_ref
        _frac[~w_sig] = np.nan
        ax2.plot(theta_arcmin, _frac,
                 color=METHOD_COLORS.get(_m, 'grey'),
                 ls=METHOD_LINESTYLES.get(_m, '-'), lw=1.5,
                 label=METHOD_LABELS.get(_m, _m))
        _err = None if w_corr_err is None else w_corr_err.get(_m)
        if _err is not None:
            _e = np.asarray(_err, dtype=float) / np.abs(_w_ref)
            ax2.fill_between(theta_arcmin, _frac - _e, _frac + _e,
                             color=METHOD_COLORS.get(_m, 'grey'), alpha=0.15, lw=0)
    ax2.set_xlabel(r"$\theta$ [arcmin]")
    ax2.set_ylabel(r"$\delta w / w_{\rm obs}$")
    if w_corr_err:
        ax2.text(0.99, 0.04, "bands: amplitude covariance only",
                 transform=ax2.transAxes, ha="right", va="bottom", fontsize=7, color="0.35")

    plt.tight_layout()
    fig_path = Path(outdir) / f"{sample_id}_NSIDE{nside:04d}_wtheta.png"
    plt.savefig(str(fig_path), dpi=130, bbox_inches="tight")
    _copy_to_docs(fig_path, docs_dir)
    plt.close()
    print(f"Plot saved: {fig_path}")


def run_sample(sample_id, data_file, rand_file, templates, template_names,
               nside, n_walkers, n_steps, n_burn, output_dir, args,
               only_methods=None, force=False, figures_only=False,
               preselect=False, preselect_method="data", preselect_n_top=None,
               preselect_p_threshold=0.05, preselect_n_mocks=100):
    import matplotlib.pyplot as plt

    # A GLASS null is built by the ISD pre-selection, the ISD stopping threshold and
    # the mock-calibrated LRT.  Resolve the matched spectrum -- and refuse without one
    # -- only when this run builds at least one of them; a run fitting OLS alone
    # needs none, and must not be stopped for a spectrum it would never use.
    _methods = set(only_methods) if only_methods else {
        "OLS", "ElasticNet", "ISD-1", "ISD-3", "MCMC-add", "MCMC-comb"}
    _builds_null = (
        (preselect and preselect_method == "isd")
        or (bool(_methods & {"ISD-1", "ISD-3"}) and getattr(args, "isd_n_mocks", 0) > 0)
        or getattr(args, "lrt_null_mocks", 0) > 0
        or getattr(args, "significance_n_mocks", 0) > 0
    )
    null_cl_input = (_resolve_null_cl(args, sample_id, nside)
                     if _builds_null and not figures_only else None)

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    # --no-rst keeps figures in the run's output dir instead of the committed docs tree.
    docs_dir = outdir if getattr(args, "no_rst", False) else _DOCS_STATIC_LS10
    docs_dir.mkdir(parents=True, exist_ok=True)
    n_sys = templates.shape[0]
    n_pix = hp.nside2npix(nside)

    print(f"\n{'='*60}")
    print(f"Sample: {sample_id}")
    print(f"{'='*60}")

    # ── figures-only: reload saved results and skip MCMC ─────────────────────
    if figures_only:
        import json as _json_fo
        _all_mr_fo: dict = {}
        _params_path_fo = outdir / f"{sample_id}_NSIDE{nside:04d}_params.json"
        if _params_path_fo.exists():
            _pd = _json_fo.loads(_params_path_fo.read_text())
            _all_mr_fo["MCMC-add"] = {
                "a_hat": np.array(_pd.get("a_hat_add", np.zeros(n_sys))),
                "b_hat": np.zeros(n_sys),
                "sigma_hat": _pd.get("sigma_hat_add"),
                "acceptance_fraction": _pd.get("acceptance_fraction_add"),
            }
            _all_mr_fo["MCMC-comb"] = {
                "a_hat": np.array(_pd.get("a_hat_add", np.zeros(n_sys))),
                "b_hat": np.array(_pd.get("b_hat_comb", np.zeros(n_sys))),
                "R": None,
                "sigma_hat": _pd.get("sigma_hat_comb"),
                "acceptance_fraction": _pd.get("acceptance_fraction_comb"),
            }
        for _pf in sorted(outdir.glob(f"{sample_id}_NSIDE{nside:04d}_partial_*.json")):
            try:
                _sub_data = _json_fo.loads(_pf.read_text())
                for _m in _sub_data.get("methods_run", []):
                    if _m not in _all_mr_fo and _m in _sub_data:
                        _ah = _sub_data[_m].get("a_hat", [])
                        _all_mr_fo[_m] = {
                            "a_hat": np.array(_ah if _ah else np.zeros(n_sys)),
                            "b_hat": np.zeros(n_sys),
                            "sigma_hat": _sub_data[_m].get("sigma_hat"),
                            "acceptance_fraction": _sub_data[_m].get("acceptance_fraction"),
                        }
            except Exception:
                pass
        # Rebuild good_pix from galaxy catalog (needed for weight map footprint)
        with fits.open(data_file, memmap=True) as _hdul:
            _cat = _hdul[1].data
            _ra_gal_fo = np.asarray(_cat["RA"], dtype=np.float64)
            _dec_gal_fo = np.asarray(_cat["DEC"], dtype=np.float64)
        with fits.open(rand_file, memmap=True) as _hdul:
            _rand_fo = _hdul[1].data
            _ra_rand_fo = np.asarray(_rand_fo["RA"], dtype=np.float64)
            _dec_rand_fo = np.asarray(_rand_fo["DEC"], dtype=np.float64)
        _gc_fo = sm.pixelize_catalog(_ra_gal_fo, _dec_gal_fo, nside)
        _rc_fo = sm.pixelize_catalog(_ra_rand_fo, _dec_rand_fo, nside)
        _delta_g_fo, _good_pix_fo = sm.compute_overdensity(_gc_fo, _rc_fo)
        _delta_t_fo = sm.assign_template_values(templates, _good_pix_fo)
        # The basis the stored amplitudes were fitted in; without it the rotation
        # here, and every regenerated curve, would describe a different fit.
        if not args.no_footprint_standardise:
            _delta_t_fo = sm.standardise_on_footprint(_delta_t_fo)
        for _msh, _rsh in _all_mr_fo.items():
            if _rsh.get("sigma_hat") is None and _rsh.get("a_hat") is not None:
                _a_sh = np.asarray(_rsh["a_hat"])
                if _a_sh.shape == (n_sys,):
                    _rsh["sigma_hat"] = float(np.sqrt(
                        np.mean((_delta_g_fo - _a_sh @ _delta_t_fo) ** 2)
                    ))
        # Persist newly-computed sigma_hat to partial JSON files for non-MCMC methods
        import json as _json_sh
        for _msh_up, _rsh_up in _all_mr_fo.items():
            if _msh_up in ("MCMC-add", "MCMC-comb"):
                continue
            _sh_up = _rsh_up.get("sigma_hat")
            if _sh_up is None:
                continue
            _pjf_up = outdir / f"{sample_id}_NSIDE{nside:04d}_partial_{_msh_up}.json"
            if _pjf_up.exists():
                _pjd_up = _json_sh.loads(_pjf_up.read_text())
                if _pjd_up.get(_msh_up, {}).get("sigma_hat") is None:
                    _pjd_up.setdefault(_msh_up, {})["sigma_hat"] = _sh_up
                    _pjf_up.write_text(_json_sh.dumps(_pjd_up, indent=2))
        _regen_weight_figures(sample_id, nside, templates, _good_pix_fo,
                              _all_mr_fo, n_sys, n_pix, outdir, docs_dir)
        # Regenerate all-method FITS weight file
        _pix_gal_fo = hp.ang2pix(nside, np.radians(90 - _dec_gal_fo),
                                  np.radians(_ra_gal_fo))
        _fits_cols_fo = []
        for _mw_fo, _pk_fo, _cn_fo in [
            ("OLS",        "a_hat", "WEIGHT_OLS"),
            ("ElasticNet", "a_hat", "WEIGHT_ENET"),
            ("ISD-1",      "a_hat", "WEIGHT_ISD1"),
            ("ISD-3",      "a_hat", "WEIGHT_ISD3"),
            ("MCMC-add",   "a_hat", "WEIGHT_ADD"),
            ("MCMC-comb",  "b_hat", "WEIGHT_COMB"),
        ]:
            if _mw_fo.startswith("ISD") and _mw_fo not in _all_mr_fo:
                continue
            _rw_fo = _all_mr_fo.get(_mw_fo, {})
            _pw_fo = np.asarray(_rw_fo.get(_pk_fo, np.zeros(n_sys)))
            if _pw_fo.shape != (n_sys,):
                _pw_fo = np.zeros(n_sys)
            _cont_fo = np.einsum("i,ij->j", _pw_fo, templates)
            _wm_fo = np.ones(n_pix)
            _wm_fo[_good_pix_fo] = 1.0 / np.maximum(
                1.0 + _cont_fo[_good_pix_fo], 1.0 / 20.0)
            _wg_fo = np.where(_good_pix_fo[_pix_gal_fo], _wm_fo[_pix_gal_fo], 1.0)
            _fits_cols_fo.append(fits.Column(name=_cn_fo, format="D", array=_wg_fo))
        _i_comb_fo = next(i for i, c in enumerate(_fits_cols_fo)
                          if c.name == "WEIGHT_COMB")
        _fits_cols_fo.append(fits.Column(name="WEIGHT_SYS", format="D",
                                          array=_fits_cols_fo[_i_comb_fo].array.copy()))
        # This path rebuilds weights from the partial JSON files, which carry
        # a_hat/b_hat but not the per-pixel weight the library computed.  A linear
        # reconstruction 1/(1 + a.t) is NOT the canonical weight for ISD (a
        # cumulative product over steps) or for MCMC-comb (an exact inverse using
        # both a_hat and b_hat), so writing it into the shipped file would
        # silently downgrade those columns.  Figures are fine; the FITS file is
        # not, and a stale one is worse than none.
        _fp_fo = outdir / f"{sample_id}_NSIDE{nside:04d}_WEIGHTS.fits"
        if _fp_fo.exists():
            print(f"!! --figures-only: leaving {_fp_fo.name} untouched. It cannot be "
                  f"rebuilt from the partial JSON, which has no per-pixel weights; "
                  f"re-run without --figures-only to regenerate it.")
        else:
            print(f"!! --figures-only: not writing {_fp_fo.name}. The partial JSON "
                  f"carries only a_hat/b_hat, and a linear reconstruction from them "
                  f"is not the ISD or MCMC-comb weight. Re-run without "
                  f"--figures-only.")
        # Regenerate wtheta figure using TreeCorr (approximate: zero covariance)
        try:
            print(f"  Measuring w(θ) for {sample_id} …")
            _theta_fo, _w_obs_fo = sm.measure_two_point_function(
                _ra_gal_fo, _dec_gal_fo, _ra_rand_fo, _dec_rand_fo,
                min_sep=0.5, max_sep=300.0, nbins=30, sep_units="arcmin",
            )
            _METHOD_FO = ["OLS", "ElasticNet", "ISD-1", "ISD-3", "MCMC-add", "MCMC-comb"]
            _delta_t_rot_fo, _R_fo, _ = sm.rotate_templates(_delta_t_fo)
            # The same matrix, from the same galaxies, as the full run: a figure
            # regenerated here must show the correction the products carry.
            _slot_fo = np.full(hp.nside2npix(nside), -1, dtype=np.int64)
            _slot_fo[np.where(_good_pix_fo)[0]] = np.arange(int(_good_pix_fo.sum()))
            _gs_fo = _slot_fo[hp.ang2pix(nside, _ra_gal_fo, _dec_gal_fo, lonlat=True)]
            _in_fo = _gs_fo >= 0
            _, _ct_fo = sm.template_correlation_matrix(
                _ra_gal_fo[_in_fo], _dec_gal_fo[_in_fo], _delta_t_rot_fo[:, _gs_fo[_in_fo]],
                min_sep=0.5, max_sep=300.0, nbins=30, max_points=args.ct_max_galaxies)
            _all_wc_fo = {}
            for _mfo in _METHOD_FO:
                if _mfo.startswith("ISD-"):
                    # ISD's w(theta) is measured with its per-pixel weights and
                    # debiased on mocks; the partial JSON has neither, and the
                    # additive correction from a_hat overshoots.
                    print(f"  {_mfo}: no per-pixel weights in --figures-only, "
                          "so its w(θ) is not drawn; re-run without --figures-only.")
                    _all_wc_fo[_mfo] = np.full_like(_w_obs_fo, np.nan)
                    continue
                _rfo = _all_mr_fo.get(_mfo, {})
                _afo = np.asarray(_rfo.get("a_hat", np.zeros(n_sys)))
                _bfo = np.asarray(_rfo.get("b_hat", np.zeros(n_sys)))
                if len(_afo) != n_sys:
                    _afo = np.zeros(n_sys)
                    _bfo = np.zeros(n_sys)
                _ar_fo = _R_fo @ _afo
                _br_fo = _R_fo @ _bfo
                try:
                    _all_wc_fo[_mfo] = correct_two_point_function(
                        _w_obs_fo, _ar_fo, _br_fo,
                        np.zeros(n_sys), np.zeros(n_sys), _ct_fo)
                except Exception:
                    _all_wc_fo[_mfo] = np.full_like(_w_obs_fo, np.nan)
            _plot_wtheta_figure(_theta_fo, _w_obs_fo, _all_wc_fo,
                                sample_id, nside, len(_ra_gal_fo), outdir, docs_dir)
            import json as _json_wd
            _wdata_path = outdir / f"{sample_id}_NSIDE{nside:04d}_wtheta_data.json"
            _wdata_path.write_text(_json_wd.dumps({
                "theta_arcmin": _theta_fo.tolist(),
                "w_obs": _w_obs_fo.tolist(),
                "all_w_corr": {m: v.tolist() for m, v in _all_wc_fo.items()},
            }))
            print(f"  Saved w(θ) data → {_wdata_path.name}")
        except Exception as _exc_fo:
            print(f"  WARNING: wtheta figure failed ({_exc_fo}); skipping.")
        return {"sample_id": sample_id, "n_galaxies": len(_ra_gal_fo)}

    # ── Skip if already computed ──────────────────────────────────────────────
    if not force:
        import json as _json_skip
        _is_partial = "MCMC-comb" not in (set(only_methods) if only_methods else set())
        if _is_partial and only_methods:
            _slug_chk = "_".join(sorted(only_methods)).replace("/", "-")
            _pchk = outdir / f"{sample_id}_NSIDE{nside:04d}_partial_{_slug_chk}.json"
            if _pchk.exists():
                print(f"  {sample_id}: {_pchk.name} already exists — skipping (use --force to rerun).")
                return _json_skip.loads(_pchk.read_text())
        elif not _is_partial:
            _fchk = outdir / f"{sample_id}_NSIDE{nside:04d}_params.json"
            if _fchk.exists():
                print(f"  {sample_id}: {_fchk.name} already exists — skipping (use --force to rerun).")
                return _json_skip.loads(_fchk.read_text())

    # Load catalogs
    with fits.open(data_file, memmap=True) as hdul:
        cat = hdul[1].data
        ra_gal = np.asarray(cat["RA"], dtype=np.float64)
        dec_gal = np.asarray(cat["DEC"], dtype=np.float64)
        weight_col = None
        if "WEIGHT_COMP" in cat.names:
            weight_col = np.asarray(cat["WEIGHT_COMP"], dtype=np.float64)

    with fits.open(rand_file, memmap=True) as hdul:
        rand = hdul[1].data
        ra_rand = np.asarray(rand["RA"], dtype=np.float64)
        dec_rand = np.asarray(rand["DEC"], dtype=np.float64)

    print(f"Galaxies: {len(ra_gal):,}  Randoms: {len(ra_rand):,}")

    # Pixelise
    gal_counts = sm.pixelize_catalog(ra_gal, dec_gal, nside, weights=weight_col)
    rand_counts = sm.pixelize_catalog(ra_rand, dec_rand, nside)

    delta_g, good_pix = sm.compute_overdensity(gal_counts, rand_counts)
    n_good = good_pix.sum()
    print(f"Unmasked pixels: {n_good:,} / {n_pix:,}  ({100*n_good/n_pix:.1f}%)")
    print(f"δ_g  mean={delta_g.mean():.4f}  std={delta_g.std():.4f}")

    # Template values at good pixels, standardised THERE rather than at load
    # time.  load_templates_from_dir normalises each map over that map's own
    # valid region, which is larger than this sample's footprint; restricted to
    # the footprint the basis is not standardised, and the amplitudes, the
    # condition number and the template auto-correlations the two-point
    # correction subtracts all stop being in units of one template sigma.
    delta_t = sm.assign_template_values(templates, good_pix)
    _tpl_mean_raw = delta_t.mean(axis=1)
    _tpl_rms_raw = delta_t.std(axis=1)
    if not args.no_footprint_standardise:
        delta_t, _tpl_mean_raw, _tpl_rms_raw = sm.standardise_on_footprint(
            delta_t, return_scales=True)
        print(f"Footprint-standardised {delta_t.shape[0]} templates: "
              f"rms was {_tpl_rms_raw.min():.3f}-{_tpl_rms_raw.max():.3f}, "
              f"|mean| up to {np.abs(_tpl_mean_raw).max():.3f}", flush=True)
    else:
        print(f"!! --no-footprint-standardise: basis rms is "
              f"{_tpl_rms_raw.min():.3f}-{_tpl_rms_raw.max():.3f} on this "
              f"footprint; amplitudes are not in units of one template sigma",
              flush=True)

    # ── Optional: top up the mock-calibrated LRT null in place (no data re-fit) ──
    if getattr(args, "resume_null", False):
        return _resume_lrt_null(sample_id, nside, good_pix, delta_t,
                                int(len(ra_gal)), outdir, args)

    # ── All-methods inference (fastest → slowest) ─────────────────────────
    _METHOD_ORDER = ["OLS", "ElasticNet", "ISD-1", "ISD-3", "MCMC-add", "MCMC-comb"]
    # ISD runs only on request (--only-methods ISD-1 ISD-3 ...).
    _methods_to_run = (set(_METHOD_ORDER) - {"ISD-1", "ISD-3"} if only_methods is None
                       else set(only_methods))
    _partial_mode   = "MCMC-comb" not in _methods_to_run

    # Pre-selection: run once, then pass pre-filtered delta_t to each method
    _presel_result = None
    _presel_isd    = None
    _presel_indices = None
    delta_t_decontam = delta_t  # may be replaced by filtered subset below

    if preselect:
        from sys_mapping.diagnostics import isd_template_significance
        from sys_mapping.model_selection import snr_preselect

        _z_min, _z_max = _parse_z_range(sample_id)
        _z_edges = np.array([_z_min, _z_max])
        _nz = np.array([float(len(ra_gal))])
        print(f"  Pre-selection: method={preselect_method}  "
              f"z=[{_z_min},{_z_max}]  n_mocks={preselect_n_mocks}")

        _pre = snr_preselect(delta_g, delta_t,
                             method=preselect_method,
                             n_top=preselect_n_top)
        _selected = list(_pre.selected_indices)

        if preselect_method == "isd" and preselect_p_threshold is not None:
            _isd_sig = isd_template_significance(
                delta_g, delta_t[_selected], good_pix, nside,
                n_total=0,
                n_total_footprint=int(len(ra_gal)),
                z_edges=_z_edges, nz=_nz,
                n_mocks=preselect_n_mocks, seed=0, rand_factor=2,
                n_jobs=args.preselect_n_jobs,
                cl_input=null_cl_input, cl_amplitude=args.lrt_null_cl_amplitude,
                draw=getattr(args, "null_draw", "pixel"),
            )
            _keep = [s for s, p in zip(_selected, _isd_sig["p_values"])
                     if p <= preselect_p_threshold]
            _selected = _keep if _keep else _selected[:1]
            _presel_isd = _isd_sig
            print(f"    Selected {len(_selected)}/{n_sys} templates "
                  f"(p ≤ {preselect_p_threshold}): {_selected}")
        else:
            print(f"    Selected {len(_selected)}/{n_sys} templates: {_selected}")

        _presel_result   = _pre
        _presel_indices  = _selected
        delta_t_decontam = delta_t[_selected]

    # ISD needs a mock-calibrated Delta chi^2_68 for its stopping rule; without
    # one the threshold is in raw Delta chi^2 units and the iteration keeps
    # re-selecting templates it has already corrected.  It is built here for the
    # templates ISD fits, on equal-occupancy bins, with the degree of each ISD
    # method; the realisations are kept for the over-correction bias of w(theta).
    _isd_chi2_68_by_method = {}
    _isd_mock_fields = None
    if any(m in _methods_to_run for m in ("ISD-1", "ISD-3")):
        if args.isd_n_mocks > 0:
            from sys_mapping.diagnostics import isd_template_significance as _isd_sig_fn
            _z_min_i, _z_max_i = _parse_z_range(sample_id)
            print(f"  Calibrating ISD threshold on {args.isd_n_mocks} "
                  "systematic-free GLASS mocks ...")
            _isd_null = _isd_sig_fn(
                delta_g, delta_t_decontam, good_pix, nside,
                n_total=0, n_total_footprint=int(len(ra_gal)),
                z_edges=np.array([_z_min_i, _z_max_i]),
                nz=np.array([float(len(ra_gal))]),
                n_mocks=args.isd_n_mocks, poly_order=3, binning="quantile",
                seed=0, rand_factor=2, n_jobs=args.preselect_n_jobs,
                cl_input=null_cl_input, cl_amplitude=args.lrt_null_cl_amplitude,
                draw=getattr(args, "null_draw", "pixel"),
                return_mocks=True,
            )
            _isd_mock_fields = _isd_null["mock_fields"]
            # One threshold per degree, from the same realisations: the cubic
            # Delta chi^2 has more freedom than the linear one, so a cubic null
            # would set the ISD-1 threshold too high and under-correct.
            for _m_isd in ("ISD-1", "ISD-3"):
                _ord = int(_m_isd.split("-")[1])
                _isd_chi2_68_by_method[_m_isd] = np.percentile(np.array([
                    sm.snr_template_ranking(_f, delta_t_decontam, method="isd",
                                            poly_order=_ord, binning="quantile")
                    for _f in _isd_mock_fields]), 68, axis=0)
                print(f"  {_m_isd} chi2_68 = "
                      f"{np.array2string(_isd_chi2_68_by_method[_m_isd], precision=1)}")

    all_method_results = {}
    for _meth in _METHOD_ORDER:
        if _meth not in _methods_to_run:
            continue
        print(f"  Running {_meth} ...")
        try:
            all_method_results[_meth] = sm.run_decontamination(
                _meth, delta_g, delta_t_decontam,
                n_walkers=n_walkers, n_steps=n_steps, n_burn=n_burn,
                seed=42, progress=_meth.startswith("MCMC"),
                sampler=args.sampler, n_chains=args.n_chains,
                nuts_n_warmup=args.nuts_warmup, nuts_n_samples=args.nuts_samples,
                isd_chi2_68=_isd_chi2_68_by_method.get(_meth),
                use_skewed=bool(getattr(args, "skewed", False)),
            )
            # Store pre-selection metadata in each method result
            if preselect:
                all_method_results[_meth]["preselect_indices"] = _presel_indices
                all_method_results[_meth]["preselect_result"]  = _presel_result
                all_method_results[_meth]["preselect_isd"]     = _presel_isd
            print(f"    {_meth}: {all_method_results[_meth]['elapsed_s']:.1f}s")
        except Exception as _exc:
            import warnings
            warnings.warn(f"{_meth} failed: {_exc}")
        # Compute sigma_hat from residuals for non-MCMC methods
        _n_decontam = delta_t_decontam.shape[0]
        _res_sh = all_method_results.get(_meth, {})
        if (_res_sh.get("sigma_hat") is None
                and _res_sh.get("a_hat") is not None):
            _a_sh = np.asarray(_res_sh["a_hat"])
            if _a_sh.shape == (_n_decontam,):
                _resid_sh = delta_g - _a_sh @ delta_t_decontam
                _res_sh["sigma_hat"] = float(np.sqrt(np.mean(_resid_sh ** 2)))

    # ── Partial-mode early return ─────────────────────────────────────────
    if _partial_mode:
        import datetime
        _slug = "_".join(sorted(_methods_to_run)).replace("/", "-")
        _partial: dict = {
            "schema_version": 1,
            "sample_id": sample_id,
            "methods_run": sorted(_methods_to_run),
            "timestamp_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "n_sys": n_sys,
            "n_good": int(n_good),
            "n_galaxies": int(len(ra_gal)),
            "template_names": template_names,
            # The basis the amplitudes below are in.  An amplitude quoted without
            # it is not comparable between templates, let alone between runs.
            "template_basis": {
                "standardised_on": ("load-time" if args.no_footprint_standardise
                                                else "footprint"),
                "rms_before": [float(v) for v in _tpl_rms_raw],
                "mean_before": [float(v) for v in _tpl_mean_raw],
            },
        }
        for meth in sorted(_methods_to_run):
            res = all_method_results.get(meth, {})
            sub: dict = {"elapsed_s": res.get("elapsed_s")}
            a = res.get("a_hat")
            if a is not None:
                sub["a_hat"] = (a.tolist() if hasattr(a, "tolist") else list(a))
            cov_a = res.get("cov_a")
            if cov_a is not None:
                sub["var_a"] = np.diag(cov_a).tolist()
            if meth == "ElasticNet":
                _cv = res.get("cv_info") or {}
                sub["cv_alpha"]    = _cv.get("alpha_reg")
                sub["cv_l1_ratio"] = _cv.get("l1_ratio")
            sub["sigma_hat"] = res.get("sigma_hat")
            if meth in ("MCMC-add", "MCMC-comb"):
                sub["acceptance_fraction"] = res.get("acceptance_fraction")
            _partial[meth] = sub
        _ppath = outdir / f"{sample_id}_NSIDE{nside:04d}_partial_{_slug}.json"
        import json as _json
        _ppath.write_text(_json.dumps(_partial, indent=2))
        print(f"  Partial results saved → {_ppath}")
        return _partial

    # ── Merge partial results from prior phases ───────────────────────────
    for _pf in sorted(outdir.glob(f"{sample_id}_NSIDE{nside:04d}_partial_*.json")):
        try:
            import json as _json2
            _pdata = _json2.loads(_pf.read_text())
            for _meth in _pdata.get("methods_run", []):
                if _meth not in all_method_results and _meth in _pdata:
                    _sub = _pdata[_meth]
                    _ah  = _sub.get("a_hat", [])
                    all_method_results[_meth] = {
                        "a_hat":     np.array(_ah) if _ah and len(_ah) == n_sys else np.zeros(n_sys),
                        "b_hat":     np.zeros(n_sys),
                        "elapsed_s": _sub.get("elapsed_s"),
                    }
        except Exception as _exc:
            import warnings
            warnings.warn(f"Could not load partial file {_pf}: {_exc}")

    res_add  = all_method_results.get("MCMC-add", {})
    res_comb = all_method_results.get("MCMC-comb", {})

    a_hat_add  = np.asarray(res_add.get("a_hat", np.zeros(n_sys)))
    b_hat_comb = np.asarray(res_comb.get("b_hat", np.zeros(n_sys)))
    var_a_add  = np.diag(res_add.get("cov_a", np.eye(n_sys)))
    var_b_comb = np.diag(res_comb.get("cov_b", np.eye(n_sys)))
    acc_add    = float(res_add.get("acceptance_fraction", float("nan")))
    acc_comb   = float(res_comb.get("acceptance_fraction", float("nan")))
    print(f"Acceptance fraction — add: {acc_add:.3f}  comb: {acc_comb:.3f}")

    # PCA-rotated templates for 2PCF correction (use R from MCMC-comb, deterministic)
    _R = res_comb.get("R")
    if _R is not None:
        delta_t_rot = _R @ delta_t
    else:
        from sys_mapping.correction import rotate_templates as _rt
        delta_t_rot, _R, _ = _rt(delta_t)

    # ── Calibrated detection significance ─────────────────────────────────
    # The independent-pixel significance |a_i| / sigma_iid fires on most clean
    # realisations of a clustered field: its error is several times too small, and
    # the number reported is the largest over the templates.  Score the amplitudes
    # against their scatter across uncontaminated realisations drawn with this
    # sample's matched spectrum, and the largest against the largest of each.
    _significance = None
    _cov_sandwich = None
    if getattr(args, "significance_n_mocks", 0) > 0:
        _zs0, _zs1 = _parse_z_range(sample_id)
        print(f"\nCalibrating detection significance on {args.significance_n_mocks} "
              f"uncontaminated realisations ...", flush=True)
        _sig_null = null_overdensity_fields(
            args.significance_n_mocks, nside, good_pix, int(len(ra_gal)),
            np.array([_zs0, _zs1]), np.array([float(len(ra_gal))]),
            seed=args.significance_seed,
            cl_input=null_cl_input, cl_amplitude=args.lrt_null_cl_amplitude,
            draw=getattr(args, "null_draw", "pixel"))
        _sig = sm.calibrated_template_significance(delta_g, delta_t, _sig_null)
        # The same realisations calibrate the amplitude covariance the two-point
        # correction debiases with: the independent-pixel covariance of a fit is too
        # small on a clustered field, and four of the six methods have none at all.
        _cov_sandwich = sm.mock_sandwich_covariance(delta_t, _sig_null)
        _a_iid = np.linalg.lstsq(delta_t.T, delta_g, rcond=None)[0]
        _res = delta_g - _a_iid @ delta_t
        _sd_iid = np.sqrt(np.diag(np.var(_res) * len(delta_g) / (len(delta_g) - n_sys)
                                  * np.linalg.inv(delta_t @ delta_t.T)))
        _significance = {
            "method": "OLS amplitude scored against uncontaminated realisations",
            "n_null": _sig["n_null"],
            "p_value_floor": 1.0 / (1 + _sig["n_null"]),
            "significance": [float(v) for v in _sig["significance"]],
            "p_values": [float(v) for v in _sig["p_values"]],
            "family_wise_p": _sig["family_wise_p"],
            # sigma_calibrated / sigma_iid per template: by how much the independent-pixel
            # error understates the scatter on this sample's clustering.
            "inflation": [float(v) for v in _sig["sigma"] / np.where(_sd_iid > 0, _sd_iid, np.nan)],
        }
        _top = int(np.argmax(_sig["significance"]))
        print(f"  most significant: {template_names[_top]} at {_sig['significance'][_top]:.2f} "
              f"calibrated; family-wise p = {_sig['family_wise_p']:.4f} "
              f"(floor {1.0 / (1 + _sig['n_null']):.4f}); inflation median "
              f"{np.nanmedian(_significance['inflation']):.1f}", flush=True)

    # ── LRT ───────────────────────────────────────────────────────────────
    # Empirical LRT null (set only when --lrt-null-mocks>0 AND both chains sampled).
    # Bind it up-front so the params dict below is safe even when MCMC-comb fails
    # (e.g. NaN acceptance on a stale/float32 env → no flat_chain → the else branch).
    _null_lambda = None
    if res_add.get("flat_chain") is not None and res_comb.get("flat_chain") is not None:
        # Refine both to true maxima before differencing their log-likelihoods.
        # The chains live in the PCA-rotated basis, which is the basis
        # delta_t_rot supplies below, so refine there.
        _skewed = bool(getattr(args, "skewed", False))
        # MCMC-add is always Gaussian; under --skewed the nested pair is additive+gamma
        # against combined+gamma, so the additive start gains gamma = 0.
        _th_add0 = sm.posterior_median_params(res_add["flat_chain"])
        if _skewed:
            _th_add0 = np.append(_th_add0, 0.0)
        theta_add = sm.refine_to_mle(_th_add0, delta_g, delta_t_rot, model="additive",
                                     use_skewed=_skewed)
        theta_comb = sm.refine_to_mle(
            sm.posterior_median_params(res_comb["flat_chain"]),
            delta_g, delta_t_rot, model="combined", use_skewed=_skewed)
        # The same batched maximiser the mock null uses, on the data: keep, per model,
        # whichever maximum has the higher likelihood, so data and null are maximised by
        # the same means and neither is reported below a point the other found.
        _mx = sm.lrt_from_maxima(delta_g, delta_t, use_skewed=_skewed)
        _n_lrt = delta_t.shape[0]
        _ll_add = sm.make_log_likelihood(_n_lrt, "additive", _skewed)
        _ll_comb = sm.make_log_likelihood(_n_lrt, "combined", _skewed)

        def _to_rot(theta, n_amp):
            out = np.array(theta, dtype=float)
            for blk in range(n_amp):
                out[blk * _n_lrt:(blk + 1) * _n_lrt] = _R @ out[blk * _n_lrt:(blk + 1) * _n_lrt]
            return out

        for _name, _fn, _n_amp in (("add", _ll_add, 1), ("comb", _ll_comb, 2)):
            _cand = _to_rot(_mx["theta_null" if _name == "add" else "theta_alt"][0], _n_amp)
            _cur = theta_add if _name == "add" else theta_comb
            _l_cand = float(_fn(jnp.asarray(_cand), jnp.asarray(delta_g), jnp.asarray(delta_t_rot)))
            _l_cur = float(_fn(jnp.asarray(_cur), jnp.asarray(delta_g), jnp.asarray(delta_t_rot)))
            if _l_cand > _l_cur:
                if _name == "add":
                    theta_add = _cand
                else:
                    theta_comb = _cand
        # Mock-calibrated null (opt-in): the Wilks χ² is overconfident on the correlated field.
        if getattr(args, "lrt_null_mocks", 0) > 0:
            print(f"\nBuilding LRT mock null ({args.lrt_null_mocks} uncontaminated fits) …", flush=True)
            _lz_min, _lz_max = _parse_z_range(sample_id)     # local — independent of pre-selection
            _lrt_z_edges = np.array([_lz_min, _lz_max])
            _lrt_nz = np.array([float(len(ra_gal))])
            _null_lambda = build_lrt_null(
                args.lrt_null_mocks, nside, good_pix, delta_t, _lrt_z_edges, _lrt_nz,
                int(len(ra_gal)), args.lrt_null_seed, args.sampler,
                args.nuts_warmup, args.nuts_samples, args.n_chains,
                cl_amplitude=args.lrt_null_cl_amplitude,
                cl_input=null_cl_input,
                use_skewed=_skewed,
                draw=getattr(args, "null_draw", "pixel"),
                method=getattr(args, "lrt_null_method", "maxima"),
            )
        lrt = sm.likelihood_ratio_test(
            delta_g, delta_t_rot, theta_add, theta_comb,
            null_model="additive", alt_model="combined", use_skewed=_skewed,
            significance=0.05, null_lambda=_null_lambda,
        )
        print(f"\nLRT  λ_LR={lrt.lambda_lr:.2f}  p={lrt.p_value:.4f}  "
              f"reject_null={lrt.reject_null}  [{lrt.calibration}]")
    else:
        from collections import namedtuple
        _LRTResult = namedtuple("LRTResult",
                                ["lambda_lr", "p_value", "n_dof", "reject_null", "calibration"])
        lrt = _LRTResult(lambda_lr=float("nan"), p_value=float("nan"), n_dof=0,
                         reject_null=False, calibration="failed")
        _miss = "MCMC-add" if res_add.get("flat_chain") is None else "MCMC-comb"
        print(f"\nLRT SKIPPED — {_miss} produced no chain "
              f"(acc add={acc_add:.3f} comb={acc_comb:.3f}). "
              f"NaN acceptance usually means float64 is off / a stale sys_mapping on this env.",
              flush=True)

    # ── w(θ) ──────────────────────────────────────────────────────────────
    print("\nMeasuring w(θ) …")
    theta_arcmin, w_obs = sm.measure_two_point_function(
        ra_gal, dec_gal, ra_rand, dec_rand,
        min_sep=0.5, max_sep=300.0, nbins=30, sep_units="arcmin",
    )

    # Template correlations in the rotated basis, the full (n_sys, n_sys, n_theta)
    # matrix, measured on the GALAXIES.  Auto terms alone assume the rotated
    # templates are uncorrelated at every separation, but the PCA rotation
    # diagonalises their covariance at zero lag only, and on LS10 the neglected
    # cross terms are a median 22.5 % of the correction at NSIDE 64.  The galaxies rather than
    # the pixel centres, because no two centres are closer than the pixel scale, so a
    # pixel-grid correlation has no support below it while a template is constant
    # within a pixel and its correct correlation there is its covariance.
    _pix_gal = hp.ang2pix(nside, ra_gal, dec_gal, lonlat=True)
    _slot = np.full(hp.nside2npix(nside), -1, dtype=np.int64)
    _slot[np.where(good_pix)[0]] = np.arange(int(good_pix.sum()))
    _gal_slot = _slot[_pix_gal]
    _in_fp = _gal_slot >= 0
    try:
        if args.ct_from_pixels:
            _lon, _lat = hp.pix2ang(nside, np.where(good_pix)[0], lonlat=True)
            _k = delta_t_rot
            print("!! --ct-from-pixels: the template correlations are zero below the "
                  "pixel scale", flush=True)
        else:
            _lon, _lat = ra_gal[_in_fp], dec_gal[_in_fp]
            _k = delta_t_rot[:, _gal_slot[_in_fp]]
            print(f"Template correlations from {_in_fp.sum():,} galaxies "
                  f"({(~_in_fp).sum():,} outside the footprint), "
                  f"at most {args.ct_max_galaxies:,}", flush=True)
        if args.ct_auto_only:
            ct_rot = np.zeros((n_sys, len(theta_arcmin)))
            for i in range(n_sys):
                ct_rot[i] = sm.measure_kk_correlation_treecorr(
                    *_subsample(_lon, _lat, _k[i], args.ct_max_galaxies),
                    min_sep=0.5, max_sep=300.0, nbins=30)[1]
            print("!! --ct-auto-only: the cross-template terms are neglected", flush=True)
        else:
            _, ct_rot = sm.template_correlation_matrix(
                _lon, _lat, _k, min_sep=0.5, max_sep=300.0, nbins=30,
                max_points=args.ct_max_galaxies)
    except Exception as e:
        raise RuntimeError(f"template correlation measurement failed: {e}") from e

    # The correction runs in the rotated basis, so the calibrated covariance is rotated
    # with the templates.  Without the significance realisations there is none, and the
    # per-method fallback below is each fit's own covariance, or none.
    _R_corr = np.asarray(res_comb.get("R", np.eye(n_sys)))
    _cov_sand_rot = (_R_corr @ _cov_sandwich @ _R_corr.T
                     if _cov_sandwich is not None else None)
    _cov_source = "sandwich" if _cov_sand_rot is not None else "fit"

    # Two-point correction (combined model, rotated basis)
    _ca_comb = _cov_sand_rot if _cov_sand_rot is not None else res_comb.get("cov_a_rot")
    _cb_comb = res_comb.get("cov_b_rot")
    w_corr_comb, cov_w_comb = correct_two_point_function(
        w_obs, np.asarray(res_comb.get("a_rot", np.zeros(n_sys))),
        np.asarray(res_comb.get("b_rot", np.zeros(n_sys))),
        np.diag(_ca_comb) if _ca_comb is not None else np.zeros(n_sys),
        np.diag(_cb_comb) if _cb_comb is not None else np.zeros(n_sys), ct_rot,
        cov_a=_ca_comb, cov_b=_cb_comb, return_cov=True,
    )
    # Additive model correction
    _ca_add = _cov_sand_rot if _cov_sand_rot is not None else res_add.get("cov_a_rot")
    w_corr_add, cov_w_add = correct_two_point_function(
        w_obs, np.asarray(res_add.get("a_rot", np.zeros(n_sys))),
        np.zeros(n_sys),
        np.diag(_ca_add) if _ca_add is not None else np.zeros(n_sys),
        np.zeros(n_sys), ct_rot,
        cov_a=_ca_add, return_cov=True,
    )

    # ── Per-galaxy weights: all 6 methods ─────────────────────────────────
    _METHOD_COL_W = [
        ("OLS",        "a_hat", "WEIGHT_OLS"),
        ("ElasticNet", "a_hat", "WEIGHT_ENET"),
        ("ISD-1",      "a_hat", "WEIGHT_ISD1"),
        ("ISD-3",      "a_hat", "WEIGHT_ISD3"),
        ("MCMC-add",   "a_hat", "WEIGHT_ADD"),
        ("MCMC-comb",  "b_hat", "WEIGHT_COMB"),
    ]
    pix_gal = hp.ang2pix(nside, np.radians(90 - dec_gal), np.radians(ra_gal))
    fits_cols = []
    for _mw, _pk, _cn in _METHOD_COL_W:
        # A method that did not run (ISD by default) gets no column.
        if _mw.startswith("ISD") and _mw not in all_method_results:
            continue
        _wm = method_weight_map(all_method_results.get(_mw, {}), good_pix, n_pix,
                                label=f"{_mw}->{_cn}")
        _wg = np.where(good_pix[pix_gal], _wm[pix_gal], 1.0)
        fits_cols.append(fits.Column(name=_cn, format="D", array=_wg))
    # WEIGHT_SYS is an alias for WEIGHT_COMB, selected by name rather than by
    # position: taking fits_cols[-1] made it depend on the ordering of the loop
    # above, so reordering _METHOD_COL_W would silently change which method the
    # recommended default column carried.
    _i_comb = next(i for i, c in enumerate(fits_cols) if c.name == "WEIGHT_COMB")
    fits_cols.append(fits.Column(name="WEIGHT_SYS", format="D",
                                 array=fits_cols[_i_comb].array.copy()))

    def _safe_float(v, fallback=-999.0):
        f = float(v)
        return fallback if not np.isfinite(f) else f

    fits_path = outdir / f"{sample_id}_NSIDE{nside:04d}_WEIGHTS.fits"
    _hdr = fits.Header()
    # Version the weight convention so a file can be told apart from one written
    # under the older linear reconstruction, which differed for ISD and
    # MCMC-comb and used a denominator floor of 0.01 rather than 0.05.
    _hdr["WEIGHTVER"] = (2 if args.no_footprint_standardise else 3,
                        "weight convention version")
    _hdr["TPLBASIS"] = ("load-time" if args.no_footprint_standardise else "footprint",
                        "where the template basis was standardised")
    _hdr["WEIGHTCON"] = ("library", "weights taken from run_decontamination")
    _hdr["WMAXCLIP"]  = (20.0, "max weight; denominator floor 1/WMAXCLIP")
    _hdr["SAMPLE"]  = sample_id[:68]
    _hdr["NSIDE"]   = nside
    _hdr["N_SYS"]   = n_sys
    _hdr["LRT_LAM"] = _safe_float(lrt.lambda_lr)
    _hdr["LRT_P"]   = _safe_float(lrt.p_value)
    _hdr["LRT_REJ"] = bool(lrt.reject_null)
    _hdr["LRT_CAL"] = getattr(lrt, "calibration", "chi2")
    _hdr["W_SYS"]   = "alias for WEIGHT_COMB - recommended default"
    fits.BinTableHDU.from_columns(fits_cols, header=_hdr).writeto(str(fits_path), overwrite=True)
    print(f"All-method weights saved: {fits_path}")

    # ── Save JSON params ──────────────────────────────────────────────────
    json_path = outdir / f"{sample_id}_NSIDE{nside:04d}_params.json"
    params_dict = {
        "sample_id": sample_id,
        "nside": nside,
        "n_sys": n_sys,
        "template_names": template_names,
        # Indices into template_names of the templates the methods fitted (all of
        # them without pre-selection); the ISD step records index this subset.
        "preselect_indices": (None if _presel_indices is None
                              else [int(i) for i in _presel_indices]),
        # The basis the amplitudes below are in.  An amplitude quoted without
        # it is not comparable between templates, let alone between runs.
        "template_basis": {
            "standardised_on": ("load-time" if args.no_footprint_standardise
                                else "footprint"),
            "rms_before": [float(v) for v in _tpl_rms_raw],
            "mean_before": [float(v) for v in _tpl_mean_raw],
        },
        "significance": _significance,
        "a_hat_add": a_hat_add.tolist(),
        "b_hat_comb": b_hat_comb.tolist(),
        "var_a_add": var_a_add.tolist(),
        "var_b_comb": var_b_comb.tolist(),
        "lrt": {
            "lambda_lr": float(lrt.lambda_lr),
            "p_value": float(lrt.p_value),
            "n_dof": int(lrt.n_dof),
            "reject_null": bool(lrt.reject_null),
            "calibration": getattr(lrt, "calibration", "chi2"),
            # χ² p for comparison + the empirical null summary (present when mock-calibrated)
            "p_chi2": float(_chi2.sf(lrt.lambda_lr, df=lrt.n_dof)),
            "n_null": (int(np.size(_null_lambda)) if _null_lambda is not None else 0),
            # The amplitude is recorded only when it set the spectrum: with a
            # matched spectrum it was ignored, and grouping on it groups on a no-op.
            "null_cl_source": ("matched spectrum: " + str(args.lrt_null_cl_file))
                              if null_cl_input is not None else
                              "parametric power law (not calibrated)",
            "null_cl_amplitude": (None if null_cl_input is not None else
                                  args.lrt_null_cl_amplitude),
            "null_lambda_mean": (float(np.mean(_null_lambda)) if _null_lambda is not None else None),
            "null_lambda_max": (float(np.max(_null_lambda)) if _null_lambda is not None else None),
            "null_lambda": ([float(x) for x in np.asarray(_null_lambda)]
                            if _null_lambda is not None else None),
        },
        "acceptance_fraction_add": float(acc_add),
        "acceptance_fraction_comb": float(acc_comb),
        "sigma_hat_add": _safe_float(res_add.get("sigma_hat", float("nan"))),
        "sigma_hat_comb": _safe_float(res_comb.get("sigma_hat", float("nan"))),
        "n_galaxies": int(len(ra_gal)),
        "n_good_pix": int(n_good),
        # Every method's amplitudes, not only the two MCMC ones.  Without this the
        # ISD and ElasticNet columns of the results tables have no persisted
        # provenance: they were printed to stdout, used to build the weights, and
        # then discarded, so no published ISD amplitude could be re-derived from a
        # campaign output.  ISD's step record goes with them, because a_hat is the
        # linear projection of the fitted curve and cannot show what a cubic found.
        "methods": {
            _m: {
                "a_hat": np.asarray(_r.get("a_hat", [])).tolist(),
                "b_hat": np.asarray(_r.get("b_hat", [])).tolist(),
                "sigma_hat": _safe_float(_r.get("sigma_hat", float("nan"))),
                "elapsed_s": _safe_float(_r.get("elapsed_s", float("nan"))),
                "rms_a_hat": _safe_float(
                    float(np.sqrt(np.mean(np.square(
                        np.asarray(_r.get("a_hat", [0.0]), dtype=float)))))),
                **({
                    "isd_poly_order": _r.get("isd_poly_order"),
                    "n_steps": _r.get("n_iterations"),
                    "stopped_on": _r.get("isd_stopped_on"),
                    "calibrated": _r.get("isd_calibrated"),
                    "n_floored": _r.get("isd_n_floored"),
                    "significance": np.asarray(
                        _r.get("isd_significance", [])).tolist(),
                    "steps": [
                        {"template": int(_st["template"]),
                         "significance": float(_st["significance"]),
                         "coeffs": np.asarray(_st["coeffs"], dtype=float).tolist()}
                        for _st in (_r.get("isd_steps") or [])
                    ],
                } if _r.get("isd_steps") is not None else {}),
            }
            for _m, _r in sorted(all_method_results.items())
        },
    }
    json_path.write_text(json.dumps(params_dict, indent=2))
    print(f"Params saved: {json_path}")

    # ── Compute corrected 2PCF for all 6 methods ─────────────────────────
    _METHOD_ORDER_LS10 = ["OLS", "ElasticNet", "ISD-1", "ISD-3", "MCMC-add", "MCMC-comb"]
    _R_ls10 = np.asarray(res_comb.get("R", np.eye(n_sys)))
    _all_w_corr_ls10 = {}
    _all_w_corr_err = {}
    _isd_wtheta = {}
    _isd_w_fields = None
    for _mls in _METHOD_ORDER_LS10:
        _rls = all_method_results.get(_mls, {})
        if _rls.get("wtheta_route") == "weights" and _rls.get("weights") is not None:
            # A weighting method: w(theta) from the weighted pairs, debiased on the
            # null that calibrated its threshold.  Projecting its curve onto a
            # linear a_hat and subtracting template cross terms overshoots.
            print(f"  {_mls}: weighted w(θ), over-correction bias from "
                  f"{0 if _isd_mock_fields is None else len(_isd_mock_fields)} mocks",
                  flush=True)
            try:
                _iw = isd_debiased_wtheta(
                    _rls, _mls, ra_gal, dec_gal, ra_rand, dec_rand, _gal_slot,
                    delta_t_decontam, mock_fields=_isd_mock_fields,
                    isd_kwargs={"isd_chi2_68": _isd_chi2_68_by_method.get(_mls)},
                    w_fields=_isd_w_fields,
                    max_points=args.isd_debias_max_galaxies)
                _isd_w_fields = _iw["w_fields"]
                _all_w_corr_ls10[_mls] = _iw["w_corr"]
                _all_w_corr_err[_mls] = np.asarray(_iw["w_corr_err"]).tolist()
                _isd_wtheta[_mls] = {k: np.asarray(_iw[k]).tolist()
                                     for k in ("w_weighted", "bias", "bias_scatter")}
                _isd_wtheta[_mls]["n_mocks"] = int(_iw["n_mocks"])
                if _iw["n_mocks"] == 0:
                    print(f"!! {_mls}: no null realisations (--isd-n-mocks 0), so "
                          "w(θ) is weighted but not debiased", flush=True)
            except Exception as _exc_iw:
                print(f"  WARNING: {_mls} weighted w(θ) failed ({_exc_iw})", flush=True)
                _all_w_corr_ls10[_mls] = np.full_like(w_obs, np.nan)
            continue
        _a_ls = np.asarray(_rls.get("a_hat", np.zeros(n_sys)))
        if _a_ls.shape != (n_sys,):
            _a_ls = np.zeros(n_sys)
        _b_ls = np.asarray(_rls.get("b_hat", np.zeros(n_sys)))
        if _b_ls.shape != (n_sys,):
            _b_ls = np.zeros(n_sys)
        if _mls in ("MCMC-add", "MCMC-comb") and _rls.get("a_rot") is not None:
            _ar_ls = np.asarray(_rls["a_rot"])
            _b_rot = _rls.get("b_rot")
            _br_ls = np.asarray(_b_rot if _b_rot is not None else np.zeros(n_sys))
            _va_ls = np.diag(np.asarray(_rls["cov_a_rot"])) if _rls.get("cov_a_rot") is not None else np.zeros(n_sys)
            _vb_ls = np.diag(np.asarray(_rls["cov_b_rot"])) if _rls.get("cov_b_rot") is not None else np.zeros(n_sys)
            _ca_ls, _cb_ls = _rls.get("cov_a_rot"), _rls.get("cov_b_rot")
        else:
            _ar_ls = _R_ls10 @ _a_ls
            _br_ls = _R_ls10 @ _b_ls
            _ca_ls = _cb_ls = None
        # The calibrated covariance of the significance realisations, when there is one:
        # it is the covariance of the linear estimator on this basis, and the closest
        # available for the regression methods, which carry none of their own.
        if _cov_sand_rot is not None:
            _ca_ls = _cov_sand_rot
        _va_ls = np.diag(_ca_ls) if _ca_ls is not None else np.zeros(n_sys)
        _vb_ls = np.diag(_cb_ls) if _cb_ls is not None else np.zeros(n_sys)
        try:
            _all_w_corr_ls10[_mls], _cw_ls = correct_two_point_function(
                w_obs, _ar_ls, _br_ls, _va_ls, _vb_ls, ct_rot,
                cov_a=_ca_ls, cov_b=_cb_ls, return_cov=True)
            _all_w_corr_err[_mls] = np.sqrt(np.clip(np.diag(_cw_ls), 0.0, None)).tolist()
        except Exception:
            _all_w_corr_ls10[_mls] = np.full_like(w_obs, np.nan)

    # ── Diagnostic plot: all 6 methods (shared helper) ────────────────────
    _plot_wtheta_figure(theta_arcmin, w_obs, _all_w_corr_ls10,
                        sample_id, nside, len(ra_gal), outdir, docs_dir,
                        w_corr_err=_all_w_corr_err)

    # Persist the corrected curves, not only the figure.  Only --figures-only
    # wrote them, so a full run left the one quantity a post-condition needs to
    # check -- whether the correction overshot the signal -- recoverable only by
    # re-deriving it.  The negative-w_corr guard fires in the log; this is what
    # lets a campaign check every cell afterwards.
    _wdata_path = outdir / f"{sample_id}_NSIDE{nside:04d}_wtheta_data.json"
    _wdata_path.write_text(json.dumps({
        "theta_arcmin": np.asarray(theta_arcmin).tolist(),
        "w_obs": np.asarray(w_obs).tolist(),
        "all_w_corr": {m: np.asarray(v).tolist()
                       for m, v in _all_w_corr_ls10.items()},
        # One sigma from the amplitude covariance, propagated by the parametric
        # bootstrap of correct_two_point_function; the measurement covariance of
        # w_obs is not included.
        "all_w_corr_err": _all_w_corr_err,
        "amplitude_covariance": _cov_source,
        # The weighting methods: w(theta) with the weights, the subtracted
        # over-correction bias and its scatter across mocks.  Their entry in
        # all_w_corr_err is the error of the subtracted mean only.
        "isd_wtheta": _isd_wtheta,
    }))
    print(f"w(θ) data saved: {_wdata_path}", flush=True)

    # ── Weight maps and histograms: all 6 methods ────────────────────────
    _regen_weight_figures(sample_id, nside, templates, good_pix,
                          all_method_results, n_sys, n_pix, outdir, docs_dir)

    return {
        "sample_id": sample_id,
        "nside": int(nside),
        "data_file": str(data_file),
        "rand_file": str(rand_file),
        "weights_file": str(fits_path),
        "params_file": str(json_path),
    }


# ── Summary YAML ───────────────────────────────────────────────────────────

def write_summary(entries, nside, output_dir):
    """One summary per resolution, since --min-per-pixel runs samples at several."""
    groups = {}
    for e in entries:
        groups.setdefault(int(e.get("nside", nside)), []).append(e)
    for ns, group in sorted(groups.items()):
        summary_path = Path(output_dir) / f"summary_NSIDE{ns:04d}.yaml"
        with open(summary_path, "w") as f:
            yaml.dump({"nside": ns, "samples": group}, f, default_flow_style=False)
        print(f"\nSummary written: {summary_path}")


# ── Incremental RST documentation update ──────────────────────────────────────

def _format_method_stats_table(sample_id, nside, output_dir):
    """Return an RST csv-table block with per-method goodness-of-fit statistics."""
    import math as _math
    out = Path(output_dir)
    slug = f"{sample_id}_NSIDE{nside:04d}"
    METHOD_ORDER = ["OLS", "ElasticNet", "ISD-1", "ISD-3", "MCMC-add", "MCMC-comb"]
    rows = []
    pfile = out / f"{slug}_params.json"
    pdata = json.loads(pfile.read_text()) if pfile.exists() else {}
    n_good = pdata.get("n_good_pix")
    if not n_good:
        # Older params.json files lack n_good_pix; read from any partial JSON
        for _mf in METHOD_ORDER:
            _pjf = out / f"{slug}_partial_{_mf}.json"
            if _pjf.exists():
                _ng = json.loads(_pjf.read_text()).get("n_good")
                if _ng:
                    n_good = int(_ng)
                    break
    for meth in METHOD_ORDER:
        sub = {}
        pjson = out / f"{slug}_partial_{meth}.json"
        if pjson.exists():
            sub = json.loads(pjson.read_text()).get(meth, {})
        if meth == "MCMC-comb" and not sub.get("sigma_hat") and pdata:
            _cmb = pdata.get("combined_model", {})
            sub = {
                "sigma_hat": (pdata.get("sigma_hat_comb") or _cmb.get("sigma_hat")),
                "acceptance_fraction": (pdata.get("acceptance_fraction_comb")
                                        or _cmb.get("acceptance_fraction")),
            }
        elif meth == "MCMC-add" and not sub.get("sigma_hat") and pdata:
            if not sub:
                _add = pdata.get("additive_model", {})
                sub = {
                    "sigma_hat": (pdata.get("sigma_hat_add") or _add.get("sigma_hat")),
                    "acceptance_fraction": (pdata.get("acceptance_fraction_add")
                                            or _add.get("acceptance_fraction")),
                }
        sigma = sub.get("sigma_hat")
        acc   = sub.get("acceptance_fraction")
        elaps = sub.get("elapsed_s")
        if sigma is not None and n_good and sigma > 0:
            ln_L = -n_good / 2.0 * (1.0 + _math.log(2.0 * _math.pi) + 2.0 * _math.log(sigma))
            ln_L_str = f"{ln_L:.1f}"
        else:
            ln_L_str = "—"
        rows.append((
            meth,
            f"{sigma:.4f}" if sigma is not None else "—",
            ln_L_str,
            f"{acc:.3f}"   if acc is not None else "—",
            f"{elaps:.0f}" if elaps is not None else "—",
        ))
    lrt_str = "—"
    lrt = pdata.get("lrt", {})
    lam = lrt.get("lambda_lr")
    pv  = lrt.get("p_value")
    dof = lrt.get("n_dof")
    rej = lrt.get("reject_null") or lrt.get("reject_additive")
    if lam is not None and lam == lam and np.isfinite(float(lam)):
        lrt_str = (f"λ={float(lam):.1f}  p={float(pv):.2e}"
                   f"  dof={dof}  reject={'yes' if rej else 'no'}")
    lines = [
        ".. csv-table:: Goodness-of-fit statistics per method",
        '   :header: "Method", "σ_hat", "ln L", "acc_frac", "elapsed (s)"',
        "   :widths: 14, 12, 14, 12, 12",
        "",
    ]
    for row in rows:
        lines.append(f'   "{row[0]}", "{row[1]}", "{row[2]}", "{row[3]}", "{row[4]}"')
    lines.append(f'   "LRT (add vs. comb)", "{lrt_str}", "", "", ""')
    lines.append("")
    return "\n".join(lines)


def isd_summary_row(sid, nside, method_tag, output_dir, *, names=(), elapsed=0.0):
    """One csv-table row of an ISD method: steps, stopping reason, templates, floors.

    The step record is read from the sample's ``params.json`` in ``output_dir``;
    step indices refer to the fitted (pre-selected) templates and are mapped back
    to ``template_names`` through ``preselect_indices``.
    """
    isd, pre_idx = {}, None
    names = list(names)
    if output_dir is not None:
        pf = Path(output_dir) / f"{sid}_NSIDE{nside:04d}_params.json"
        if pf.exists():
            pd_ = json.loads(pf.read_text())
            isd = pd_.get("methods", {}).get(method_tag, {})
            names = names or list(pd_.get("template_names", []))
            pre_idx = pd_.get("preselect_indices")
            elapsed = elapsed or isd.get("elapsed_s") or 0.0
    sel = [int(st.get("template", -1)) for st in (isd.get("steps") or [])]
    if pre_idx:
        sel = [pre_idx[j] if 0 <= j < len(pre_idx) else -1 for j in sel]
    sel_names = ", ".join(dict.fromkeys(
        names[j] if 0 <= j < len(names) else str(j) for j in sel)) or "—"
    return (f'   "{sid[:40]}", "{isd.get("n_steps", "—")}", '
            f'"{isd.get("stopped_on", "—")}", "{sel_names[:60]}", '
            f'"{isd.get("n_floored", "—")}", "{float(elapsed):.1f}"')


def update_ls10_rst(method_tag: str, entries: list,
                    output_dir: str = None, nside: int = 64) -> None:
    """Append or replace a sentinel-bounded section in results_ls10.rst.

    Called after each method phase to make fast results immediately browsable.
    """
    import re
    import datetime

    rst_path = Path(__file__).resolve().parent.parent / "docs" / "results_ls10.rst"
    if not rst_path.exists():
        return
    if not entries:
        return

    ts = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ")
    tag_safe = method_tag.replace("-", "_").replace("+", "_")
    start_sentinel = f".. _auto-ls10-{tag_safe}-start:"
    end_sentinel   = f".. _auto-ls10-{tag_safe}-end:"

    # Build rows
    rows: list[str] = []
    for e in entries:
        sid  = e.get("sample_id", "?")
        sub  = e.get(method_tag, {})
        a_hat = sub.get("a_hat", [])
        names = e.get("template_names", [])
        elapsed = sub.get("elapsed_s") or 0.0

        if a_hat and names:
            best = int(max(range(len(a_hat)), key=lambda i: abs(a_hat[i])))
            top  = names[best] if best < len(names) else "—"
            ah   = float(a_hat[best])
        else:
            top, ah = "—", float("nan")

        if method_tag == "OLS":
            var_a = sub.get("var_a", [])
            sig = sub.get("sigma", float("nan"))
            sa  = float(var_a[best]**0.5) if var_a and best < len(var_a) else float("nan")
            rows.append(f'   "{sid[:40]}", "{top[:30]}", "{ah:+.4f}", "{sa:.4f}", "{sig:.4f}", "{elapsed:.1f}"')
        elif method_tag in ("ISD-1", "ISD-3"):
            rows.append(isd_summary_row(sid, nside, method_tag, output_dir,
                                        names=names, elapsed=elapsed))
        elif method_tag == "ElasticNet":
            alpha = sub.get("cv_alpha", float("nan"))
            l1r   = sub.get("cv_l1_ratio", float("nan"))
            n_nz  = sum(1 for a in a_hat if abs(a) > 1e-8) if a_hat else 0
            rows.append(f'   "{sid[:40]}", "{top[:30]}", "{ah:+.4f}", "{alpha or float("nan"):.4f}", "{l1r or float("nan"):.2f}", "{n_nz}", "{elapsed:.1f}"')
        elif method_tag == "MCMC-add":
            acc = sub.get("acceptance_fraction", float("nan"))
            sig = sub.get("sigma_hat", float("nan"))
            el_h = elapsed / 3600
            rows.append(f'   "{sid[:40]}", "{acc:.3f}", "{sig:.4f}", "{top[:30]}", "{ah:+.4f}", "{el_h:.2f}"')
        else:  # MCMC-comb (full results from run_sample)
            acc_a = e.get("acceptance_fraction_add", float("nan"))
            acc_c = e.get("acceptance_fraction_comb", float("nan"))
            lrt_l = e.get("lrt", {}).get("lambda_lr", float("nan"))
            lrt_p = e.get("lrt", {}).get("p_value", float("nan"))
            rej   = e.get("lrt", {}).get("reject_null", False)
            n_gal = e.get("n_galaxies", 0)
            el_h  = elapsed / 3600
            # In figures-only mode, entries carry no MCMC data — read from params.json
            if np.isnan(float(acc_a)) and output_dir is not None:
                _pf_mc = Path(output_dir) / f"{sid}_NSIDE{nside:04d}_params.json"
                if _pf_mc.exists():
                    _pd_mc = json.loads(_pf_mc.read_text())
                    # Support both new schema (top-level keys) and old schema (sub-dicts)
                    _add_mc = _pd_mc.get("additive_model", {})
                    _cmb_mc = _pd_mc.get("combined_model", {})
                    acc_a = (_pd_mc.get("acceptance_fraction_add")
                             or _add_mc.get("acceptance_fraction") or acc_a)
                    acc_c = (_pd_mc.get("acceptance_fraction_comb")
                             or _cmb_mc.get("acceptance_fraction") or acc_c)
                    _lrt_mc = _pd_mc.get("lrt", {})
                    lrt_l = _lrt_mc.get("lambda_lr", lrt_l)
                    lrt_p = _lrt_mc.get("p_value", lrt_p)
                    rej   = (_lrt_mc.get("reject_null")
                             or _lrt_mc.get("reject_additive") or rej)
                    if not n_gal:
                        n_gal = _pd_mc.get("n_galaxies", 0)
            rows.append(
                f'   "{sid[:40]}", "{n_gal:,}", "{acc_a:.3f}", "{acc_c:.3f}", '
                f'"{lrt_l:.1f}", "{lrt_p:.4f}", "{rej}", "{el_h:.2f}"'
            )

    # Build header
    if method_tag == "OLS":
        header = '"Sample", "Top template", "a_hat", "sigma_a", "sigma_OLS", "t (s)"'
        widths = "40, 30, 10, 10, 12, 8"
    elif method_tag in ("ISD-1", "ISD-3"):
        header = '"Sample", "steps", "stopped on", "templates corrected", "floored pixels", "t (s)"'
        widths = "40, 8, 12, 40, 10, 8"
    elif method_tag == "ElasticNet":
        header = '"Sample", "Top template", "a_hat", "CV alpha", "CV l1_ratio", "N non-zero", "t (s)"'
        widths = "40, 30, 10, 12, 12, 12, 8"
    elif method_tag == "MCMC-add":
        header = '"Sample", "acc", "sigma_hat", "Top template", "a_hat", "t (h)"'
        widths = "40, 10, 12, 30, 10, 10"
    else:
        header = '"Sample", "N_gal", "acc_add", "acc_comb", "lambda_LR", "p-val", "reject", "t (h)"'
        widths = "40, 12, 10, 10, 10, 8, 8, 8"

    lines_in_section = [
        "",
        f"{method_tag} estimates for the LS10 BGS samples (written {ts})",
        "-" * (len(f"{method_tag} estimates for the LS10 BGS samples (written {ts})") + 2),
        "",
        f"The run processed {len(entries)} samples.",
        "",
        f".. csv-table:: LS10 {method_tag} estimates per sample",
        f"   :header: {header}",
        f"   :widths: {widths}",
        "",
    ] + rows + [""]

    new_section = (
        "\n" + start_sentinel + "\n"
        + "\n".join(lines_in_section) + "\n"
        + end_sentinel + "\n"
    )

    text = rst_path.read_text()
    pattern = re.compile(
        re.escape(start_sentinel) + r".*?" + re.escape(end_sentinel),
        re.DOTALL,
    )
    if pattern.search(text):
        text = pattern.sub(new_section.strip(), text)
    else:
        text = text.rstrip("\n") + "\n" + new_section

    rst_path.write_text(text)
    print(f"  Updated {rst_path.name} — section [{method_tag}]")

    # When MCMC-comb finishes, also write per-sample figure blocks
    if method_tag == "MCMC-comb":
        _update_ls10_comparison_figures(entries, rst_path, output_dir, nside)


def _update_ls10_comparison_figures(entries: list, rst_path,
                                    output_dir=None, nside: int = 64) -> None:
    """Write per-sample w(θ), weight-map, weight-histogram image blocks + stats table."""
    import re
    import datetime

    ts = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ")
    start_sentinel = ".. _auto-ls10-figures-start:"
    end_sentinel   = ".. _auto-ls10-figures-end:"

    def _fig_block(sample_id, nside_val, suffix, caption):
        fname = f"{sample_id}_NSIDE{nside_val:04d}_{suffix}.png"
        return (
            f"\n.. raw:: html\n\n"
            f"   <figure style=\"text-align:center;margin:1em 0;\">\n"
            f"     <a href=\"_static/results_ls10/{fname}\" target=\"_blank\">\n"
            f"       <img src=\"_static/results_ls10/{fname}\"\n"
            f"            style=\"width:95%;max-width:1100px;\"\n"
            f"            alt=\"{caption}\">\n"
            f"     </a>\n"
            f"     <figcaption style=\"font-size:0.87em;color:#555;margin-top:0.3em;\">\n"
            f"       {caption}  Click to enlarge.\n"
            f"     </figcaption>\n"
            f"   </figure>\n"
        )

    lines = [
        "",
        f"Per-sample figures (written {ts})",
        "-" * 56,
        "",
        "Each sample has a goodness-of-fit table and three figures:",
        "",
        "* **w(θ)**: the angular correlation function before and after correction by the six methods, on log-log axes.",
        "* **Weight maps**: Mollweide projections of the per-pixel weights of the six methods, in a 2×3 grid.",
        "* **Weight histograms**: the distribution of the per-pixel weights, on a logarithmic scale.",
        "",
        ".. note::",
        "",
        "   ISD-3 weights, and ISD-1 weights for some samples, may be unreliable (see the method notes above).",
        "",
    ]

    for e in entries:
        sid = e.get("sample_id", "?")
        n_gal = e.get("n_galaxies", 0)
        label = sid.replace("LS10_VLIM_ANY_", "log M* ≥ ").replace("_Mstar_12.0", "").split("_N_")[0]
        lines.append(f"**{label}**  (N_gal = {n_gal:,})")
        lines.append("")
        if output_dir is not None and sid != "?":
            try:
                lines.append(_format_method_stats_table(sid, nside, output_dir))
            except Exception:
                pass
        lines.append(_fig_block(sid, nside, "wtheta",
            f"w(θ) before and after correction, {label}."))
        lines.append(_fig_block(sid, nside, "weight_map",
            f"Weight maps of the six methods, {label}."))
        lines.append(_fig_block(sid, nside, "weight_hist",
            f"Weight histograms of the six methods, {label}."))
        lines.append("")

    new_section = (
        "\n" + start_sentinel + "\n"
        + "\n".join(lines) + "\n"
        + end_sentinel + "\n"
    )

    text = rst_path.read_text()
    pattern = re.compile(
        re.escape(start_sentinel) + r".*?" + re.escape(end_sentinel),
        re.DOTALL,
    )
    if pattern.search(text):
        text = pattern.sub(new_section.strip(), text)
    else:
        text = text.rstrip("\n") + "\n" + new_section

    rst_path.write_text(text)
    print(f"  Updated {rst_path.name} — per-sample figure blocks")


# ── All-samples w(θ) overview grid ────────────────────────────────────────

def _plot_all_samples_wtheta_grid(entries, output_dir, nside, docs_dir):
    """3×3 grid of per-sample w(θ) figures showing all 6 decontamination methods.

    Reads per-sample wtheta_data.json files written during --figures-only runs
    and produces a single overview figure with observed + all corrected curves.
    """
    import json as _json_grid
    import matplotlib.pyplot as _plt_grid
    import numpy as _np_grid

    outdir = Path(output_dir)
    _METHOD_ORDER = ["OLS", "ElasticNet", "ISD-1", "ISD-3", "MCMC-add", "MCMC-comb"]

    # Collect data for each sample (sorted by stellar-mass threshold = natural order)
    _samples_data = []
    for _entry in entries:
        _sid = _entry.get("sample_id", "")
        _wdata_path = outdir / f"{_sid}_NSIDE{nside:04d}_wtheta_data.json"
        if not _wdata_path.exists():
            continue
        _wd = _json_grid.loads(_wdata_path.read_text())
        _samples_data.append((_sid, _wd))

    if not _samples_data:
        print("  No wtheta_data.json files found; skipping overview grid.")
        return

    _n = len(_samples_data)
    _ncols = 3
    _nrows = (_n + _ncols - 1) // _ncols

    fig, axes = _plt_grid.subplots(
        _nrows * 2, _ncols,
        figsize=(5 * _ncols, 3.2 * _nrows * 2),
        gridspec_kw={"height_ratios": [2, 1] * _nrows},
    )
    # axes layout: for row i, top=axes[2i], bottom=axes[2i+1]

    for _idx, (_sid, _wd) in enumerate(_samples_data):
        _row, _col = divmod(_idx, _ncols)
        _ax_top = axes[_row * 2, _col]
        _ax_bot = axes[_row * 2 + 1, _col]

        _theta = _np_grid.array(_wd["theta_arcmin"])
        _w_obs = _np_grid.array(_wd["w_obs"])
        _w_sig = (_w_obs > 0) & _np_grid.isfinite(_w_obs)
        _w_ref = _np_grid.where(_np_grid.abs(_w_obs) > 1e-8, _w_obs, _np_grid.nan)

        # Short label from sample_id
        try:
            _mstar = _sid.split("_ANY_")[1].split("_")[0]
            _zmax  = _sid.split("_z_")[1].split("_")[0]
            _label = f"log M*≥{_mstar},  z<{_zmax}"
        except Exception:
            _label = _sid

        # Top panel: w(θ) log-log
        _ax_top.set_xscale("log")
        _ax_top.set_yscale("log")
        _valid = _w_sig
        _ax_top.plot(_theta[_valid], _w_obs[_valid],
                     color=METHOD_COLORS.get("observed", "k"),
                     ls="-.", lw=2.5, label="Observed", zorder=10)
        for _m in _METHOD_ORDER:
            _wc = _wd["all_w_corr"].get(_m)
            if _wc is None:
                continue
            _wc = _np_grid.array(_wc)
            _ok = _valid & _np_grid.isfinite(_wc) & (_wc > 0)
            if not _ok.any():
                continue
            _ax_top.plot(_theta[_ok], _wc[_ok],
                         color=METHOD_COLORS.get(_m, "grey"),
                         ls=METHOD_LINESTYLES.get(_m, "-"), lw=1.3,
                         label=METHOD_LABELS.get(_m, _m))
        _ax_top.set_title(_label, fontsize=8)
        _ax_top.set_ylabel(r"$w(\theta)$", fontsize=7)
        _ax_top.tick_params(labelsize=6)
        _ax_top.set_xticklabels([])

        # Bottom panel: fractional correction δw/w
        _ax_bot.set_xscale("log")
        _ax_bot.axhline(0, color="k", lw=0.8, ls="--", zorder=1)
        for _m in _METHOD_ORDER:
            _wc = _wd["all_w_corr"].get(_m)
            if _wc is None:
                continue
            _wc = _np_grid.array(_wc)
            _frac = (_wc - _w_obs) / _w_ref
            _frac[~_w_sig] = _np_grid.nan
            _ax_bot.plot(_theta, _frac,
                         color=METHOD_COLORS.get(_m, "grey"),
                         ls=METHOD_LINESTYLES.get(_m, "-"), lw=1.2,
                         label=METHOD_LABELS.get(_m, _m))
        _ax_bot.set_xlabel(r"$\theta$ [arcmin]", fontsize=7)
        _ax_bot.set_ylabel(r"$\delta w/w_{\rm obs}$", fontsize=7)
        _ax_bot.tick_params(labelsize=6)

    # Hide unused panels (if _n < _nrows * _ncols)
    for _idx in range(_n, _nrows * _ncols):
        _row, _col = divmod(_idx, _ncols)
        axes[_row * 2, _col].set_visible(False)
        axes[_row * 2 + 1, _col].set_visible(False)

    # Single shared legend from first panel
    _handles, _labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(_handles, _labels, loc="lower center",
               ncol=min(7, len(_handles)), fontsize=7,
               bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(
        "LS10 BGS VLIM — angular clustering before/after systematic correction (NSIDE=64, all 6 methods)",
        fontsize=9, y=1.001,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])

    _out = docs_dir / "wtheta_all_methods_nside64.png"
    fig.savefig(str(_out), dpi=150, bbox_inches="tight")
    _plt_grid.close(fig)
    print(f"\nAll-samples wtheta grid → {_out}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Full sys_mapping pipeline on LS10 BGS galaxy catalogs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--catalog-dir", required=True,
                        help="Directory containing *_DATA.fits and *_RAND.fits pairs.")
    parser.add_argument("--sample", default=None,
                        help="Process only this sample (omit _DATA.fits suffix).")
    parser.add_argument("--template-dir", default=None,
                        help="Directory of HEALPix systematic FITS files. "
                             "Uses 5 synthetic families if not set.")
    parser.add_argument("--nside", type=int, default=64, help="HEALPix NSIDE.")
    parser.add_argument("--n-walkers", type=int, default=210, help="MCMC walkers.")
    parser.add_argument("--n-steps", type=int, default=1500, help="MCMC steps.")
    parser.add_argument("--n-burn", type=int, default=300, help="MCMC burn-in (emcee only).")
    parser.add_argument("--sampler", default="auto",
                        choices=["auto", "analytic", "nuts", "emcee"],
                        help="MCMC backend: auto (analytic additive + NUTS combined), "
                             "analytic, nuts, or emcee.")
    parser.add_argument("--n-chains", type=int, default=None,
                        help="Parallel NUTS chains (default: 4 on CPU, 8 on GPU).")
    parser.add_argument("--significance-n-mocks", type=int, default=0,
                        help="Uncontaminated realisations calibrating the per-template "
                             "detection significance and its family-wise p-value.  Its floor "
                             "is 1/(N+1), so resolving the 3-sigma level of 0.0027 needs "
                             "N >= 370.  0 skips it.")
    parser.add_argument("--significance-seed", type=int, default=70000,
                        help="Base seed for the --significance-n-mocks realisations.")
    parser.add_argument("--lrt-null-method", choices=("maxima", "nuts"), default="maxima",
                        help="How each mock of the LRT null is fitted: both maxima found "
                             "together by the batched optimiser (maxima, default), or a NUTS "
                             "fit per model refined to its maximum (nuts).  Same statistic; "
                             "maxima is about 80x faster.")
    parser.add_argument("--null-draw", choices=("pixel", "catalogue"), default="pixel",
                        help="How every GLASS null realisation is drawn: galaxy and random "
                             "counts per footprint pixel (pixel, default), or full-sky "
                             "position catalogues pixelised afterwards (catalogue).  Same "
                             "distribution; the pixel draw is about 100x faster.")
    parser.add_argument("--min-per-pixel", type=float, default=None,
                        help="Choose each sample's resolution: the finest NSIDE no finer "
                             "than --nside at which the footprint holds this many galaxies "
                             "per pixel on average.  Unset runs every sample at --nside.  "
                             "Pass --template-dir at the finest resolution; templates are "
                             "downgraded to the one chosen.")
    parser.add_argument("--ct-max-galaxies", type=int, default=1_000_000,
                        help="Galaxies drawn for the template correlations.  The templates "
                             "are smooth, so the n_sys(n_sys+1)/2 correlations are determined "
                             "well before the whole catalogue is used.")
    parser.add_argument("--ct-auto-only", action="store_true",
                        help="Neglect the cross-template terms of the two-point correction. "
                             "On LS10 they are a median 22.5 %% of the correction at NSIDE 64.")
    parser.add_argument("--ct-from-pixels", action="store_true",
                        help="Measure the template 2PCFs on the pixel centres "
                             "rather than on the galaxies. Reproduces "
                             "WEIGHTVER<=2 products; xi_i is then identically "
                             "zero below the pixel scale, so the two-point "
                             "correction does nothing over most of the range.")
    parser.add_argument("--no-footprint-standardise", action="store_true",
                        help="Keep the load-time normalisation instead of "
                             "re-standardising the basis on the analysis "
                             "footprint. Reproduces WEIGHTVER<=2 products; the "
                             "amplitudes are then not in units of one template "
                             "standard deviation on the pixels fitted.")
    parser.add_argument("--skewed", action="store_true",
                        help="Skew-normal likelihood for the combined model "
                             "(default: Gaussian).  MCMC-add stays Gaussian; the "
                             "likelihood-ratio test then compares additive and combined "
                             "maxima that both carry the skewness.")
    parser.add_argument("--nuts-warmup", type=int, default=1000,
                        help="NUTS window-adaptation steps.")
    parser.add_argument("--nuts-samples", type=int, default=1000,
                        help="NUTS post-warmup draws per chain.")
    parser.add_argument("--lrt-null-mocks", type=int, default=0,
                        help="If >0, read the LRT p-value from this many uncontaminated GLASS "
                             "realisations, each fitted with the additive and combined models, "
                             "instead of the Wilks chi^2, which the correlated field makes "
                             "overconfident.  0 uses the Wilks chi^2.")
    parser.add_argument("--null-cl-file", "--lrt-null-cl-file", dest="lrt_null_cl_file",
                        default=None,
                        help="A *_match.json from match_glass_to_data.py, or a directory of "
                             "them.  Every GLASS null the run builds -- the ISD pre-selection "
                             "p-values, the ISD stopping threshold and the LRT -- draws from "
                             "this sample's own measured large-scale clustering.  Required "
                             "whenever a null is built, unless --allow-parametric-null.")
    parser.add_argument("--allow-parametric-null", action="store_true",
                        help="Build the nulls from a fixed-slope power law when no matched "
                             "spectrum is available.  The result is recorded as parametric: "
                             "the default amplitude under-clusters LS10 about 25x in variance, "
                             "so its p-values are anticonservative.")
    parser.add_argument("--lrt-null-cl-amplitude", type=float, default=None,
                        help="Amplitude of the power law under --allow-parametric-null. "
                             "Unset uses the library default and says so.")
    parser.add_argument("--lrt-null-seed", type=int, default=90000,
                        help="Base seed for the --lrt-null-mocks ensemble.")
    parser.add_argument("--resume-null", action="store_true",
                        help="Add statistics to an EXISTING mock-calibrated LRT: read the sample's "
                             "params.json and run only the mocks missing to reach --lrt-null-mocks "
                             "(deterministic seeds seed+k), merge into lrt.null_lambda and recompute "
                             "the mock p-value against the stored λ_LR. Skips the data re-fit and "
                             "w(θ); rewrites only the lrt block. Idempotent. Pass the SAME "
                             "--nuts-*/--sampler as the original run.")
    parser.add_argument("--no-rst", action="store_true",
                        help="Do not touch the committed docs (results_ls10.rst + docs/_static figures); "
                             "keep all outputs in --output-dir. Use for single-sample / scratch runs.")
    parser.add_argument("--output-dir", default="data/sys_weights/",
                        help="Output directory for weights, params, and plots.")
    parser.add_argument("--only-methods", nargs="+", metavar="METHOD", default=None,
                        help="Run only these methods (e.g. --only-methods OLS ElasticNet). "
                             "Default: all methods except ISD-1 and ISD-3. When MCMC-comb is absent only partial "
                             "results are saved and the RST is updated with a summary.")
    parser.add_argument("--force", action="store_true",
                        help="Re-run samples even if partial/full result JSON already exists.")
    parser.add_argument("--figures-only", action="store_true",
                        help="Regenerate weight-map and histogram figures from saved JSON "
                             "without re-running MCMC.  Requires existing params.json / "
                             "partial JSON files.")
    # Pre-selection
    parser.add_argument("--preselect", action="store_true",
                        help="Run SNR pre-selection before decontamination.")
    parser.add_argument("--preselect-method", default="data",
                        choices=["data", "template", "isd"],
                        help="SNR ranking method for pre-selection (default: data; "
                             "with data or template pass --preselect-n-top).")
    parser.add_argument("--preselect-n-top", type=int, default=None,
                        help="Keep only the top-K templates; None keeps all passing the "
                             "p-value threshold.")
    parser.add_argument("--preselect-p-threshold", type=float, default=0.05,
                        help="ISD mock p-value threshold for template inclusion (default 0.05).")
    parser.add_argument("--preselect-n-mocks", type=int, default=100,
                        help="Number of GLASS mocks for ISD significance (default 100).")
    parser.add_argument("--preselect-n-jobs", type=int, default=1,
                        help="Parallel workers for the GLASS mock loop (default 1; -1 = all cores).")
    parser.add_argument("--isd-debias-max-galaxies", type=int, default=200_000,
                        help="Galaxies at which the mock fields are correlated for the ISD "
                             "over-correction bias of w(theta) (default 200000).")
    parser.add_argument("--isd-n-mocks", type=int, default=30,
                        help="GLASS null realisations used to calibrate the ISD stopping "
                             "threshold when pre-selection has not already built one "
                             "(default 30; 0 leaves the threshold uncalibrated).")
    args = parser.parse_args()

    catalog_dir = Path(args.catalog_dir)

    # Load templates once
    if args.template_dir:
        templates, template_names = load_templates_from_dir(args.template_dir, args.nside)
        if templates is None:
            # A mistyped directory must not silently turn a real-data run into one on
            # synthetic templates.
            raise SystemExit(f"No FITS templates in {args.template_dir}. Pass the directory "
                             f"holding the maps (e.g. systematics/0128), or omit "
                             f"--template-dir to run on synthetic templates deliberately.")
        else:
            print(f"Loaded {templates.shape[0]} external templates: {template_names}")
    else:
        templates, template_names = synthetic_templates(args.nside)
        print(f"Using {templates.shape[0]} synthetic template families.")

    print(f"Only-methods   : {args.only_methods or 'all'}")

    # Discover samples
    if args.sample:
        data_files = list(catalog_dir.glob(f"{args.sample}_DATA.fits"))
    else:
        data_files = sorted(catalog_dir.glob("*_DATA.fits"))

    if not data_files:
        print(f"ERROR: no *_DATA.fits files found in {catalog_dir}")
        return

    entries = []
    _tpl_cache = {args.nside: (templates, template_names)}
    for data_file in data_files:
        sample_id = data_file.name.replace("_DATA.fits", "")
        rand_file = data_file.parent / f"{sample_id}_RAND.fits"
        if not rand_file.exists():
            print(f"WARNING: random file not found for {sample_id}, skipping.")
            continue

        # With --min-per-pixel each sample runs at the finest resolution where its
        # mean occupancy clears the floor, so a sparse sample is placed on a coarser
        # map rather than fitted in the shot-noise-dominated regime.
        nside_run = args.nside
        if args.min_per_pixel is not None:
            _rg, _dg = _read_positions(data_file)
            _rr, _dr = _read_positions(rand_file)
            nside_run, _nbar = sm.choose_nside_by_occupancy(
                _rg, _dg, _rr, _dr, args.nside, min_per_pixel=args.min_per_pixel)
            print(f"{sample_id}: NSIDE {nside_run} "
                  f"({', '.join(f'{k}: {v:.1f}' for k, v in _nbar.items())} galaxies/pixel)",
                  flush=True)
            del _rg, _dg, _rr, _dr
        if nside_run not in _tpl_cache:
            _tpl_cache[nside_run] = (load_templates_from_dir(args.template_dir, nside_run)
                                     if args.template_dir else synthetic_templates(nside_run))
        templates_run, template_names_run = _tpl_cache[nside_run]

        entry = run_sample(
            sample_id, data_file, rand_file, templates_run, template_names_run,
            nside_run, args.n_walkers, args.n_steps, args.n_burn, args.output_dir, args,
            only_methods=args.only_methods,
            force=args.force,
            figures_only=args.figures_only,
            preselect=args.preselect,
            preselect_method=args.preselect_method,
            preselect_n_top=args.preselect_n_top,
            preselect_p_threshold=args.preselect_p_threshold,
            preselect_n_mocks=args.preselect_n_mocks,
        )
        entries.append(entry)

    # The overview grid and results_ls10.rst each describe one resolution.  A run
    # whose samples landed at several has no single one to describe them at.
    _resolutions = sorted({int(e.get("nside", args.nside)) for e in entries})
    _single_nside = len(_resolutions) <= 1
    if entries and not _single_nside:
        print(f"\nSamples ran at NSIDE {_resolutions}; the per-resolution overview and "
              f"results_ls10.rst are not written for a mixed run.")

    # Generate all-samples w(θ) overview grid (figures-only mode only)
    if args.figures_only and entries and _single_nside:
        _plot_all_samples_wtheta_grid(entries, args.output_dir, args.nside, _DOCS_STATIC_LS10)

    # Skip RST auto-update in figures-only / --no-rst mode to avoid re-contaminating
    # the manually maintained results_ls10.rst (e.g. single-sample scratch runs).
    if (not args.figures_only and not getattr(args, "no_rst", False) and entries
            and _single_nside):
        if args.only_methods:
            _tag = (args.only_methods[0]
                    if len(args.only_methods) == 1
                    else "+".join(sorted(args.only_methods)))
            print(f"\nUpdating results_ls10.rst for [{_tag}] ...")
            update_ls10_rst(_tag, entries, args.output_dir, args.nside)
        else:
            # Full run — update MCMC-comb section
            update_ls10_rst("MCMC-comb", entries, args.output_dir, args.nside)

    _ran_full = "MCMC-comb" in (args.only_methods or ["MCMC-comb"])
    if _ran_full and entries:
        write_summary(entries, args.nside, args.output_dir)


if __name__ == "__main__":
    main()
