"""Parameter debiasing, two-point function correction, and harmonic-space correction.

Implements:
  - Noise debiasing (Eq. 21): â²_i_debiased = â²_i - Var[â_i]
  - Template rotation (Appendix A): PCA diagonalizes template covariance
  - Two-point correction (Eq. 15-16)
  - Harmonic-space power spectrum correction (Elsner+2016)
"""

from __future__ import annotations

import warnings

import numpy as np

from ._array import namespace
import jax.numpy as jnp
from jax import Array

from .contamination import compute_two_point_correction


def debias_params(
    a_hat: np.ndarray,
    b_hat: np.ndarray,
    var_a: np.ndarray,
    var_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Debias squared contamination parameters (Eq. 21).

    Corrects for noise inflation: ``E[â²] = a² + Var[â]``, so
    ``a²_debiased = â² − Var[â]``. Negative values (when noise dominates)
    are clipped to zero (physically, squared amplitudes ≥ 0).

    Parameters
    ----------
    a_hat : ``(n_sys,)`` point estimate of the additive parameters
    b_hat : ``(n_sys,)`` point estimate of the multiplicative parameters
    var_a : ``(n_sys,)`` posterior variance of a_hat
    var_b : ``(n_sys,)`` posterior variance of b_hat

    Returns
    -------
    a_sq_debiased : ``(n_sys,)``  clipped to [0, ∞)
    b_sq_debiased : ``(n_sys,)``  clipped to [0, ∞)

    Performance
    -----------
    Measured on CPU (n_sys=5): **~4 μs/call**. Pure NumPy element-wise ops.

    Precision
    ---------
    When the exact posterior variance is known, the debiased estimate recovers
    the true ``a²`` to ``atol < 1e-10`` (limited by float64 round-off).

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping import debias_params
    >>> a_hat = np.array([ 0.10, -0.05,  0.03])
    >>> b_hat = np.array([ 0.08,  0.02, -0.04])
    >>> var_a = np.array([0.002, 0.001, 0.0005])
    >>> var_b = np.array([0.001, 0.0005, 0.002])
    >>> a_sq, b_sq = debias_params(a_hat, b_hat, var_a, var_b)
    >>> a_sq  # â² - Var[â], clipped at 0
    array([0.008 , 0.0015, 0.0004])
    >>> b_sq
    array([0.0054, 0.    , 0.    ])
    """
    xp = namespace(a_hat, b_hat, var_a, var_b)
    a_sq = xp.maximum(a_hat**2 - var_a, 0.0)
    b_sq = xp.maximum(b_hat**2 - var_b, 0.0)
    return a_sq, b_sq


def debias_params_matrix(
    a_hat: np.ndarray,
    b_hat: np.ndarray,
    cov_a: np.ndarray,
    cov_b: np.ndarray,
    *,
    project_psd: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Debiased outer products :math:`\\tilde A = \\hat a\\hat a^\\top - {\\rm Cov}[\\hat a]`.

    The matrix form of :func:`debias_params`, for a two-point correction that keeps
    the cross-template terms.  Since
    :math:`\\mathbb{E}[\\hat a_i \\hat a_j] = a_i a_j + {\\rm Cov}_{ij}`, subtracting
    the full covariance is what makes every entry unbiased --- not just the
    diagonal, which is all :func:`debias_params` corrects.

    :math:`\\hat a\\hat a^\\top` has rank one, so the debiased matrix has one positive
    eigenvalue and :math:`n_{\\rm sys}-1` negative ones; projecting it onto the positive
    semi-definite cone would discard the covariance subtraction in every direction but one
    and leave a matrix more biased than the undebiased :math:`\\hat a\\hat a^\\top`.  The
    unbiased estimator of a squared amplitude matrix is not itself positive semi-definite,
    and it need not be: what has to stay physical is the corrected :math:`w(\\theta)`, which
    :func:`correct_two_point_function` checks.  ``project_psd=True`` restores the projection
    for a caller that needs a positive semi-definite matrix and accepts the bias.

    Parameters
    ----------
    a_hat, b_hat : ``(n_sys,)`` point estimates.
    cov_a, cov_b : ``(n_sys, n_sys)`` parameter covariances, e.g. from
        :func:`~sys_mapping.inference.get_param_covariance_from_chain` or
        :func:`~sys_mapping.covariance.mock_sandwich_covariance`.

    Returns
    -------
    ``(A, B)``, each ``(n_sys, n_sys)`` and symmetric; positive semi-definite only with
    ``project_psd=True``.

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping.correction import debias_params, debias_params_matrix
    >>> a = np.array([0.1]); var = np.array([0.002])
    >>> A, _ = debias_params_matrix(a, a * 0, np.diag(var), np.diag(var))
    >>> a_sq, _ = debias_params(a, a * 0, var, var * 0)
    >>> bool(np.allclose(A[0, 0], a_sq[0]))
    True
    """
    xp = namespace(a_hat, b_hat, cov_a, cov_b)

    def _debias(x_hat, cov):
        x_hat = xp.asarray(x_hat, dtype=float)
        cov = xp.atleast_2d(xp.asarray(cov, dtype=float))
        m = xp.outer(x_hat, x_hat) - cov
        m = 0.5 * (m + m.T)                       # kill asymmetry from round-off
        if not project_psd:
            return m
        w, v = xp.linalg.eigh(m)
        return (v * xp.maximum(w, 0.0)) @ v.T

    return _debias(a_hat, cov_a), _debias(b_hat, cov_b)


def rotate_templates(
    delta_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate templates to their PCA eigenbasis (Appendix A).

    When templates are correlated, the likelihood parameters are degenerate.
    PCA rotation produces orthogonal templates so each parameter is identifiable.
    Eigenvectors are sorted by descending eigenvalue.

    Parameters
    ----------
    delta_t : ``(n_sys, n_pix)`` template values at unmasked pixels

    Returns
    -------
    delta_t_rot : ``(n_sys, n_pix)`` rotated (orthogonal) templates
    rotation_matrix : ``(n_sys, n_sys)`` V^T — rows are eigenvectors
    eigenvalues : ``(n_sys,)`` template variances in the rotated basis (descending)

    Performance
    -----------
    Measured on CPU (n_sys=5, n_pix=10_000): **~177 μs/call**.
    Uses ``numpy.linalg.eigh``; scales as O(n_sys³ + n_sys × n_pix).

    Precision
    ---------
    Rotated template covariance is diagonal to ``atol < 1e-10``.
    Rotation matrix is orthogonal (``R @ R.T = I``) to ``atol < 1e-12``.
    Total variance (``sum(eigenvalues)``) equals ``trace(cov)`` to ``rtol < 1e-10``.

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping import rotate_templates
    >>> rng = np.random.default_rng(0)
    >>> delta_t = rng.standard_normal((3, 5000))
    >>> delta_t_rot, R, eigvals = rotate_templates(delta_t)
    >>> delta_t_rot.shape
    (3, 5000)
    >>> eigvals.shape   # sorted descending
    (3,)
    >>> # Verify orthogonality of rotated templates
    >>> cov_rot = delta_t_rot @ delta_t_rot.T / 5000
    >>> np.max(np.abs(cov_rot - np.diag(np.diag(cov_rot)))) < 1e-10
    True
    """
    # Covariance matrix of templates: (n_sys, n_sys)
    cov = delta_t @ delta_t.T / delta_t.shape[1]
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Sort by descending eigenvalue
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    rotation_matrix = eigenvectors.T  # (n_sys, n_sys): rows are eigenvectors
    delta_t_rot = rotation_matrix @ delta_t
    return delta_t_rot, rotation_matrix, eigenvalues


def transform_params_from_rotated(
    a_rot: np.ndarray,
    b_rot: np.ndarray,
    rotation_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform inferred parameters from rotated back to original template basis.

    Applies ``a_orig = V @ a_rot`` where ``V = rotation_matrix.T``
    (since ``rotation_matrix = V^T``).

    Parameters
    ----------
    a_rot : ``(n_sys,)`` additive parameters in the rotated PCA basis
    b_rot : ``(n_sys,)`` multiplicative parameters in the rotated PCA basis
    rotation_matrix : ``(n_sys, n_sys)`` returned by :func:`rotate_templates`

    Returns
    -------
    a_orig : ``(n_sys,)`` additive parameters in the original template basis
    b_orig : ``(n_sys,)`` multiplicative parameters in the original template basis

    Performance
    -----------
    Measured on CPU (n_sys=5): **~4 μs/call**. Two small matrix–vector products.

    Precision
    ---------
    Roundtrip (rotate → infer → back-transform) recovers original parameters
    to ``atol < 1e-12`` (float64 matrix–vector product).

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping import rotate_templates, transform_params_from_rotated
    >>> rng = np.random.default_rng(0)
    >>> delta_t = rng.standard_normal((3, 5000))
    >>> _, R, _ = rotate_templates(delta_t)
    >>> a = np.array([0.05, -0.03, 0.02])
    >>> b = np.array([0.04,  0.01, -0.02])
    >>> a_rot, b_rot = R @ a, R @ b
    >>> a_back, b_back = transform_params_from_rotated(a_rot, b_rot, R)
    >>> np.allclose(a_back, a, atol=1e-12)
    True
    """
    # rotation_matrix = V^T, so V = rotation_matrix^T
    V = rotation_matrix.T
    a_orig = V @ a_rot
    b_orig = V @ b_rot
    return a_orig, b_orig


def _warn_if_overcorrected(w_obs: np.ndarray, w_corr: np.ndarray) -> None:
    """Warn where the subtracted template term exceeds the measured signal.

    :math:`\\sum_i \\tilde a_i^2 \\xi_i(\\theta)` is a sum of squares against
    auto-correlations, so it is positive wherever the templates are correlated at
    all.  Nothing bounds it by :math:`w_{\\rm obs}(\\theta)`, and at separations
    where the galaxy signal has decayed but the survey-property maps are still
    coherent it can exceed it, leaving a negative "corrected" correlation
    function.  That is a failure of the estimator, not a measurement, and it is
    silent unless someone plots the wide-angle bins.

    The caller is left to decide what to do -- discarding the bins, restricting
    the fitted range, or refusing the cell are all defensible -- but it is never
    right for the value to be used without anyone noticing.
    """
    w_obs = np.asarray(w_obs, float)
    w_corr = np.asarray(w_corr, float)
    bad = np.isfinite(w_obs) & (w_obs > 0) & np.isfinite(w_corr) & (w_corr < 0)
    if not bad.any():
        return
    worst = float(np.min(w_corr[bad] / w_obs[bad]))
    warnings.warn(
        f"two-point correction overshoots the signal in {int(bad.sum())} of "
        f"{w_obs.size} bins: w_corr < 0 there, worst w_corr/w_obs = {worst:.3g}. "
        f"The subtracted template term exceeds w_obs; those bins are not usable.",
        RuntimeWarning, stacklevel=3,
    )


def correct_two_point_function(
    w_obs: np.ndarray,
    a_hat: np.ndarray,
    b_hat: np.ndarray,
    var_a: np.ndarray,
    var_b: np.ndarray,
    template_correlations: np.ndarray,
    *,
    return_cov: bool = False,
    cov_a: np.ndarray | None = None,
    cov_b: np.ndarray | None = None,
    cov_w_obs: np.ndarray | None = None,
    n_mc: int = 4000,
    random_state: int | np.random.Generator | None = None,
):
    """Full pipeline: debias parameters, then correct two-point function.

    Convenience wrapper that chains :func:`debias_params` →
    :func:`~contamination.compute_two_point_correction`.  Optionally also propagates the amplitude
    and measurement uncertainties into a covariance of the *corrected* :math:`w(\\theta)`.

    Parameters
    ----------
    w_obs : (n_bins,) observed angular correlation function
    a_hat : ``(n_sys,)`` posterior median additive parameters
    b_hat : ``(n_sys,)`` posterior median multiplicative parameters
    var_a : ``(n_sys,)`` posterior variance of a_hat (from :func:`~inference.get_param_variance_from_chain`)
    var_b : ``(n_sys,)`` posterior variance of b_hat
    template_correlations : ``(n_sys, n_bins)`` ⟨δ_{t,i}(θ) δ_{t,i}(θ)⟩ per template per bin
    return_cov : bool
        If True, return ``(w_corr, cov_w_corr)`` — the corrected function AND its ``(n_bins, n_bins)``
        covariance, propagated by parametric bootstrap (see Notes).  Default False (returns only
        ``w_corr``, unchanged behaviour).
    cov_a, cov_b : ``(n_sys, n_sys)``, optional
        Full amplitude covariances for the Monte-Carlo draws (e.g. the calibrated
        :func:`~sys_mapping.mock_sandwich_covariance` sandwich).  ``None`` falls back to the diagonal
        ``diag(var_a)`` / ``diag(var_b)``.  Ignored unless ``return_cov``.
    cov_w_obs : (n_bins, n_bins), optional
        Covariance of the *observed* :math:`w(\\theta)` (e.g. the jack-knife / mock covariance from
        :func:`~sys_mapping.measure_kk_covariance_treecorr` or
        :func:`~sys_mapping.sample_covariance`).  Folded into the propagation.  ``None`` propagates
        only the amplitude uncertainty.  Ignored unless ``return_cov``.
    n_mc : int  Monte-Carlo draws for the covariance (default 4000).
    random_state : int | Generator | None  seed/Generator for reproducible draws.

    Returns
    -------
    (n_bins,) corrected angular correlation function, or ``(w_corr, cov_w_corr)`` if ``return_cov``.

    Notes
    -----
    The correction :math:`w_{\\rm corr} = (w_{\\rm obs} - \\sum_i a_i^2 \\xi_i)/(1 + \\sum_i b_i^2 \\xi_i)`
    is non-linear in the amplitudes (squared, noise-debiased with a clip at 0, then a ratio), so the
    covariance is propagated by **parametric bootstrap**: draw ``n_mc`` samples of ``a`` and ``b``
    from their (Gaussian) covariances, debias each draw with the fixed ``var_a``/``var_b``, optionally
    draw ``w_obs`` from ``cov_w_obs``, evaluate the correction per draw, and take the sample
    covariance (:func:`~sys_mapping.sample_covariance`).  This handles the squaring, the clip and the
    ratio exactly and adds the (independent) amplitude-estimation and measurement contributions in
    one pass.  The point estimate ``w_corr`` is the deterministic correction from ``a_hat``/``b_hat``,
    identical to the ``return_cov=False`` result.

    Performance
    -----------
    Point estimate: ~1 ms/call.  With ``return_cov`` the cost is ``n_mc`` vectorised evaluations
    (~tens of ms for ``n_mc=4000``).

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping import correct_two_point_function
    >>> n_sys, n_bins = 3, 15
    >>> rng = np.random.default_rng(0)
    >>> w_obs  = rng.standard_normal(n_bins) * 0.01
    >>> a_hat  = np.array([0.05, -0.03, 0.02])
    >>> b_hat  = np.array([0.04,  0.01, -0.02])
    >>> var_a  = np.full(n_sys, 5e-4)
    >>> var_b  = np.full(n_sys, 3e-4)
    >>> tcorr  = np.abs(rng.standard_normal((n_sys, n_bins))) * 1e-3
    >>> w_corr = correct_two_point_function(w_obs, a_hat, b_hat, var_a, var_b, tcorr)
    >>> w_corr.shape
    (15,)
    >>> w_corr2, cov = correct_two_point_function(
    ...     w_obs, a_hat, b_hat, var_a, var_b, tcorr, return_cov=True, random_state=0)
    >>> cov.shape
    (15, 15)
    >>> np.allclose(w_corr2, w_corr)   # point estimate unchanged
    True
    """
    tcorr = np.asarray(template_correlations)
    if tcorr.ndim == 3:
        # Full correlation matrix: debias the outer product, not the square.
        _Ca = np.atleast_2d(cov_a) if cov_a is not None else np.diag(np.asarray(var_a, float))
        _Cb = np.atleast_2d(cov_b) if cov_b is not None else np.diag(np.asarray(var_b, float))
        a_sq, b_sq = debias_params_matrix(a_hat, b_hat, _Ca, _Cb)
    else:
        a_sq, b_sq = debias_params(a_hat, b_hat, var_a, var_b)
    w_corr = np.asarray(compute_two_point_correction(
        jnp.asarray(w_obs), jnp.asarray(a_sq), jnp.asarray(b_sq), jnp.asarray(tcorr)))
    _warn_if_overcorrected(np.asarray(w_obs, float), w_corr)
    if not return_cov:
        return w_corr

    from .covariance import sample_covariance

    rng = random_state if isinstance(random_state, np.random.Generator) \
        else np.random.default_rng(random_state)
    a_hat = np.asarray(a_hat, float); b_hat = np.asarray(b_hat, float)
    var_a = np.asarray(var_a, float); var_b = np.asarray(var_b, float)
    n_sys = a_hat.size
    Ca = np.asarray(cov_a, float) if cov_a is not None else np.diag(var_a)
    Cb = np.asarray(cov_b, float) if cov_b is not None else np.diag(var_b)

    a_draws = rng.multivariate_normal(a_hat, Ca, size=n_mc)                # (n_mc, n_sys)
    b_draws = rng.multivariate_normal(b_hat, Cb, size=n_mc)
    a_sq_k = np.maximum(a_draws**2 - var_a, 0.0)                           # debias each draw
    b_sq_k = np.maximum(b_draws**2 - var_b, 0.0)
    if cov_w_obs is not None:
        w_obs_k = rng.multivariate_normal(np.asarray(w_obs, float), np.asarray(cov_w_obs, float),
                                          size=n_mc)                       # (n_mc, n_bins)
    else:
        w_obs_k = np.asarray(w_obs, float)[None, :]
    # Same contraction as compute_two_point_correction, and it has to follow the
    # same rank rule: with the full (n_sys, n_sys, n_bins) correlation matrix the
    # per-draw debiased quantity is an outer product, not a squared vector.
    if tcorr.ndim == 3:
        A_k = a_draws[:, :, None] * a_draws[:, None, :] - Ca[None, :, :]
        B_k = b_draws[:, :, None] * b_draws[:, None, :] - Cb[None, :, :]
        add_k = np.einsum("kij,ijb->kb", A_k, tcorr)                       # (n_mc, n_bins)
        mult_k = np.einsum("kij,ijb->kb", B_k, tcorr)
    else:
        add_k = a_sq_k @ tcorr                                             # (n_mc, n_bins)
        mult_k = b_sq_k @ tcorr
    w_corr_k = (w_obs_k - add_k) / (1.0 + mult_k)
    cov_w_corr = sample_covariance(w_corr_k)
    return w_corr, cov_w_corr


def estimate_overcorrection_bias(
    mock_fields: np.ndarray,
    delta_t: np.ndarray,
    w_estimator,
    *,
    method: str = "ElasticNet",
    return_scatter: bool = False,
    w_fields: np.ndarray | None = None,
    **method_kwargs,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Bias that systematic weights impart on :math:`w(\\theta)` in the *absence*
    of contamination.

    Any regression with enough freedom removes some genuine large-scale structure
    along with the systematics, and the residual suppression of :math:`w(\\theta)`
    does not average away: it is a bias, not scatter.  It is measurable because
    contamination-free mocks are available -- run the same weighting on a field
    known to be clean, and whatever the weights change is over-correction:

    .. math::

        b(\\theta) = \\frac{1}{N}\\sum_{i=1}^{N}
            \\bigl[\\tilde w_i^{\\rm cleaned}(\\theta)
                  - \\tilde w_i^{\\rm true}(\\theta)\\bigr],

    to be subtracted from the measured data vector via
    :func:`debias_two_point_function`.

    The estimator is deliberately agnostic about how :math:`w(\\theta)` is
    measured: pass whatever the analysis uses, so the debias term is computed with
    the same binning, mask and estimator as the data vector it corrects.

    Parameters
    ----------
    mock_fields:
        Contamination-free mock overdensity fields (shape ``(n_mocks, n_pix)``),
        on the same footprint pixels as ``delta_t``.  GLASS lognormal realisations
        matched to the sample are the intended source; see
        :func:`~sys_mapping.glass_mocks.generate_glass_delta_map`.
    delta_t:
        Template maps at those pixels (shape ``(n_sys, n_pix)``).
    w_estimator:
        Callable mapping an overdensity field ``(n_pix,)`` to a
        :math:`w(\\theta)` vector ``(n_theta,)``.
    method:
        Any method name accepted by
        :func:`~sys_mapping.regression.run_decontamination`.
    return_scatter:
        Also return the per-:math:`\\theta` standard deviation across mocks, which
        is what tells you whether ``n_mocks`` was enough.
    w_fields:
        ``w_estimator`` of each uncleaned mock, shape ``(n_mocks, n_theta)``,
        when it is already measured.  It does not depend on ``method``, so
        several methods debiased on one set of mocks can share it.
    **method_kwargs:
        Forwarded to ``run_decontamination``.  For the ISD methods pass
        ``isd_chi2_68`` here, or every mock will be fitted with an uncalibrated
        stopping threshold and the bias estimate will not describe the run it is
        meant to correct.

    Returns
    -------
    b_add : ``(n_theta,)``
        The mean bias.  Subtract it from the measured :math:`w(\\theta)`.
    scatter : ``(n_theta,)``
        Returned only when ``return_scatter=True``.

    Precision
    ---------
    The mean over ``N`` mocks has standard error ``scatter / sqrt(N)``; with the
    ``N ~ 300`` of a DES-scale analysis this is small compared with the bias
    itself in the bins that matter.  Below that, check ``scatter`` before
    subtracting -- a debias term dominated by its own noise adds variance rather
    than removing bias.

    References
    ----------
    Weaverdyck et al. 2026, arXiv:2601.14484, Eqs. 21-23.

    See Also
    --------
    debias_two_point_function : applies the correction.
    """
    from .regression import run_decontamination

    mock_fields = np.atleast_2d(np.asarray(mock_fields, dtype=float))
    delta_t = np.atleast_2d(np.asarray(delta_t, dtype=float))
    if mock_fields.shape[1] != delta_t.shape[1]:
        raise ValueError(
            f"mock_fields has {mock_fields.shape[1]} pixels but delta_t has "
            f"{delta_t.shape[1]}; both must be on the same footprint")

    if w_fields is not None:
        w_fields = np.atleast_2d(np.asarray(w_fields, dtype=float))
        if w_fields.shape[0] != mock_fields.shape[0]:
            raise ValueError(
                f"w_fields has {w_fields.shape[0]} rows but there are "
                f"{mock_fields.shape[0]} mocks")

    diffs = []
    for k, field in enumerate(mock_fields):
        res = run_decontamination(method, field, delta_t, **method_kwargs)
        cleaned = (1.0 + field) * np.asarray(res["weights"]) - 1.0
        w_raw = w_fields[k] if w_fields is not None else np.asarray(w_estimator(field))
        diffs.append(np.asarray(w_estimator(cleaned)) - w_raw)

    diffs = np.asarray(diffs)
    b_add = diffs.mean(axis=0)
    if return_scatter:
        return b_add, diffs.std(axis=0, ddof=1) if len(diffs) > 1 else np.zeros_like(b_add)
    return b_add


def debias_two_point_function(
    w_obs: np.ndarray,
    b_add: np.ndarray,
    *,
    scatter: np.ndarray | None = None,
    n_mocks: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Subtract the over-correction bias from a measured :math:`w(\\theta)`.

    This is the two-point correction of the weighting methods (ISD): the
    :math:`w(\\theta)` measured with the systematic weights, minus the bias the
    same weighting imparts on uncontaminated mocks.

    Parameters
    ----------
    w_obs:
        Measured (weighted) correlation function, shape ``(n_theta,)``.
    b_add:
        Bias from :func:`estimate_overcorrection_bias`, same shape.
    scatter, n_mocks:
        The per-bin scatter across mocks (``return_scatter=True`` of
        :func:`estimate_overcorrection_bias`) and the number of mocks.  When
        both are given, the variance of the subtracted mean,
        ``scatter**2 / n_mocks``, is also returned, to be added to the diagonal
        of the data covariance.

    Returns
    -------
    ``(n_theta,)`` debiased correlation function, and with ``scatter`` and
    ``n_mocks`` also the ``(n_theta,)`` variance of the debias term.

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping import debias_two_point_function
    >>> w = np.array([0.10, 0.05, 0.02])
    >>> b = np.array([-0.002, -0.001, -0.0005])
    >>> debias_two_point_function(w, b)
    array([0.102 , 0.051 , 0.0205])
    """
    w_obs = np.asarray(w_obs, dtype=float)
    b_add = np.asarray(b_add, dtype=float)
    if w_obs.shape != b_add.shape:
        raise ValueError(
            f"w_obs {w_obs.shape} and b_add {b_add.shape} must have the same shape")
    if (scatter is None) != (n_mocks is None):
        raise ValueError("pass both scatter and n_mocks, or neither")
    if scatter is None:
        return w_obs - b_add
    scatter = np.asarray(scatter, dtype=float)
    if scatter.shape != b_add.shape:
        raise ValueError(
            f"scatter {scatter.shape} and b_add {b_add.shape} must have the same shape")
    if int(n_mocks) < 2:
        raise ValueError(f"n_mocks must be at least 2, got {n_mocks}")
    return w_obs - b_add, scatter ** 2 / int(n_mocks)


def correct_power_spectrum_harmonic(
    pseudo_cl: np.ndarray,
    ell: np.ndarray,
    n_templates: int,
    alpha: np.ndarray,
    template_cls: np.ndarray,
) -> np.ndarray:
    """Full harmonic-space correction pipeline (Elsner+2016).

    Subtracts template pseudo-Cℓ contributions and applies the closed-form
    harmonic bias correction from template subtraction.

    The three-step pipeline:

    1. Template subtraction:
       :math:`\\tilde C_\\ell^{\\rm TS} = \\hat C_\\ell - \\sum_i \\hat\\alpha_i\\,C_\\ell^{t_i}`.
    2. Harmonic bias correction:
       subtract :math:`b_\\ell = -n/(2\\ell+1)`.

    Parameters
    ----------
    pseudo_cl:
        Measured pseudo-Cℓ of the galaxy field (shape ``(n_ell,)``).
    ell:
        Multipole array (shape ``(n_ell,)``).
    n_templates:
        Number of subtracted templates (must equal ``len(alpha)``).
    alpha:
        Contamination amplitude estimates (shape ``(n_templates,)``).
    template_cls:
        Per-template pseudo-Cℓ (shape ``(n_templates, n_ell)``).
        ``template_cls[i]`` is the pseudo-Cℓ of template map ``i``.

    Returns
    -------
    cl_corrected:
        Bias-corrected power spectrum estimate (shape ``(n_ell,)``).

    Notes
    -----
    The template pseudo-Cℓ can be pre-computed from the masked template maps
    via :func:`~sys_mapping.power_spectrum.measure_pseudo_cl`.

    Examples
    --------
    >>> import numpy as np
    >>> from sys_mapping import correct_power_spectrum_harmonic
    >>> n_ell, n_sys = 30, 2
    >>> ell = np.arange(n_ell)
    >>> cl_obs = np.ones(n_ell) * 1e-4
    >>> alpha = np.array([0.1, -0.05])
    >>> t_cls = np.ones((n_sys, n_ell)) * 5e-5
    >>> cl_corr = correct_power_spectrum_harmonic(cl_obs, ell, n_sys, alpha, t_cls)
    >>> cl_corr.shape
    (30,)

    References
    ----------
    Elsner, Leistedt & Peiris 2016, MNRAS 456, 2095.
    Elsner, Leistedt & Peiris 2017, MNRAS 465, 1847.
    """
    from .power_spectrum import harmonic_bias

    ell = np.asarray(ell, dtype=float)
    cl_corrected = pseudo_cl.copy()

    # Step 1: subtract weighted template pseudo-Cls.  The amplitude enters
    # squared: a power spectrum is quadratic in the field, so a contaminant
    # sum_i alpha_i t_i contributes sum_i alpha_i^2 C_l^{t_i}.  This matches the
    # configuration-space correction's a_tilde^2 xi_i, which is what makes the two
    # Hankel transforms of one another.
    for a_i, cl_t_i in zip(alpha, template_cls):
        cl_corrected -= (a_i ** 2) * cl_t_i

    # Step 2: subtract harmonic bias from template subtraction
    cl_corrected -= harmonic_bias(n_templates, ell)

    return cl_corrected
