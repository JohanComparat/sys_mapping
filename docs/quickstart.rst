Quickstart
==========

``sys_mapping`` takes an overdensity map and template maps on the same pixels, and returns the
fitted contamination, per-pixel weights and the corrected angular correlation function.
The tutorials below run the whole pipeline; this page gives the methods and the smallest call.
The contamination model is that of
`Berlfein et al. 2024 <https://arxiv.org/abs/2401.12293>`_; the notation is in :doc:`overview`
and the mathematics in :doc:`methods`.

----

The methods
-----------

:func:`~sys_mapping.regression.run_decontamination` runs every method through one interface.

.. list-table::
   :header-rows: 1
   :widths: 13 27 18 30 12

   * - Method
     - Reference
     - Model
     - Fit
     - Time
   * - OLS
     - `Ross et al. 2011 <https://ui.adsabs.harvard.edu/abs/2011MNRAS.417.1350R/abstract>`_
     - additive
     - least squares for :math:`a_i`
     - 1 ms
   * - ElasticNet
     - `Weaverdyck & Huterer 2021 <https://doi.org/10.1093/mnras/stab818>`_
     - additive
     - L1+L2-penalised :math:`a_i`, 5-fold cross-validation (scikit-learn)
     - 0.1–1 s
   * - ISD-1
     - `Rodríguez-Monroy et al. 2025 <https://arxiv.org/abs/2509.07943>`_
     - per-template response
     - degree-1 polynomial in one template's value, iterated over templates
     - 0.1–1 s
   * - ISD-3
     - `Rodríguez-Monroy et al. 2025 <https://arxiv.org/abs/2509.07943>`_
     - per-template response
     - degree-3 polynomial in one template's value, iterated over templates
     - 0.1–1 s
   * - ISD-<n>
     - `Rodríguez-Monroy et al. 2025 <https://arxiv.org/abs/2509.07943>`_
     - per-template response
     - degree-:math:`n` polynomial, any :math:`n \ge 1` (e.g. ``"ISD-2"``)
     - 0.1–1 s
   * - MCMC-add
     - `Berlfein et al. 2024 <https://arxiv.org/abs/2401.12293>`_
     - additive
     - exact Normal–Inverse-Gamma posterior of :math:`a_i, \sigma`
     - 1 s
   * - MCMC-comb
     - `Berlfein et al. 2024 <https://arxiv.org/abs/2401.12293>`_
     - combined
     - BlackJAX NUTS on :math:`a_i, b_i, \sigma`
     - 10 s

Times are orders of magnitude at NSIDE 32 with three templates, first call including JAX
compilation, as measured in :doc:`notebooks/01_quickstart`.
``sampler="emcee"`` selects the emcee sampler for either MCMC method instead.

Each method returns per-pixel weights, clipped to :math:`[1/20, 20]`.
OLS and ElasticNet return :math:`w(p) = 1/(1 + \sum_i \hat a_i t_i(p))`; ISD returns the
product of its step weights :math:`\prod_j 1/(1 + \hat F_j(t_j(p)))`; both MCMC methods return
:math:`w(p) = (1 + \delta_g^{\rm clean}(p))/(1 + \hat\delta_g(p))`, with
:math:`\delta_g^{\rm clean}` from :func:`~sys_mapping.contamination.invert_contamination` at
the fitted :math:`\hat a, \hat b`.

----

The smallest call
-----------------

``delta_g`` is the overdensity on the footprint pixels, shape :math:`(N_{\rm good},)`, and
``delta_t`` the templates on the same pixels, shape :math:`(n_{\rm sys}, N_{\rm good})`;
:func:`~sys_mapping.maps.compute_overdensity` and
:func:`~sys_mapping.maps.assign_template_values` build them from count maps.

.. code-block:: python

   import sys_mapping as sm

   delta_g, good = sm.compute_overdensity(galaxy_counts, random_counts)
   delta_t = sm.standardise_on_footprint(sm.assign_template_values(templates, good))
   res = sm.run_decontamination("MCMC-comb", delta_g, delta_t)
   print(res["a_hat"], res["b_hat"])       # amplitudes per template standard deviation
   weights = res["weights"]                # one per footprint pixel

----

Tutorials
---------

Each tutorial is a notebook that runs in about a minute on a laptop CPU, on synthetic mocks or
on the public template maps.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Notebook
     - Content
   * - :doc:`notebooks/01_quickstart`
     - One mock, the six methods and ``ISD-2``, a null from a matched spectrum, the
       likelihood-ratio test, and the two-point correction with its cross-template terms
   * - :doc:`notebooks/02_catalogues_to_weights`
     - Galaxy and random catalogues to per-galaxy weights: resolution by occupancy, templates
       standardised on the footprint, pre-selection against a GLASS null, the weight file
   * - :doc:`notebooks/03_calibrated_statistics`
     - Amplitude errors, template significance, residual correlation and likelihood-ratio test,
       each with and without a calibrated null
   * - :doc:`notebooks/04_nonlinear_responses_isd`
     - Non-linear template responses, the marginal fit of ISD, and ISD-1, ISD-3 and OLS weights
       against the truth
   * - :doc:`notebooks/05_zenodo_templates`
     - The Legacy Surveys DR10 and Gaia maps from Zenodo, their correlations, and what the
       cross-template terms add to the correction
   * - :doc:`notebooks/06_star_masks`
     - Masking radii around stars measured from a synthetic catalogue whose answer is known,
       the three criteria, the fit of the radius against magnitude, and the profiles after masking
   * - :doc:`notebooks/07_using_star_masks`
     - From FITS files to a veto column and a HEALPix map of the unmasked fraction: a published
       relation, measured radii, saving and reading the mask, the area per magnitude, other sources
   * - :doc:`notebooks/08_glass_pipeline`
     - The pipeline end to end on a GLASS mock contaminated by the SFD dust and Gaia DR4 star maps
       from Zenodo: the fit of the combined model, the decontaminated map, and :math:`w(\theta)` clean,
       contaminated and decontaminated

``docs/tools/run_notebooks.py`` executes them in place.
