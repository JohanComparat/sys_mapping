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
compilation, as measured in :doc:`notebooks/03_fitting_methods`.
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

The tutorials form one course in five parts, from a single template on a mock to real galaxy and
cluster catalogues and to the question of how far a given dataset can be corrected.
Notebooks 08 and 09 read catalogues from Zenodo, and fall back to a mock when they are not on
disc; the others run on synthetic mocks, on the public template maps, or on the *Uchuu* halo
counts shipped in ``docs/notebooks/data/``, in about a minute each on a laptop CPU.

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - Part
     - Notebook
     - Content
   * - Basics
     - :doc:`notebooks/01_contamination_basics`
     - One template: additive and multiplicative contamination, the least-squares amplitude,
       weights, under- and over-correction of :math:`w(\theta)`, and the chance correlation of a
       clean field with the template
   * -
     - :doc:`notebooks/02_halo_bias_and_contamination`
     - Figs. 2 and 3 of the technical paper on *Uchuu* haloes: the halo bias sets the width of
       the counts in pixels, a contamination widens it and raises the inferred bias, and a
       correction of strength :math:`k` restores it
   * - Methods
     - :doc:`notebooks/03_fitting_methods`
     - Three templates on one mock: the six methods and ``ISD-2``, their weights, and the
       two-point correction with its cross-template terms
   * -
     - :doc:`notebooks/04_calibrated_statistics`
     - Amplitude errors, template significance, residual correlation and likelihood-ratio test,
       each with and without a calibrated null, and the over-correction bias of :math:`w(\theta)`
   * -
     - :doc:`notebooks/05_nonlinear_responses_isd`
     - Non-linear template responses, the marginal fit of ISD, and ISD-1, ISD-3 and OLS weights
       against the truth
   * - Survey maps and real data
     - :doc:`notebooks/06_survey_templates`
     - The template maps from Zenodo: the Legacy Surveys, dust, neutral hydrogen, infrared and
       Gaia DR4 maps, their correlations, and what the cross-template terms add to the correction
   * -
     - :doc:`notebooks/07_glass_pipeline`
     - The pipeline end to end on a GLASS mock contaminated by the SFD dust and Gaia DR4 star maps
   * -
     - :doc:`notebooks/08_ls10_bgs_galaxies`
     - The Legacy Surveys DR10 bright galaxies with :math:`\log_{10} M_* \ge 11` (Zenodo
       15111974): naive and calibrated significances, template selection with a held-out test,
       the fit, :math:`w(\theta)` with its over-correction bias, and the weight file
   * -
     - :doc:`notebooks/09_rema_dr11_clusters`
     - The rema galaxy clusters of the Legacy Surveys DR11 (Zenodo 24556115): cluster density
       against depth in three redshift bins, its significance, OLS and ISD corrections
   * - Masks
     - :doc:`notebooks/10_star_masks`, :doc:`notebooks/11_using_star_masks`
     - Masking radii around stars measured from the galaxies, and the mask from FITS files to a
       veto column and a HEALPix map of the unmasked fraction
   * - Budget
     - :doc:`notebooks/12_correction_budget`
     - Fig. 4 of the technical paper, then the budget of the samples of 08 and 09: whether a
       contamination is detectable, whether correcting it pays, and how precise the correction
       must be

``docs/tools/run_notebooks.py`` executes them in place.
