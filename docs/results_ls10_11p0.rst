.. This page is written by scripts/generate_results_ls10_summary.py; edit that script, not this file.

.. _sample-11p0:

BGS VLIM log M* ≥ 11.0, z < 0.35
================================

The sample holds 1,619,838 galaxies and is issued at NSIDE 64, with 74.8 galaxies per pixel over 21,646 pixels.
The leading template is ``GAIA_phot_rp_mean_flux``, at calibrated significance 4.45 and family-wise p ≤ 0.0025.
The recommended column is ``WEIGHT_SYS``: a template is detected (family-wise p ≤ 0.0025); the NSIDE 64 likelihood ratio does not require the multiplicative term (p = 0.078), so WEIGHT_ADD is the simpler alternative.

.. contents:: On this page
   :local:
   :depth: 1

.. seealso::

   :doc:`results_ls10` compares the nine samples.

Template significance
---------------------

.. csv-table::
   :header: "template", "S cal", "S iid", "p", "κ"

   "GAIA_phot_rp_mean_flux", "4.45", "4.15", "0.0025", "0.93"
   "GAIA_phot_g_mean_flux", "3.19", "3.19", "0.0050", "1.00"
   "GAIA_phot_bp_mean_flux", "2.25", "2.32", "0.0274", "1.03"
   "GAIA_nstar_medium", "1.38", "4.08", "0.1546", "2.95"
   "LS10_GALDEPTH_G", "1.30", "2.60", "0.2020", "2.00"
   "LS10_PSFSIZE_R", "1.23", "2.72", "0.2195", "2.21"
   "LS10_GALDEPTH_Z", "1.10", "2.21", "0.2693", "2.02"
   "GAIA_nstar_faint", "0.78", "1.96", "0.4514", "2.50"
   "LS10_GALDEPTH_R", "0.74", "1.40", "0.4788", "1.89"
   "LS10_NOBS_R", "0.32", "0.60", "0.7157", "1.85"
   "LS10_EBV", "0.29", "1.09", "0.7606", "3.69"

The significances are calibrated on 400 realisations; p is the per-template p-value, with floor 0.0025.

Fitted amplitudes (NSIDE 64)
----------------------------

.. csv-table::
   :header: "template", "a OLS", "a ElasticNet", "a ISD-1", "a ISD-3", "a MCMC-add", "a MCMC-comb", "b MCMC-comb"

   "GAIA_nstar_faint", "+0.0161", "-0.0000", "+0.0000", "+0.0000", "+0.0161", "+0.0064", "+0.0187"
   "GAIA_nstar_medium", "-0.0335", "-0.0185", "-0.0171", "+0.0000", "-0.0334", "-0.0305", "+0.0241"
   "GAIA_phot_bp_mean_flux", "-0.0098", "-0.0023", "+0.0000", "+0.0000", "-0.0098", "-0.0094", "+0.0110"
   "GAIA_phot_g_mean_flux", "+0.0202", "-0.0000", "+0.0000", "+0.0000", "+0.0202", "+0.0124", "+0.0117"
   "GAIA_phot_rp_mean_flux", "-0.0231", "-0.0084", "-0.0159", "-0.0181", "-0.0231", "-0.0146", "-0.0378"
   "LS10_EBV", "-0.0027", "-0.0015", "+0.0000", "+0.0000", "-0.0027", "+0.0063", "+0.0421"
   "LS10_GALDEPTH_G", "+0.0066", "+0.0053", "+0.0000", "+0.0000", "+0.0066", "-0.0038", "-0.0209"
   "LS10_GALDEPTH_R", "+0.0046", "+0.0050", "+0.0000", "+0.0144", "+0.0046", "+0.0176", "+0.0197"
   "LS10_GALDEPTH_Z", "+0.0051", "+0.0038", "+0.0000", "+0.0000", "+0.0051", "+0.0181", "-0.0034"
   "LS10_NOBS_R", "+0.0017", "+0.0004", "+0.0000", "+0.0000", "+0.0017", "-0.0108", "+0.0275"
   "LS10_PSFSIZE_R", "-0.0059", "-0.0043", "+0.0000", "+0.0000", "-0.0059", "-0.0043", "-0.0004"

Amplitudes are per unit template standard deviation on the footprint.

Weights
-------

.. csv-table::
   :header: "column", "min", "max", "1 %", "99 %", "clipped", "identically 1"

   "WEIGHT_OLS", "0.683", "1.217", "0.930", "1.101", "0.000 %", "no"
   "WEIGHT_ENET", "0.760", "1.237", "0.940", "1.089", "0.000 %", "no"
   "WEIGHT_ISD1", "0.925", "1.132", "0.939", "1.099", "0.000 %", "no"
   "WEIGHT_ISD3", "0.932", "1.109", "0.939", "1.099", "0.000 %", "no"
   "WEIGHT_ADD", "0.050", "1.931", "0.922", "1.112", "0.000 %", "no"
   "WEIGHT_COMB", "0.050", "9.885", "0.912", "1.114", "0.004 %", "no"

.. figure:: /_static/results_ls10/issued/LS10_VLIM_ANY_11.0_Mstar_12.0_0.05_z_0.35_N_1619838_NSIDE0064_weight_map.png
   :width: 95%

   Weight maps at NSIDE 64, one panel per method.

.. figure:: /_static/results_ls10/issued/LS10_VLIM_ANY_11.0_Mstar_12.0_0.05_z_0.35_N_1619838_NSIDE0064_weight_hist.png
   :width: 70%

   Distributions of the weights of the six methods.

Angular correlation function
----------------------------

.. figure:: /_static/results_ls10/issued/LS10_VLIM_ANY_11.0_Mstar_12.0_0.05_z_0.35_N_1619838_NSIDE0064_wtheta.png
   :width: 80%

   Observed and corrected w(θ) for the six methods, with the full cross-template correction.

.. csv-table:: Ratio of corrected to observed w(θ) per method.
   :header: "method", "at 30′", "smallest ratio", "at θ"

   "OLS", "0.985", "0.807", "220′"
   "ElasticNet", "0.990", "0.862", "220′"
   "ISD-1", "0.995", "0.931", "220′"
   "ISD-3", "0.998", "0.998", "26′"
   "MCMC-add", "0.985", "0.807", "220′"
   "MCMC-comb", "0.978", "0.789", "220′"

Likelihood ratio between the additive and combined models
---------------------------------------------------------

.. csv-table::
   :header: "NSIDE", "λ LR", "mock p", "null mean / max", "N"

   "32", "1022.0", "0.020", "39.8 / 103.9", "50"
   "64", "79.6", "0.078", "37.2 / 125.8", "50"

Residual scatter at three resolutions
-------------------------------------

.. csv-table:: Residual scatter :math:`\hat\sigma` per method.
   :header: "method", "NSIDE 32", "NSIDE 64", "NSIDE 128"

   "OLS", "0.2971", "0.2973", "0.4580"
   "ElasticNet", "0.2977", "0.2974", "0.4581"
   "ISD-1", "0.2979", "0.2976", "0.4583"
   "ISD-3", "0.2982", "0.2983", "0.4585"
   "MCMC-add", "0.2975", "0.2974", "0.4581"
   "MCMC-comb", "0.2808", "0.3074", "0.4818"
