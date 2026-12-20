sys_mapping
===========

``sys_mapping`` takes a galaxy overdensity map and HEALPix maps of the observing conditions (templates), fits the multiplicative and additive contamination the templates imprint, and returns per-galaxy weights and the corrected angular correlation function.
The pages below give the method and its references, the survey-design forecasts, the validation on mocks, the application to Legacy Survey DR10, and the API.

.. image:: https://img.shields.io/badge/templates-10.5281%2Fzenodo.24600373-blue
   :target: https://doi.org/10.5281/zenodo.24600373
   :alt: Templates DOI

The templates are available on Zenodo, `doi:10.5281/zenodo.24600373 <https://doi.org/10.5281/zenodo.24600373>`_: Galactic dust (SFD, Planck), the cosmic infrared background (Planck GNILC, DIRBE), neutral hydrogen (HI4PI, LAB), Gaia DR4 star densities in bins of G and BP − RP (Gaia DR2 star counts up to version 1.4.6), and the observing conditions of the Legacy Surveys DR10 and DR11 south, as HEALPix maps in equatorial coordinates.
`scripts/zenodo/ <https://github.com/JohanComparat/sys_mapping/tree/main/scripts/zenodo>`_ holds the code that built that record.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   overview
   installation
   quickstart
   masks_usage

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   notebooks/01_contamination_basics
   notebooks/02_halo_bias_and_contamination
   notebooks/03_fitting_methods
   notebooks/04_calibrated_statistics
   notebooks/05_nonlinear_responses_isd
   notebooks/06_survey_templates
   notebooks/07_glass_pipeline
   notebooks/08_ls10_bgs_galaxies
   notebooks/09_rema_dr11_clusters
   notebooks/10_star_masks
   notebooks/11_using_star_masks
   notebooks/12_correction_budget

.. toctree::
   :maxdepth: 2
   :caption: Methods & references

   methods
   pedagogy_decontamination
   masks
   bibliography

.. toctree::
   :maxdepth: 2
   :caption: Survey design & forecasting

   detectability_law
   survey_design_synthesis

.. toctree::
   :maxdepth: 2
   :caption: Validation & tests

   testing
   coverage
   results_mock_analysis
   results_systematic_tests
   results_validation
   results_progressive_contamination
   results_real_template_validation
   results_simulation_tests
   results_snr_preselection
   results_algorithm_characterisation
   results_benchmark

.. toctree::
   :maxdepth: 2
   :caption: Application to real data: Legacy Survey DR10

   pipeline_ls10
   results_ls10
   results_ls10_recommendations
   results_ls10_9p0
   results_ls10_9p5
   results_ls10_10p0
   results_ls10_10p25
   results_ls10_10p5
   results_ls10_10p75
   results_ls10_11p0
   results_ls10_11p25
   results_ls10_11p5

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/contamination
   api/likelihood
   api/covariance
   api/maps
   api/inference
   api/nuts
   api/correction
   api/model_selection
   api/bootstrap
   api/utils
   api/power_spectrum
   api/regression
   api/diagnostics
   api/mocks
   api/glass_mocks
   api/simulation
   api/masks
   api/plotting

.. toctree::
   :maxdepth: 1
   :caption: Development

   roadmap
   changelog
