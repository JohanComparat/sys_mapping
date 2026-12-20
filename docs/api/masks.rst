sys_mapping.masks
=================

``sys_mapping.masks`` takes a catalogue of foreground sources, a galaxy catalogue and its randoms.
It returns circular masks whose radii are measured from the galaxies.
:doc:`../masks` gives the method, and :doc:`../masks_usage` the steps.

* :func:`~sys_mapping.masks.stacked_radial_profile` and :func:`~sys_mapping.masks.radial_profiles_by_magnitude` give the stacked density contrast :math:`\delta(r)` around the sources, per magnitude bin and per source class, with Poisson or jackknife errors.
* :func:`~sys_mapping.masks.radius_threshold`, :func:`~sys_mapping.masks.radius_asymmetric`, :func:`~sys_mapping.masks.radius_significance` and :func:`~sys_mapping.masks.radius_threshold_significant` are the four radius criteria.
  :func:`~sys_mapping.masks.choose_radii` tabulates them.
* :func:`~sys_mapping.masks.fit_radius_magnitude` fits the radius as a function of magnitude (log-linear, broken or nodes) and returns a :class:`~sys_mapping.masks.RadiusRelation`.
  :data:`~sys_mapping.masks.REFERENCE_RELATIONS` holds published relations.
* :class:`~sys_mapping.masks.CircularMask` gives the veto flag of any positions, the unmasked fraction of HEALPix pixels and the masked area.
  It reads and writes FITS tables and mangle polygon files.

The command-line drivers are in ``scripts/masks/``.

.. automodule:: sys_mapping.masks
   :members:
   :show-inheritance:
   :exclude-members: edges, r_mid, dd, dr, n_gal, n_ran, n_src, delta, sigma, delta_jk, cov, mag_lo, mag_hi, mag_med, meta, form, params, r_min, r_max, reference, func, ra, dec, radius_arcsec, mag
