sys_mapping.masks
=================

``sys_mapping.masks`` takes a catalogue of nuisance sources, a galaxy catalogue and its randoms, and returns circular masks whose radii are measured from the galaxies.
The method and its choices are on :doc:`../masks`.

* :func:`~sys_mapping.masks.stacked_radial_profile` and :func:`~sys_mapping.masks.radial_profiles_by_magnitude`: the stacked density contrast :math:`\delta(r)` of the galaxies around the sources, per magnitude bin, with Poisson or jackknife errors.
* :func:`~sys_mapping.masks.radius_threshold`, :func:`~sys_mapping.masks.radius_asymmetric` and :func:`~sys_mapping.masks.radius_significance`: the three radius criteria; :func:`~sys_mapping.masks.choose_radii` tabulates them.
* :func:`~sys_mapping.masks.fit_radius_magnitude`: the radius as a function of magnitude (log-linear, broken or nodes), returned as a :class:`~sys_mapping.masks.RadiusRelation`; :data:`~sys_mapping.masks.REFERENCE_RELATIONS` holds published relations.
* :class:`~sys_mapping.masks.CircularMask`: the veto flag of any positions, the unmasked fraction of HEALPix pixels, the masked area, and FITS input and output.

The command-line driver is ``scripts/masks/fit_star_mask_radii.py``.

.. automodule:: sys_mapping.masks
   :members:
   :show-inheritance:
   :exclude-members: edges, r_mid, dd, dr, n_gal, n_ran, n_src, delta, sigma, delta_jk, cov, mag_lo, mag_hi, mag_med, meta, form, params, r_min, r_max, reference, func, ra, dec, radius_arcsec, mag
