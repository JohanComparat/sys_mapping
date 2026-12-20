Masks around foreground sources
===============================

Near a bright star, a galaxy catalogue holds objects that are not galaxies: fragments of the stellar halo, diffraction spikes and ghosts, split by the deblender.
It also lacks galaxies: those hidden by the star, and those lost to an over-subtracted sky.
A template cannot remove either, since both are confined within a few arcminutes of each star, so the catalogue is masked there.
``sys_mapping.masks`` measures, from the galaxy catalogue itself, the radius to mask around each source as a function of its magnitude, and builds the mask.
It takes a catalogue of sources (Gaia stars here; galaxy clusters, large galaxies or X-ray sources work the same way), the galaxies and their randoms.
It produces the radius per magnitude bin under three criteria, the fitted relation :math:`R(m)`, and a :class:`~sys_mapping.masks.CircularMask` that vetoes galaxies and randoms and gives the unmasked fraction of each HEALPix pixel.
The driver ``scripts/masks/fit_star_mask_radii.py`` runs the whole chain on one sky region; :doc:`masks_usage` says how to run it and apply its outputs, and the API is on :doc:`api/masks`.

Stacked density profile
-----------------------

The sources are split in bins of magnitude.
In each bin, we count the galaxies and the randoms in annuli around every source, and sum over the sources.
The density contrast in an annulus at separation :math:`r` reads:

.. math::

   \delta(r) = \frac{DD(r)/N_D}{DR(r)/N_R} - 1,

with :math:`DD(r)` and :math:`DR(r)` the galaxy and random counts in the annulus, and :math:`N_D` and :math:`N_R` the numbers of galaxies and randoms in the region.
This is the estimator of `Kitanidis et al. (2020) <https://arxiv.org/abs/1911.05714>`__ and `Zhou et al. (2023, App. D) <https://arxiv.org/abs/2208.08515>`__.
The randoms carry the footprint and every other mask, so annuli cut by an edge or by another mask are normalised correctly.
Far from the sources, :math:`\delta \to 0`.
The ratio :math:`N_R/N_D` can instead be taken from the outermost annuli (``normalisation="outer"``), as `Coupon et al. (2018) <https://arxiv.org/abs/1705.00622>`__ normalise to an outer annulus; this removes an offset when the sources sit where the mean density differs from that of the region.
The counts use a k-d tree on unit vectors (``scipy.spatial.cKDTree.count_neighbors``), so a bin of :math:`10^4` stars against :math:`10^6` galaxies takes seconds.

The uncertainty is the jackknife over patches of sources: the sources are sorted along the NESTED HEALPix curve and cut into groups of equal size, and each group is left out in turn.
Without patches, it is the Poisson error on :math:`DD` and :math:`DR`.
The galaxies around neighbouring sources are correlated at large separations, which the jackknife captures and the Poisson error does not.

The halo of a bright star extends over the positions of fainter stars nearby.
The bins are therefore processed from bright to faint: once the radius of a bin is chosen, the galaxies and randoms within that radius of its sources are removed before the fainter bins are measured (``iterative=True``, the default of the driver).

Choice of the radius
--------------------

Three criteria are implemented, and the driver reports them side by side:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Criterion
     - An annulus violates when
     - Source and default
   * - ``threshold``
     - :math:`|\delta| > \varepsilon`
     - Zhou et al. (2023), :math:`\varepsilon = 0.10`
   * - ``asymmetric``
     - :math:`\delta > \varepsilon_+` or :math:`\delta < -\varepsilon_-`
     - `Lopez et al. (2025) <https://arxiv.org/abs/2512.14848>`__, :math:`\varepsilon_+ = 0.05`, :math:`\varepsilon_- = 0.15`
   * - ``significance``
     - :math:`|\delta| > n_\sigma\,\sigma`
     - :math:`n_\sigma = 3`

For each criterion, the radius is where the violation ends, interpolated in :math:`\log r` between the outermost violating annulus and the next.
We choose the outermost violation, not the first annulus that satisfies the criterion, so that a noisy annulus inside the contaminated zone cannot shrink the radius.
The radius is zero when no annulus violates, and undefined (flagged) when the outermost annulus violates, in which case the outer edge must be increased.
The jackknife gives an uncertainty on the radius by applying the criterion to each leave-one-out profile.

The two threshold criteria give a radius that does not depend on the size of the catalogue.
The significance criterion gives a radius that grows with the catalogue, since smaller residuals become significant; it is the strictest of the three for a large survey.

Radius as a function of magnitude
---------------------------------

The radii of the bins are fitted with :func:`~sys_mapping.masks.fit_radius_magnitude`:

.. math::

   \log_{10} R = a + b\,m,

the form of the Legacy Surveys relation :math:`R = 1630'' \times 1.396^{-G}` (:math:`a = 3.212`, :math:`b = -0.145`).
A broken form, with two slopes meeting at :math:`m_{\rm b}`, follows a change of regime such as the halo-dominated bright end; the nodes form interpolates :math:`\log_{10} R` between the measured radii, as Zhou et al. (2023) do.
Bins with a zero radius are left out of the fit.
The final mask applies the fitted relation to every source, with an optional floor and cap.

Published relations for Gaia stars are in :data:`~sys_mapping.masks.REFERENCE_RELATIONS`, for comparison:

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Key
     - Relation (:math:`R` in arcsec)
     - Reference
   * - ``legacypipe_medium``
     - :math:`1630 \times 1.396^{-G}`, Gaia :math:`G < 16`
     - legacypipe ``mask_radius_for_mag``; `Dey et al. (2019) <https://arxiv.org/abs/1804.08657>`__
   * - ``legacypipe_bright``
     - half of the above, :math:`G < 13`
     - idem
   * - ``hsc_arcturus``
     - :math:`708.9\,e^{-G/8.41}` (:math:`G < 9`), :math:`694.7\,e^{-G/4.04}` (:math:`G \ge 9`)
     - `Coupon et al. (2018) <https://arxiv.org/abs/1705.00622>`__
   * - ``eboss_gaia``
     - :math:`10^{2.32 - 0.07\,G}`
     - `Raichoor et al. (2021) <https://arxiv.org/abs/2007.09007>`__
   * - ``desi_lrg_south``
     - nodes from 429 (:math:`G = 4`) to 5 (:math:`G = 18`)
     - Zhou et al. (2023, App. D), DESI LRG Gaia mask, South

Other surveys fit the same kind of relation with other forms: DES Y1 linear in magnitude for 2MASS and Yale stars (`Drlica-Wagner et al. 2018 <https://arxiv.org/abs/1708.01531>`__), BOSS quadratic in Tycho :math:`B_T` (`Reid et al. 2016 <https://arxiv.org/abs/1509.06529>`__), and DESI targets cubic in Tycho :math:`V_T` (Kitanidis et al. 2020).

The mask
--------

:class:`~sys_mapping.masks.CircularMask` holds the centres and radii.
Its veto is exact: a k-d tree of the objects is queried with the radius of each circle.
Its HEALPix map divides each pixel into sub-pixels (by default :math:`16^2`) and counts those whose centre lies in a circle, so the sub-pixel must resolve the smallest radius: at N_side 16384 the sub-pixels are 12.9 arcsec across.
The area lost as a function of the faintest masked magnitude, :meth:`~sys_mapping.masks.CircularMask.area_vs_mag_max`, counts overlapping circles once.

The star positions must be at the epoch of the galaxy catalogue.
The Gaia DR4 bright-star catalogue of ``scripts/stars_gaia_dr4`` (branch ``stars-gaia-dr4``) carries them at the epochs of the Legacy Surveys DR11 sweeps (2016.0), Euclid DR1 (2024.75) and Rubin DP2 (2025.9), as ``RA_<EPOCH>`` and ``DEC_<EPOCH>``; the driver selects them with ``--epoch``.

The galaxies must not be masked already around the same stars, or the profile is flat by construction.
For the Legacy Surveys, the driver therefore selects the sweep objects with no cut on ``MASKBITS``, and the randoms likewise.

First application: Legacy Surveys DR11 south
--------------------------------------------

We ran the driver on the three DR11 south sweeps at :math:`0^\circ < \alpha < 5^\circ`, :math:`-15^\circ < \delta < 0^\circ` (74 deg²), with the galaxies selected as ``TYPE`` not ``PSF``, dereddened :math:`r < 23` and at least one observation in :math:`g`, :math:`r` and :math:`z`, and no cut on ``MASKBITS``.
This gives 1.69 million galaxies (22 700 deg⁻²), against 184 000 randoms from ``randoms-south-1-0`` (2 500 deg⁻²) and the 27 834 Gaia DR4 stars with :math:`G < 16` in the box padded by 0.5°, at epoch 2016.0.
The profiles use 25 annuli from 2 to 1 800 arcsec, 50 jackknife patches and the bins :math:`G = 4, 8, 9, \dots, 16`, processed from bright to faint.

.. figure:: _static/masks/ls_dr11_south_profiles.png
   :width: 100%

   Stacked density contrast :math:`\delta(r)` of the DR11 south galaxies around Gaia DR4 stars, in bins of G (black, jackknife :math:`1\sigma` band in grey), and the TreeCorr cross-correlation :math:`w_{gs}(\theta)` of the same samples (dashed).
   The vertical lines mark the radii of the three criteria; the dotted lines are :math:`\pm 0.1`.
   Each profile is empty in the core and in excess just outside it.

Every bin shows the same structure: a core where the catalogue holds almost no galaxy, then an excess of 20 to 40 per cent in a ring, then zero.
The TreeCorr Landy–Szalay cross-correlation follows :math:`\delta(r)` outside the core.
The ``threshold`` radius (:math:`|\delta| < 0.10`) is the outer edge of the ring: 223 arcsec at :math:`4 \le G < 8`, 41 arcsec at :math:`10 \le G < 11`, 27 arcsec at :math:`12 \le G < 13` and 11 arcsec at :math:`15 \le G < 16`.
The ``asymmetric`` radii are 8 to 65 per cent larger, since its 5 per cent limit on the excess is crossed further out.
The ``significance`` radii are the smallest: with 2 500 randoms per deg², the ring around the brightest stars is detected at only :math:`2.5`–:math:`3\sigma` per annulus.

.. figure:: _static/masks/ls_dr11_south_radius_mag.png
   :width: 70%

   Masking radius as a function of Gaia G on the DR11 south box, for the three criteria (points, jackknife errors), the log-linear fit to the ``threshold`` radii (thick blue line), and the published relations (grey).

The log-linear fit to the ``threshold`` radii gives :math:`a = 3.25 \pm 0.13` and :math:`b = -0.145 \pm 0.011`, against :math:`a = 3.212` and :math:`b = -0.145` for the Legacy Surveys relation of the MEDIUM bit.
The same fit to the ``asymmetric`` radii gives :math:`b = -0.140 \pm 0.014`, and to the ``significance`` radii :math:`b = -0.134 \pm 0.015` with :math:`a` lower by 0.41.
The relation measured on these galaxies therefore has the slope of the one that legacypipe applies, with radii 8 per cent larger.

.. figure:: _static/masks/ls_dr11_south_area.png
   :width: 60%

   Area masked on the DR11 south box as a function of the faintest masked star, for the fitted relation (blue) and for the Legacy Surveys MEDIUM relation (dashed), with overlapping circles counted once.

The fitted mask removes 4.15 per cent of the randoms and 4.13 per cent of the galaxies, against 3.70 per cent of the randoms flagged MEDIUM by legacypipe.
The galaxies inside the mask are as dense as the average because the empty core and the excess ring compensate; the mask is needed for the shape of the profile, not for the number of galaxies.
Stars with :math:`G < 12` mask 2.0 deg² and those with :math:`12 \le G < 16` add 1.2 deg², 37 per cent of the total.

.. figure:: _static/masks/ls_dr11_south_profiles_masked.png
   :width: 100%

   Stacked density contrast around the same stars after masking, in the convention of the first figure.
   Inside the mask the annuli hold no randoms and are not drawn.

After masking, :math:`|\delta| < 0.05` beyond the second annulus outside the mask in every bin.
Within the first two annuli, six of the nine bins keep an excess between 0.1 and 0.5, the largest at :math:`13 \le G < 15`.
These annuli lie at the radius the relation gives at the median magnitude of the bin, which is too small for the brightest stars of the bin; the excess of :math:`0.18 \pm 0.08` at 180 arcsec around the 74 stars with :math:`G < 8` has the same origin.
A floor on the radius, narrower bins at the bright end, or the ``nodes`` form evaluated at the bright edge of each bin would remove them, at the cost of more area.

Limitations and outlook
-----------------------

A circle does not follow diffraction spikes, bleed trails or ghosts, which extend beyond the radius that clears the halo; HSC and Euclid add rectangles of :math:`1.5R \times 0.15R` along the spikes (Coupon et al. 2018).
The bright bins hold few stars per region, so their radii are noisy unless the region is large.
The method takes any source catalogue, but only Gaia stars have been tested so far.
