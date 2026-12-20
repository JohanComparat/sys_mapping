Masks around foreground sources
===============================

``sys_mapping.masks`` takes a catalogue of foreground sources, a galaxy catalogue and its randoms.
It returns the radius to mask around each source as a function of its magnitude, and the mask.
The radius comes from the galaxies themselves.
Near a bright star, the catalogue holds spurious objects: fragments of the stellar halo, diffraction spikes and ghosts.
It also lacks galaxies hidden by the star or lost to an over-subtracted sky.
Both effects lie within a few arcminutes of each star, below the resolution of the templates, so the catalogue is masked there.
The sources tested so far are Gaia stars.
Galaxy clusters, large galaxies or X-ray sources enter the same way.

The page describes the estimator, the choice of the radius, the fit in magnitude and the mask.
It then gives the first application to the Legacy Surveys DR11, the comparison with mangle, the split of the stars in colour and the residuals left beyond the Legacy Surveys mask.
:doc:`masks_usage` says how to run the drivers and apply the outputs, and :doc:`api/masks` holds the API.

Stacked density profile
-----------------------

The sources are split in bins of magnitude.
In each bin, we count the galaxies and the randoms in annuli around every source, and sum over the sources.
The density contrast in an annulus at separation :math:`r` reads:

.. math::

   \delta(r) = \frac{DD(r)/N_D}{DR(r)/N_R} - 1,

with :math:`DD(r)` and :math:`DR(r)` the galaxy and random counts in the annulus, and :math:`N_D` and :math:`N_R` the numbers of galaxies and randoms in the region.
This is the estimator of `Kitanidis et al. (2020, Sect. 4) <https://ui.adsabs.harvard.edu/abs/2020MNRAS.496.2262K/abstract>`__ and `Zhou et al. (2023, App. D) <https://ui.adsabs.harvard.edu/abs/2023AJ....165...58Z/abstract>`__.
The randoms carry the footprint and every other mask.
Annuli cut by an edge or by another mask are therefore normalised correctly.
Far from the sources, :math:`\delta \to 0`.

By default, :math:`N_R/N_D` is the ratio over the whole region.
With ``normalisation="outer"``, it comes from the outermost annuli, as `Coupon et al. (2018) <https://ui.adsabs.harvard.edu/abs/2018PASJ...70S...7C/abstract>`__ normalise to an outer annulus.
This removes an offset when the sources sit where the mean density differs from that of the region.

The uncertainty is the jackknife over patches of sources.
The sources are sorted along the NESTED HEALPix curve and cut into groups of equal size, and each group is left out in turn.
The jackknife captures the correlation of the galaxies around neighbouring sources.
Without patches, the uncertainty is the Poisson error on :math:`DD` and :math:`DR`.
The counts use ``scipy.spatial.cKDTree.count_neighbors`` on unit vectors.

The halo of a bright star covers fainter stars nearby.
We therefore process the bins from bright to faint (``iterative=True``).
Once the radius of a bin is chosen, the galaxies and randoms within that radius of its sources are removed before the fainter bins are measured.

Choice of the radius
--------------------

An annulus *violates* when its contrast exceeds a limit.
The radius is where the outermost violation ends, interpolated in :math:`\log r` between that annulus and the next.
We choose the outermost violation so that a noisy annulus inside the contaminated zone leaves the radius unchanged.
The radius is zero when no annulus violates.
It is undefined and flagged when the outermost annulus violates, and the outer edge must then increase.
Its uncertainty comes from applying the criterion to each jackknife profile.
Four criteria are implemented:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Criterion
     - An annulus violates when
     - Source and default
   * - ``threshold``
     - :math:`|\delta| > \varepsilon`
     - Zhou et al. (2023), :math:`\varepsilon = 0.10`
   * - ``asymmetric``
     - :math:`\delta > \varepsilon_+` or :math:`\delta < -\varepsilon_-`
     - `Lopez et al. (2026) <https://ui.adsabs.harvard.edu/abs/2026A%26C....5501083L/abstract>`__, :math:`\varepsilon_+ = 0.05`, :math:`\varepsilon_- = 0.15`
   * - ``significance``
     - :math:`|\delta| > n_\sigma\,\sigma`
     - :math:`n_\sigma = 3`
   * - ``threshold_significant``
     - :math:`|\delta| > \max(\varepsilon, n_\sigma\,\sigma)`
     - this package, :math:`\varepsilon = 0.10`, :math:`n_\sigma = 3`

The two threshold criteria give a radius independent of the size of the catalogue.
The significance criterion gives a radius that grows with the catalogue, since smaller residuals become significant.
The combined criterion keeps the threshold and ignores the annuli where noise alone crosses it.
We use it for sparse samples and small regions.

Radius as a function of magnitude
---------------------------------

:func:`~sys_mapping.masks.fit_radius_magnitude` fits the radii of the bins with:

.. math::

   \log_{10} R = a + b\,m.

The Legacy Surveys relation of the MEDIUM bit has this form, :math:`R = 1630'' \times 1.396^{-m}`, i.e. :math:`a = 3.212` and :math:`b = -0.145`.
A broken form has two slopes meeting at :math:`m_{\rm b}`, as the HSC relation at :math:`G = 9`.
The nodes form interpolates :math:`\log_{10} R` between the measured radii.
Bins with a zero radius are left out of the fit.
The mask applies the fitted relation to every source, with an optional floor and cap.

:data:`~sys_mapping.masks.REFERENCE_RELATIONS` holds published relations for Gaia stars:

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - Key
     - Relation (:math:`R` in arcsec)
     - Reference
   * - ``legacypipe_medium``
     - :math:`1630 \times 1.396^{-m}`, :math:`m < 16`
     - legacypipe ``reference.py``, with :math:`m = \min(G, z_{\rm pred} + 1)`, and `Dey et al. (2019) <https://ui.adsabs.harvard.edu/abs/2019AJ....157..168D/abstract>`__
   * - ``legacypipe_bright``
     - half of the above, :math:`m < 13`
     - legacypipe ``reference.py``
   * - ``hsc_arcturus``
     - :math:`708.9\,e^{-G/8.41}` (:math:`G < 9`), :math:`694.7\,e^{-G/4.04}` (:math:`G \ge 9`)
     - Coupon et al. (2018)
   * - ``eboss_gaia``
     - :math:`10^{2.32 - 0.07\,G}`
     - `Raichoor et al. (2021) <https://ui.adsabs.harvard.edu/abs/2021MNRAS.500.3254R/abstract>`__
   * - ``desi_lrg_south``
     - nodes from 429 (:math:`G = 4`) to 5 (:math:`G = 18`)
     - Zhou et al. (2023, App. D, Fig. 20), approximate

Legacypipe takes :math:`m = G` for most stars and :math:`z_{\rm pred} + 1` for the reddest ones.
The relations of this package take :math:`G`.
The DESI LRG mask reads its radii from a column of the DESI reference star catalogue, so its nodes here serve for comparison only.
Other surveys fit the radius with other forms.
DES Y1 is linear in magnitude for 2MASS and Yale stars (`Drlica-Wagner et al. 2018 <https://ui.adsabs.harvard.edu/abs/2018ApJS..235...33D/abstract>`__).
BOSS is quadratic in Tycho :math:`B_T` (`Reid et al. 2016 <https://ui.adsabs.harvard.edu/abs/2016MNRAS.455.1553R/abstract>`__).
The DESI targets are cubic in Tycho :math:`V_T` (Kitanidis et al. 2020).
DES Y3 and Y6 keep foreground masks of the same kind in their Gold catalogues (`Sevilla-Noarbe et al. 2021 <https://ui.adsabs.harvard.edu/abs/2021ApJS..254...24S/abstract>`__, `Bechtol et al. 2026 <https://ui.adsabs.harvard.edu/abs/2026ApJS..282...62B/abstract>`__).
The full list, with ADS and arXiv links, is on :doc:`bibliography`.

The mask
--------

:class:`~sys_mapping.masks.CircularMask` holds the centres and radii.
Its veto queries a k-d tree of the objects with the radius of each circle, and is exact.
Its HEALPix map divides each pixel into :math:`16^2` sub-pixels by default and counts those whose centre lies in a circle.
The sub-pixel must resolve the smallest radius: at N_side 16384 it is 12.9 arcsec across.
:meth:`~sys_mapping.masks.CircularMask.area_vs_mag_max` gives the area lost as a function of the faintest masked magnitude, with overlapping circles counted once.

The star positions must be at the epoch of the galaxy catalogue.
The Gaia DR4 bright-star catalogue of ``scripts/stars_gaia_dr4`` carries them at the epochs of the Legacy Surveys DR11 sweeps (2016.0), Euclid DR1 (2024.75) and Rubin DP2 (2025.9), as ``RA_<EPOCH>`` and ``DEC_<EPOCH>``.
The galaxies must be unmasked around the same stars, or the profile is flat by construction.
A catalogue already masked gives instead the contamination left beyond its mask (see :ref:`masks-colour`).

First application: Legacy Surveys DR11 south
--------------------------------------------

We ran ``scripts/masks/fit_star_mask_radii.py`` on the three DR11 south sweeps at :math:`0^\circ < \alpha < 5^\circ` and :math:`-15^\circ < \delta < 0^\circ` (74 deg²).
The galaxies have ``TYPE`` other than ``PSF``, dereddened :math:`r < 23` and at least one observation in :math:`g`, :math:`r` and :math:`z`, with no cut on ``MASKBITS``.
This gives 1.69 million galaxies (22 700 deg⁻²) and 184 000 randoms from ``randoms-south-1-0`` (2 500 deg⁻²).
The stars are the 27 834 Gaia DR4 stars with :math:`G < 16` in the region padded by 0.5°, at epoch 2016.0.
The profiles use 25 annuli from 2 to 1 800 arcsec, 50 jackknife patches and the bins :math:`G = 4, 8, 9, \dots, 16`.

.. figure:: _static/masks/ls_dr11_south_profiles.png
   :width: 100%

   Stacked density contrast :math:`\delta(r)` of the DR11 south galaxies around Gaia DR4 stars, in bins of G (black, jackknife :math:`1\sigma` band in grey), and the TreeCorr cross-correlation :math:`w_{gs}(\theta)` of the same samples (dashed).
   The vertical lines mark the radii of the three criteria, and the dotted lines :math:`\pm 0.1`.

Every bin holds almost no galaxy in the core, then an excess of 20 to 40% in a ring, then zero, see Fig. 1.
The TreeCorr Landy–Szalay cross-correlation follows :math:`\delta(r)` outside the core.
The ``threshold`` radius marks the outer edge of the ring.
It is 223 arcsec at :math:`4 \le G < 8`, 41 arcsec at :math:`10 \le G < 11`, 27 arcsec at :math:`12 \le G < 13` and 11 arcsec at :math:`15 \le G < 16`.
The ``asymmetric`` radii are 8 to 65% larger, since its limit of 5% on the excess is crossed further out.
The ``significance`` radii are the smallest.
With 2 500 randoms per deg², the ring around the brightest stars reaches only :math:`2.5`–:math:`3\sigma` per annulus.

.. figure:: _static/masks/ls_dr11_south_radius_mag.png
   :width: 70%

   Masking radius as a function of Gaia G on the DR11 south region, for the three criteria (points, jackknife errors), the log-linear fit to the ``threshold`` radii (thick blue line) and the published relations (grey).

The radius measured on these galaxies has the slope of the Legacy Surveys relation, with radii 8% larger, see Fig. 2.
The log-linear fit to the ``threshold`` radii gives :math:`a = 3.25 \pm 0.13` and :math:`b = -0.145 \pm 0.011`.
The fit to the ``asymmetric`` radii gives :math:`b = -0.140 \pm 0.014`.
The fit to the ``significance`` radii gives :math:`b = -0.134 \pm 0.015`, with :math:`a` lower by 0.41.

.. figure:: _static/masks/ls_dr11_south_area.png
   :width: 60%

   Area masked on the DR11 south region as a function of the faintest masked star, for the fitted relation (blue) and the Legacy Surveys MEDIUM relation (dashed), with overlapping circles counted once.

The fitted mask removes 4.15% of the randoms, against 3.70% for the MEDIUM bit of legacypipe, see Fig. 3.
It removes 4.13% of the galaxies.
The empty core and the excess ring compensate, so the mask corrects the shape of the profile more than the number of galaxies.
Stars with :math:`G < 12` mask 2.0 deg².
Stars with :math:`12 \le G < 16` add 1.2 deg², 37% of the total.

.. figure:: _static/masks/ls_dr11_south_profiles_masked.png
   :width: 100%

   Stacked density contrast around the stars of Fig. 1 after masking, in the convention of Fig. 1.
   Annuli inside the mask hold no randoms and are left out.

After masking, :math:`|\delta| < 0.05` beyond the second annulus outside the mask in every bin, see Fig. 4.
In the first two annuli, six of the nine bins keep an excess between 0.1 and 0.5, the largest at :math:`13 \le G < 15`.
These annuli lie at the radius of the median magnitude of the bin, which is too small for its brightest stars.
The excess of :math:`0.18 \pm 0.08` at 180 arcsec around the 74 stars with :math:`G < 8` has the same origin.
A floor on the radius, narrower bright bins or the ``nodes`` form at the bright edge of each bin would remove it, at the cost of more area.

Comparison with mangle and healsparse
-------------------------------------

mangle describes a mask as a union of spherical polygons bounded by caps (`Hamilton & Tegmark 2004 <https://ui.adsabs.harvard.edu/abs/2004MNRAS.349..115H/abstract>`__).
Its second version pixelises the polygons for speed (`Swanson et al. 2008 <https://ui.adsabs.harvard.edu/abs/2008MNRAS.387.1391S/abstract>`__), and ``pymangle`` reads its files in Python.
healsparse stores masks as sparse HEALPix maps and realises circles and polygons on them (`Rykoff & Sanchez 2026 <https://ui.adsabs.harvard.edu/abs/2026ascl.soft08006R/abstract>`__).
DES and Rubin use it.
A circle is a mangle polygon with one cap.
:meth:`~sys_mapping.masks.CircularMask.to_mangle` writes one such polygon per circle, and :meth:`~sys_mapping.masks.CircularMask.from_mangle` reads circles back, merging the pieces of a pixelised file.

We compared the veto, the area and the run time on two masks with ``scripts/masks/compare_mask_tools.py``:

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * -
     - SDSS bright objects (E. Rykoff), mangle file
     - DR11 south, this page
   * - Circles (polygons)
     - 133 (148, pixelised)
     - 27 834 (27 834)
   * - Points tested
     - :math:`10^6` within 1.5 radii of a circle
     - 1 686 274 galaxies; 184 265 randoms
   * - Disagreements of the veto
     - 0
     - 0; 0
   * - Time, ``pymangle`` / ``CircularMask.veto``
     - 0.51 s / 0.40 s
     - 282 s / 0.45 s; 33 s / 0.12 s
   * - Area: sum of polygons / union
     - 36.72 / 36.08 deg²
     - 3.79 / 3.64 deg²

The veto of ``CircularMask`` equals that of ``pymangle`` on every point.
The sum of the mangle polygon areas counts overlapping circles twice, since the files are unbalkanised.
The union of ``CircularMask`` counts them once.
The DR11 file written by ``to_mangle`` is unpixelised, so ``pymangle`` tests every point against every polygon.
Pixelising it needs the mangle binaries, which narrow the gap in time.
The comparison with healsparse waits for its installation in the development environment.

.. _masks-colour:

Stars split in colour, galaxies split in colour
-----------------------------------------------

The halo and the ghosts of a star depend on its spectrum, and the galaxies a deblender confuses with them depend on their own colour.
``scripts/masks/fit_star_mask_by_colour.py`` measures the profiles per class of Gaia :math:`G_{\rm BP} - G_{\rm RP}` within each bin of G.
The classes are those of the star catalogues of ``scripts/stars_gaia_dr4/05b_colour_split.py``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - G
     - Classes in :math:`G_{\rm BP} - G_{\rm RP}`
   * - :math:`G < 14`
     - :math:`< 1.1`, :math:`\ge 1.1`
   * - :math:`G \ge 14`
     - :math:`< 0.7` (white dwarfs, horizontal branch), 0.7–1.1 (turn-off), 1.1–1.8 (K dwarfs), :math:`\ge 1.8` (M dwarfs)
   * - all
     - no :math:`G_{\rm BP} - G_{\rm RP}`

The iteration from bright to faint removes, after each bin, the area at the radius of each class.
Classes with fewer than 100 stars in a bin are reported but left out of the iteration and of the mask.
The driver reads ready-made samples, such as the LS11 RED, BLUE and ALL samples of the ``sum_stat`` data vector.
These samples are already masked with the Legacy Surveys MASKBITS BRIGHT, MEDIUM, GALAXY and CLUSTER, and so are their randoms.
Their profiles therefore measure the contamination left beyond that mask.
By default, each star takes the radius of its cell in G and colour under ``threshold_significant``, zero where the Legacy Surveys mask suffices.
``scripts/masks/compare_colour_masks.py`` sets the cells of the RED, BLUE and ALL samples side by side.

Residuals beyond the Legacy Surveys mask
----------------------------------------

We measured the profiles around the Gaia DR4 stars with :math:`G < 16` in the LS11 RED, BLUE and ALL samples with :math:`M_* \ge 10^{10.8}\,M_\odot` and :math:`0.2 < z \le 0.3`.
The samples hold 1.24, 0.89 and 2.13 million galaxies, with ``WEIGHT_SYS`` applied and ten randoms per galaxy.
RED and BLUE are split in :math:`u - r` colour.
The stars fall in 38 cells: bins of G from 4–8, 8–10 and one magnitude wide to 14, then half a magnitude wide to 16, times the colour classes above.
Each profile has 25 annuli from 2 arcsec to 30 arcmin, with jackknife errors.
Annuli with fewer than 30 randoms lie inside the Legacy Surveys mask and are left out.
The measurement is ``scripts/20_star_mask_residuals.py`` of ls11-rmagGAL, which reads the outputs of ``fit_star_mask_by_colour.py``.

Over all cells, the residual is consistent with zero.
The :math:`\chi^2` is 569 for 639 annuli in RED, 491 for 633 in BLUE and 447 for 642 in ALL.
In each sample, 1.7 annuli are expected beyond :math:`3\sigma`; we find 10, 3 and 8, respectively.
From :math:`G = 10` to 16, the mean :math:`|\delta|` within 1 arcmin of the star is below 2% and within :math:`2\sigma` of zero in every colour class.
Since :math:`\chi^2/{\rm dof} < 1`, the jackknife errors are conservative.

.. figure:: _static/masks/ls11_v5_bright_star_residuals.png
   :width: 100%

   Galaxy density contrast :math:`\delta(r)` beyond the Legacy Surveys mask around Gaia DR4 stars, in the LS11 RED (orange circles), BLUE (blue squares) and ALL (grey triangles) samples, with jackknife :math:`1\sigma` errors.
   Left: :math:`G < 8`, :math:`G_{\rm BP} - G_{\rm RP} > 1.1`.
   Centre: :math:`8 \le G < 10`, :math:`G_{\rm BP} - G_{\rm RP} > 1.1`.
   Right: :math:`G < 8`, :math:`G_{\rm BP} - G_{\rm RP} < 1.1`.

The exception is the brightest red stars, see Fig. 5.
They are the 13 300 stars with :math:`G < 8` and :math:`G_{\rm BP} - G_{\rm RP} > 1.1`, mostly K and M giants.
Around them, RED galaxies are missing out to 9 arcmin.
The contrast is :math:`-0.13` at 2.3 arcmin (:math:`3.1\sigma`), :math:`-0.08` at 3.9 arcmin (:math:`4.7\sigma`), :math:`-0.05` at 5.1 arcmin and :math:`-0.02` at 8.8 arcmin.
BLUE galaxies are in excess, :math:`+0.11` at 3.0 arcmin (:math:`4.0\sigma`).
Within 13 arcmin of these stars, which covers 8.8% of the area with overlaps counted twice, the net loss is :math:`0.23 \pm 0.05\%` of the RED sample.
It is :math:`0.14 \pm 0.05\%` of ALL and :math:`0.00 \pm 0.05\%` of BLUE.
Stars of the same G bluer than :math:`G_{\rm BP} - G_{\rm RP} = 1.1` show no signal (:math:`\chi^2/{\rm dof}` of 0.7–0.9).
Red stars with :math:`8 \le G < 10` give the same sign in RED, :math:`\delta \approx -0.04` at 1.3–3 arcmin (up to :math:`3.6\sigma`).
Integrated, their deficit is :math:`-0.28 \pm 0.19\%`, not significant.

The signs are opposite in RED and BLUE, and the deficit in ALL is smaller.
This points to galaxies moved from the red to the blue class near these stars, rather than lost from the catalogue.
Scattered light or sky subtraction in the red bands are possible causes, not yet checked.

The ``threshold_significant`` radii of the cells mask 0.11% of the randoms in RED, 0.17% in BLUE and 0.03% in ALL.
At :math:`G > 13`, their radii of 5–15 arcsec come from single noisy annuli.
The deficit at 2–9 arcmin stays below the floor of 0.10.
So we do not apply these masks.
A mask of about 10 arcmin around the stars with :math:`G < 8` and :math:`G_{\rm BP} - G_{\rm RP} > 1.1`, common to RED and BLUE, would remove the signal.
Without it, the signal is a systematic of the red and blue split at small scales (:math:`\ell \gtrsim 1000`).

Limitations and outlook
-----------------------

A circle misses diffraction spikes, bleed trails and ghosts, which extend beyond the radius that clears the halo.
HSC adds rectangles of :math:`1.5R \times 0.15R` along the spikes (Coupon et al. 2018).
Euclid masks the ghosts of the NISP photometer, offset from stars brighter than about 10 mag, with radii of 20 to 40 pixels (`Euclid Collaboration 2026 <https://ui.adsabs.harvard.edu/abs/2026A%26A...707A.226E/abstract>`__).
The bright bins hold few stars per region, so their radii are noisy unless the region is large.
The star–galaxy cross-correlation also tests a mask after the fact, including a mismatch between the masks of the data and of the randoms (`Euclid Collaboration 2026 <https://ui.adsabs.harvard.edu/abs/2026arXiv260905155E/abstract>`__).
