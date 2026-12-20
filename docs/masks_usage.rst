Star masks in practice
======================

This page says how to build a star mask for a galaxy catalogue and apply it; the method behind each step is on :doc:`masks`, and the notebook :doc:`notebooks/07_using_star_masks` runs every step on small files.
``sys_mapping.masks`` takes a list of stars with their magnitudes, and returns a circle around each star whose radius depends on the magnitude.
From these circles it gives a flag for every galaxy or random inside a circle, and the unmasked fraction of every HEALPix pixel.
The radius comes either from a published relation or from the galaxy catalogue itself.

Two ways to set the radius
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Published relation
     - Measured on the catalogue
   * - Needs
     - stars
     - stars, galaxies not yet masked around them, and randoms
   * - Gives
     - the mask
     - the radius per bin of magnitude, the fitted relation and the mask
   * - Code
     - ``CircularMask.from_catalogue(ra, dec, G, REFERENCE_RELATIONS["legacypipe_medium"], mag_max=16)``
     - ``scripts/masks/fit_star_mask_radii.py``, or the functions of steps 2–3 of the notebook
   * - Use it when
     - the catalogue comes from the same pipeline as the relation, or for a first look
     - the catalogue has its own depth, deblender or selection, as most do

:data:`~sys_mapping.masks.REFERENCE_RELATIONS` holds five relations: Legacy Surveys MEDIUM and BRIGHT, HSC, eBOSS and DESI LRG; their references are on :doc:`masks`.
We recommend measuring the radii once per catalogue: on the Legacy Surveys DR11 south galaxies with :math:`r < 23`, the measured radii are 8 per cent larger than those of the MEDIUM bit, with the same slope.

What you need
-------------

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Input
     - Columns
     - Conditions
   * - Stars
     - RA, Dec (degrees), a magnitude (Gaia G)
     - positions at the epoch of the galaxy catalogue; the region padded by the largest radius, so that stars just outside still mask the edge
   * - Galaxies
     - RA, Dec
     - the final selection, but **not** masked around the stars, or the profiles are flat by construction
   * - Randoms
     - RA, Dec
     - the same footprint and the same cuts as the galaxies; at least as dense as the galaxies (see below)

The Gaia DR4 bright-star catalogue (``~/data/GAIA/DR4/gaia_dr4_bright_G16.0.fits``) carries the positions at the epochs of Legacy Surveys DR11, Euclid DR1 and Rubin DP2 as ``RA_<EPOCH>`` and ``DEC_<EPOCH>``.
At G = 16 the radius is about 10 arcsec, so a proper motion of 100 mas yr⁻¹ over ten years already shifts a star by a tenth of its circle.

The density of the randoms sets the noise of the profiles as much as that of the galaxies.
With 2 500 randoms per deg² (one Legacy Surveys random file), the ring around the brightest stars is detected at only 2.5–3σ per annulus; use several random files, up to the galaxy density or more.

Running the driver on the Legacy Surveys sweeps
-----------------------------------------------

``scripts/masks/fit_star_mask_radii.py`` measures the radii, fits the relation and writes the mask for one region of sweeps:

.. code-block:: bash

   python scripts/masks/fit_star_mask_radii.py \
       --galaxies ~/data/legacysurvey/dr11/south/sweep/11.0/sweep-*.fits \
       --randoms ~/data/legacysurvey/dr11/south/randoms/randoms-south-1-0.fits \
       --out-dir ~/data/sys_mapping_masks/ls_dr11_south_test

It selects the sweep objects with ``TYPE`` not ``PSF`` or ``DUP``, dereddened :math:`r < 23` (``--r-mag-max``) and at least one observation in each of :math:`g`, :math:`r` and :math:`z`, with no cut on ``MASKBITS``; the randoms get the same cuts.
The region is the bounding box of the galaxies, or ``--box RA_MIN RA_MAX DEC_MIN DEC_MAX``.
On three sweeps (74 deg², 1.7 million galaxies, 184 000 randoms, 24 000 stars) it runs in 70 s on a laptop.
For a catalogue that is not a set of sweeps, call the functions of :mod:`sys_mapping.masks` directly, as the notebook does.

The options worth changing are:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Option
     - Default
     - Change it when
   * - ``--mag-edges``
     - 4 8 9 … 16
     - a bin holds fewer than about 50 stars (widen it), or the brightest stars of a bin keep an excess after masking (narrow it)
   * - ``--r-max``
     - 1800 arcsec
     - a criterion flags a bin: its radius reached the outer edge
   * - ``--methods``, ``--fit-method``
     - all three; ``threshold``
     - you prefer another criterion for the mask; :doc:`masks` compares them
   * - ``--eps``, ``--eps-over``, ``--eps-under``, ``--nsigma``
     - 0.10; 0.05, 0.15; 3
     - the clustering analysis tolerates a smaller or larger residual
   * - ``--fit-form``
     - ``loglinear``
     - the radii do not follow a straight line in :math:`\log R` (``broken``, ``nodes``)
   * - ``--r-floor``
     - 0
     - the faint stars need a minimum radius, e.g. the seeing
   * - ``--normalisation``
     - ``global``
     - the stars sit where the mean density differs from the region's (``outer``)
   * - ``--nside``, ``--nside-sub``
     - 1024, 16384
     - your maps use another N_side; ``--nside-sub`` must resolve the smallest radius (13 arcsec at 16384)
   * - ``--epoch``, ``--mag-col``
     - ``LSDR11``, ``phot_g_mean_mag``
     - the galaxies come from Euclid DR1 (``EUCLIDDR1``) or Rubin DP2 (``DP2``)

What it writes
--------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - File
     - Content
   * - ``star_mask.fits``
     - one row per circle: ``RA``, ``DEC``, ``RADIUS_ARCSEC``, ``MAG``; the relation in the header; read it with :meth:`CircularMask.read <sys_mapping.masks.CircularMask.read>`
   * - ``relation.json``
     - the fitted relation, for :meth:`RadiusRelation.from_dict <sys_mapping.masks.RadiusRelation.from_dict>`
   * - ``radii.csv``
     - one row per magnitude bin: the radius, its jackknife error and its flag under each criterion
   * - ``profiles.fits``
     - one extension per bin: the annuli, :math:`DD`, :math:`DR`, :math:`\delta` and its error
   * - ``galaxies_veto.fits``, ``randoms_veto.fits``
     - ``RA``, ``DEC``, ``MASKBITS`` and ``STAR_MASK`` (True inside a circle) of the selected objects
   * - ``mask_fraction_NSIDE_1024.fits``
     - unmasked fraction of each pixel, RING, equatorial
   * - ``summary.json``
     - area of the region, masked fractions of the galaxies and randoms, and those of the Legacy Surveys MEDIUM and BRIGHT bits
   * - ``fig_profiles.png``, ``fig_radius_mag.png``, ``fig_area.png``, ``fig_profiles_masked.png``
     - the checks below

Applying the mask to your catalogue
-----------------------------------

The veto files cover only the objects the driver selected.
To mask any other catalogue, or the full one, read the mask and test the positions:

.. code-block:: python

   from astropy.table import Table
   from sys_mapping.masks import CircularMask

   mask = CircularMask.read("star_mask.fits")
   cat = Table.read("my_catalogue.fits")
   cat["STAR_MASK"] = mask.veto(cat["RA"], cat["DEC"])
   cat[~cat["STAR_MASK"]].write("my_catalogue_masked.fits")

The randoms get the same flag, so that the clustering estimators see the same footprint.
For a star catalogue that extends beyond the region of the fit, apply the relation to it:

.. code-block:: python

   import json
   from sys_mapping.masks import CircularMask, RadiusRelation

   rel = RadiusRelation.from_dict(json.load(open("relation.json")))
   mask = CircularMask.from_catalogue(stars["RA_LSDR11"], stars["DEC_LSDR11"],
                                      stars["phot_g_mean_mag"], rel, mag_max=16)

:meth:`CircularMask.union <sys_mapping.masks.CircularMask.union>` adds circles around other sources (large galaxies, clusters), and :meth:`CircularMask.healpix_fraction <sys_mapping.masks.CircularMask.healpix_fraction>` makes the map for any N_side; :meth:`~sys_mapping.masks.CircularMask.veto` processes the circles in chunks to bound the memory.

Checking the result
-------------------

Four checks tell whether the mask is right, each in one of the figures:

#. ``fig_profiles.png``: every bin shows a dip or an excess near the star, then :math:`\delta = 0`, and the three radii sit where it returns to zero.
   A flagged bin, a radius at the outer edge, or a profile that never returns to zero means ``--r-max`` is too small or the galaxies were already masked.
#. ``fig_radius_mag.png``: the radii fall with magnitude, and the fit follows them.
   A bin far from the line usually holds few stars; widen it or rely on the jackknife errors.
#. ``fig_profiles_masked.png``: after masking, :math:`\delta` is zero outside the circles.
   An excess just outside the edge means the radius of the bin is too small for its brightest stars: narrow the bin, or set ``--r-floor``.
#. ``summary.json``: the masked fractions of the galaxies and the randoms are close.
   A smaller fraction of galaxies than of randoms means the mask removes more empty core than spurious ring.

On the DR11 south test region, the mask removes 4.15 per cent of the randoms and 4.13 per cent of the galaxies, against 3.70 per cent for the Legacy Surveys MEDIUM bit, and the profiles after masking are within :math:`|\delta| < 0.05` beyond the second annulus outside the mask; :doc:`masks` shows the figures.

How much area each magnitude costs
----------------------------------

``fig_area.png`` and :meth:`~sys_mapping.masks.CircularMask.area_vs_mag_max` give the masked area as a function of the faintest masked star, counting overlaps once.
On the DR11 test region, the stars with :math:`G < 12` mask 2.0 deg² of 74 deg², and those with :math:`12 \le G < 16` add 1.2 deg².
Stars fainter than :math:`G = 16` are not in the default Gaia catalogue; whether they need masking is read off the profile of the 15–16 bin.
