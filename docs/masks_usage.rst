Star masks in practice
======================

``sys_mapping.masks`` takes a list of stars with their magnitudes and returns a circle around each star.
The radius of a circle depends on the magnitude of the star, and on its colour if asked.
From the circles, the module flags every galaxy or random inside one, and gives the unmasked fraction of every HEALPix pixel.
The radius comes from a published relation or from the galaxy catalogue itself.
This page gives the steps to build and apply a mask.
:doc:`masks` gives the method, and the notebook :doc:`notebooks/10_using_star_masks` runs every step on small files.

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
     - stars, galaxies and randoms
   * - Gives
     - the mask
     - the radius per bin, the fitted relation and the mask
   * - Code
     - ``CircularMask.from_catalogue(ra, dec, G, REFERENCE_RELATIONS["legacypipe_medium"], mag_max=16)``
     - ``scripts/masks/fit_star_mask_radii.py`` or ``fit_star_mask_by_colour.py``
   * - Use it when
     - the catalogue comes from the pipeline of the relation, or for a first look
     - the catalogue has its own depth, deblender or selection

:data:`~sys_mapping.masks.REFERENCE_RELATIONS` holds five relations, listed on :doc:`masks`.
We recommend measuring the radii once per catalogue.
On the Legacy Surveys DR11 south galaxies with :math:`r < 23`, the measured radii are 8% larger than those of the MEDIUM bit, with the same slope.

Inputs
------

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - Input
     - Columns
     - Conditions
   * - Stars
     - RA, Dec (degrees), Gaia G, and BP − RP for the colour split
     - positions at the epoch of the galaxy catalogue, over the footprint padded by the largest radius
   * - Galaxies
     - RA, Dec, and an optional weight
     - the final selection
   * - Randoms
     - RA, Dec
     - the footprint and the cuts of the galaxies, at least as dense as the galaxies

The Gaia DR4 bright-star catalogue (``gaia_dr4_bright_G16.0.fits``) carries the positions at the epochs of Legacy Surveys DR11, Euclid DR1 and Rubin DP2 as ``RA_<EPOCH>`` and ``DEC_<EPOCH>``.
At :math:`G = 16` the radius is about 10 arcsec.
A proper motion of 100 mas yr⁻¹ over ten years shifts a star by a tenth of that.

A galaxy catalogue unmasked around the stars gives the full radius.
A catalogue already masked, for instance with MASKBITS, gives the contamination left beyond its mask.
Its randoms must carry the same mask.

The density of the randoms sets the noise of the profiles as much as that of the galaxies.
One Legacy Surveys random file holds 2 500 randoms per deg².
With it, the ring around the brightest stars reaches only 2.5–3σ per annulus.
Several random files, up to the galaxy density or more, remove this limit.

Legacy Surveys sweeps
---------------------

``scripts/masks/fit_star_mask_radii.py`` measures the radii, fits the relation and writes the mask for one region of sweeps:

.. code-block:: bash

   python scripts/masks/fit_star_mask_radii.py \
       --galaxies ~/data/legacysurvey/dr11/south/sweep/11.0/sweep-*.fits \
       --randoms ~/data/legacysurvey/dr11/south/randoms/randoms-south-1-0.fits \
       --out-dir ~/data/sys_mapping_masks/ls_dr11_south_test

It keeps the sweep objects with ``TYPE`` other than ``PSF`` or ``DUP``, dereddened :math:`r < 23` (``--r-mag-max``) and one observation or more in :math:`g`, :math:`r` and :math:`z`.
It applies no cut on ``MASKBITS``.
The randoms get the same cuts.
The region is the bounding box of the galaxies, or ``--box RA_MIN RA_MAX DEC_MIN DEC_MAX``.
On three sweeps (74 deg², 1.7 million galaxies, 184 000 randoms, 24 000 stars) it runs in 70 s on a laptop.

.. list-table::
   :header-rows: 1
   :widths: 27 20 53

   * - Option
     - Default
     - Change it when
   * - ``--mag-edges``
     - 4 8 9 … 16
     - a bin holds fewer than about 50 stars (widen it), or its brightest stars keep an excess after masking (narrow it)
   * - ``--r-max``
     - 1800 arcsec
     - a criterion flags a bin, its radius having reached the outer edge
   * - ``--methods``, ``--fit-method``
     - three criteria, ``threshold``
     - another criterion suits the analysis better
   * - ``--eps``, ``--eps-over``, ``--eps-under``, ``--nsigma``
     - 0.10, 0.05, 0.15, 3
     - the analysis tolerates a smaller or larger residual
   * - ``--fit-form``
     - ``loglinear``
     - the radii follow two slopes (``broken``) or no line (``nodes``)
   * - ``--r-floor``
     - 0
     - the faint stars need a minimum radius, e.g. the seeing
   * - ``--normalisation``
     - ``global``
     - the stars sit where the mean density differs from that of the region (``outer``)
   * - ``--nside``, ``--nside-sub``
     - 1024, 16384
     - the maps use another N_side; ``--nside-sub`` resolves the smallest radius (13 arcsec at 16384)
   * - ``--epoch``, ``--mag-col``
     - ``LSDR11``, ``phot_g_mean_mag``
     - the galaxies come from Euclid DR1 (``EUCLIDDR1``) or Rubin DP2 (``DP2``)

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Output
     - Content
   * - ``star_mask.fits``
     - ``RA``, ``DEC``, ``RADIUS_ARCSEC`` and ``MAG`` per circle, the relation in the header
   * - ``relation.json``
     - the fitted relation, for :meth:`RadiusRelation.from_dict <sys_mapping.masks.RadiusRelation.from_dict>`
   * - ``radii.csv``
     - per magnitude bin, the radius, its jackknife error and its flag under each criterion
   * - ``profiles.fits``
     - per bin, the annuli, :math:`DD`, :math:`DR`, :math:`\delta` and its error
   * - ``galaxies_veto.fits``, ``randoms_veto.fits``
     - ``RA``, ``DEC``, ``MASKBITS`` and ``STAR_MASK`` (True inside a circle) of the selected objects
   * - ``mask_fraction_NSIDE_1024.fits``
     - unmasked fraction of each pixel, RING, equatorial
   * - ``summary.json``
     - area, masked fractions of the galaxies and randoms, and those of the MEDIUM and BRIGHT bits
   * - ``fig_*.png``
     - the four checks below

Ready-made samples, stars split in colour
-----------------------------------------

``scripts/masks/fit_star_mask_by_colour.py`` reads a sample as two FITS tables, ``<id>_DATA.fits`` and ``<id>_RAND.fits``, with ``RA`` and ``DEC``.
It weights the galaxies by ``WEIGHT_SYS`` when present.
It works on the whole footprint of the randoms.
It splits the stars in the G and BP − RP classes of the star catalogues (see :ref:`masks-colour`).
Each star takes the radius of its cell in G and colour under ``threshold_significant``, zero where no annulus violates (``--mask-from bins``).
With ``--mask-from fit``, it takes the fitted relation of its class, with one slope shared by the classes (``--fit-classes shared-slope``) or one fit per class.
A cell with fewer than ``--min-src`` stars (100) takes the largest radius of the other classes in the same G bin.

.. code-block:: bash

   python scripts/masks/fit_star_mask_by_colour.py \
       --data  $TIER/samples/gal/LS11_RED_10.80_Mstar_11.75_0.20_z_0.30_N_1239630_DATA.fits \
       --randoms $TIER/samples/gal/LS11_RED_10.80_Mstar_11.75_0.20_z_0.30_N_1239630_RAND.fits \
       --stars gaia_dr4_bright_G16.0.fits --out-dir masks/LS11_RED_10.80_0.20_0.30

It writes ``star_mask.fits``, ``radii.csv``, ``profiles.fits`` and ``relation.json`` as above.
``data_veto.fits`` and ``randoms_veto.fits`` hold ``STAR_MASK``, row by row with the input tables.
``summary.json`` lists every cell with its radius.
``scripts/masks/compare_colour_masks.py --dirs RED=… BLUE=… ALL=…`` sets the cells of several samples side by side.

At CC-IN2P3, ``scripts/masks/job.sh`` runs a driver as a Slurm job.
It reads the paths from ``scripts/masks/cc_env.sh``, made from ``cc_env.sh.example``.
``--sample <id>`` expands to the data, randoms, stars and output directory of one sample:

.. code-block:: bash

   sbatch -t 12:00:00 -c 1 --mem 48G -J masks_red scripts/masks/job.sh fit_star_mask_by_colour.py \
       --sample LS11_RED_10.80_Mstar_11.75_0.20_z_0.30_N_1239630

The drivers load ``masks.py`` from its file when the package import fails, so an environment without jax runs them.

Applying the mask to a catalogue
--------------------------------

The veto files cover the objects the driver read.
For any other catalogue, read the mask and test the positions:

.. code-block:: python

   from astropy.table import Table
   from sys_mapping.masks import CircularMask

   mask = CircularMask.read("star_mask.fits")
   cat = Table.read("my_catalogue.fits")
   cat["STAR_MASK"] = mask.veto(cat["RA"], cat["DEC"])
   cat[~cat["STAR_MASK"]].write("my_catalogue_masked.fits")

The randoms get the same flag, so that the clustering estimators see one footprint.
For stars beyond the region of the fit, apply the relation to them:

.. code-block:: python

   import json
   from sys_mapping.masks import CircularMask, RadiusRelation

   rel = RadiusRelation.from_dict(json.load(open("relation.json")))
   mask = CircularMask.from_catalogue(stars["RA_LSDR11"], stars["DEC_LSDR11"],
                                      stars["phot_g_mean_mag"], rel, mag_max=16)

:meth:`CircularMask.union <sys_mapping.masks.CircularMask.union>` adds circles around other sources, such as large galaxies or clusters.
:meth:`CircularMask.healpix_fraction <sys_mapping.masks.CircularMask.healpix_fraction>` makes the map at any N_side.
:meth:`CircularMask.to_mangle <sys_mapping.masks.CircularMask.to_mangle>` writes a mangle polygon file for ``pymangle`` or the mangle binaries.
:meth:`~sys_mapping.masks.CircularMask.veto` processes the circles in chunks to bound the memory.

Checks
------

Four checks tell whether the mask is right:

#. ``fig_profiles.png``: each bin shows a dip or an excess near the star, then :math:`\delta = 0`, and the radii sit where it returns to zero.
   A flagged bin, or a profile that never returns to zero, calls for a larger ``--r-max`` or for galaxies unmasked around the stars.
#. ``fig_radius_mag.png``: the radii fall with magnitude, and the fit follows them.
   A bin far from the line usually holds few stars and needs widening.
#. ``fig_profiles_masked.png``: after masking, :math:`\delta` is zero outside the circles.
   An excess just outside the edge means the radius of the bin is too small for its brightest stars.
   Narrower bins or ``--r-floor`` remove it.
#. ``summary.json``: the masked fractions of the galaxies and the randoms are close.
   A smaller fraction of galaxies than of randoms means the mask removes more empty core than spurious ring.

On the DR11 south region, the mask removes 4.15% of the randoms and 4.13% of the galaxies, against 3.70% for the MEDIUM bit.
After masking, :math:`|\delta| < 0.05` beyond the second annulus outside the mask.

Area per magnitude
------------------

``fig_area.png`` and :meth:`~sys_mapping.masks.CircularMask.area_vs_mag_max` give the masked area as a function of the faintest masked star, counting overlaps once.
On the DR11 region, the stars with :math:`G < 12` mask 2.0 of 74 deg².
Those with :math:`12 \le G < 16` add 1.2 deg².
The default Gaia catalogue stops at :math:`G = 16`.
The profile of the 15–16 bin tells whether fainter stars need a mask.
