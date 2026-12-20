# Star catalogues from Gaia DR4 and the Legacy Surveys DR11

This folder turns a slim download of Gaia DR4 and the Legacy Surveys DR11 sweeps (south and north) into star catalogues in bins of Gaia G magnitude.
Each source carries its Gaia astrometry and photometry and the dereddened g, r, i, z, W1 and W2 magnitudes of its Legacy Surveys counterpart.
The catalogues serve to build stellar-contamination templates for galaxy samples of about 10 galaxies per arcmin², at any N_side.

The first pass splits in magnitude only, in ten bins of G, six of them below G = 16; the colour splits will be chosen from the colour distributions of these catalogues.
A separate all-sky catalogue of the stars brighter than G = 16 gives their positions at chosen epochs, for masking.

## Steps

| Script | Takes | Produces |
|---|---|---|
| `01_gaia_download.py` | Gaia archive TAP (ESA or AIP) | `$STARS_GAIA_DIR/hpx5_<pix>.fits`, one per HEALPix level-5 (N_side 32, NESTED) pixel, G < 21.5 |
| `02_ls_north_download.sh` | NERSC `dr11/north/sweep/{11.0,11.0-photo-z}` | `$STARS_LS_NORTH_DIR/<subfolder>/` |
| `03_match_sweeps.py` | Gaia files, sweeps of one region | `$STARS_OUT_DIR/matched/<region>/<sweep>_gaia.fits` and `_lspsf.fits` |
| `04_completeness.py` | matched files | `completeness/G95_NSIDE_0064.fits`, global curve, G − r fit |
| `05_bin_catalogues.py` | matched files, G95 map | `catalogues/stars_G<lo>_<hi>.fits` |
| `05b_colour_split.py` | G catalogues | `catalogues_colour/stars_G<lo>_<hi>_BPRP<lo>_<hi>.fits`: each G bin split in Gaia BP − RP, edges 0.7, 1.1 and 1.8 at G ≥ 14 and 1.1 below; sources without BP − RP in `_BPRPnan` |
| `06_make_templates.py` | catalogues, LS randoms (4 files per region) | `templates/<nside>/STARS_<bin>_NSIDE_<nside>.fits` (density, deg⁻²), counts, footprint fraction; N_side 1024, \|b\| > 20°, LMC masked (10° radius), no other mask |
| `07_subsample.py` | catalogues | `subsample/stars_sub_0.010.fits`: 1 per cent of the sources at \|b\| > 20°, all bins, with the column `GBIN` |
| `08_bright_stars.py` | Gaia files | `bright/gaia_dr4_bright_G16.0.fits`: every Gaia source with G < 16, all sky, with `RA_<NAME>`, `DEC_<NAME>` and `POS_ERR_<NAME>` at the epoch of the star positions of each catalogue to cross-match: LS DR11 2016.0, Euclid DR1 2024.75, Rubin DP2 `Object` 2025.9, DP2 `IsolatedStarStellarMotions` 2024.9 |
| `09_removal_catalogue.py` | Gaia files | `removal/G21.5_B20/gaia_dr4_nside008_<pix>.fits`: every Gaia source with G < 21.5 at \|b\| > 20°, one file per HEALPix N_side 8 pixel (NESTED, 53.7 deg²), positions at the same epochs as step 08, `STAR_SECURE`, and `index.fits` |

`common.py` holds the paths (environment variables `STARS_GAIA_DIR`, `STARS_LS_DIR`, `STARS_OUT_DIR`), the column lists and the magnitude bins (G < 10, 10–12, 12–13, 13–14, 14–15, 15–16, 16–18, 18–19, 19–20, 20–21.5) and the circles masked around the Magellanic Clouds.

Each Gaia pixel file is one `source_id` range, since `source_id` divided by 2³⁵ is the level-12 HEALPix index.
`01_gaia_download.py --check-schema` compares the requested columns with the archive before a full download.

The match moves the Gaia positions from J2017.5 to 2016.0 with the proper motions and takes the nearest sweep object within 1 arcsec; one sweep object goes to one Gaia source at most.

The completeness limit G95 is the faintest G at which at least 95 per cent of the Legacy Surveys point sources (TYPE = PSF, r < 22.5) have a Gaia counterpart, in a running 0.5 mag window, per N_side 64 pixel.
The G of a point source without Gaia counterpart is predicted from r and g − r with a cubic fitted on the matched stars.
Compact galaxies and quasars classified PSF lower the fraction at the faint end, so G95 is conservative.
A catalogue keeps the sources brighter than the G95 of their pixel.

The north (BASS/MzLS) photometry is used at Dec > 32.375° in the Galactic north and the south (DECam) photometry elsewhere, as in DESI.
The bright-star catalogue moves each Gaia position from J2017.5 to each epoch along its proper motion on the sphere; it agrees with `astropy` `apply_space_motion` to better than 0.1 µas when radial velocity and perspective acceleration are neglected.
Its position error adds the J2017.5 error and the proper-motion error times the elapsed time, in quadrature.
Sources without proper motion (two-parameter solutions, `HAS_PM` False) keep their J2017.5 position.
In the DR11 sweeps, the stars linked to Gaia DR3 (`REF_CAT` G3) are placed at J2016.0: on the stars with proper motion above 40 mas yr⁻¹ in 81 matched sweeps, we find 2016.000 ± 0.001 in the south and in the north.
Euclid MER and Rubin DP2 `Object` positions are at the observation time of each tile or coadd; the default epochs are the middle of the DR1 observations (2024-02-14 to 2025-05-21) and of the DP2 main period (2025-10-25 to 2026-01-06), and `common.propagate_sphere` moves the stars to the exact epoch of a tile.
Stars brighter than about G = 3 are missing from Gaia, and bright stars may be missing in the Galactic-plane files cut at 50 000 rows (`GAIA_CAPPED`).

The removal catalogue serves to remove stars from object catalogues by cross-match, with no completeness cut.
Gaia also holds compact galaxies and quasars, mostly at G > 18; `STAR_SECURE` (parallax or proper motion above 5σ) selects the sources that move, which galaxies and quasars do not.
A match near the border of a file pixel also needs the neighbouring files (`hp.get_all_neighbours(8, pix, nest=True)`).
On the stars linked to Gaia DR3 in the DR11 sweeps, the DR4 `source_id` equals the DR3 one for 97 per cent of the stars, at all magnitudes; the others need the archive table `gaiadr4.dr3_neighbourhood`.

We chose the colour bins from the distributions of the 1 per cent subsample at |b| > 20°.
At every G, the stars form a blue peak at BP − RP ≈ 0.9 (F–G turn-off stars of the thick disc and halo) and a red tail of M dwarfs that grows with G and holds about half the stars at G > 19.
The bins are BP − RP < 0.7 (white dwarfs, horizontal branch), 0.7–1.1 (turn-off), 1.1–1.8 (K dwarfs) and > 1.8 (M dwarfs); at G < 14 they hold too few stars, and we use two bins, below and above 1.1.
We use BP − RP rather than the Legacy Surveys colours, since it exists for every star and the Legacy Surveys images saturate at G < 12.
In the faint blue bin (G ≥ 20, BP − RP < 0.7), quasars pass `IS_STAR` on their morphology; the bin keeps only the sources with parallax or proper motion above 3σ.

## Star selection and extragalactic contamination

The templates count the sources flagged `IS_STAR` (`05_bin_catalogues.py`), and the catalogues keep every source, so that other cuts can be made later.
A source is flagged `IS_STAR` if its parallax or its total proper motion is above 3σ (`PLX_SNR > 3` or `PM_SNR > 3`), or else if its Legacy Surveys DR11 counterpart has `TYPE` = PSF.
The first test is the clean one, since galaxies and quasars do not move; about 1 per cent of non-moving sources pass it by chance at 3σ.
The second test also admits quasars and compact galaxies, which are point sources in the Legacy Surveys images.
The colour maps add one cut: in the faint blue bin (G ≥ 20, BP − RP < 0.7), they keep only the sources that move (`common.FAINT_BLUE`, `05b_colour_split.py`); the G maps keep them.
Gaia's own classification, `classprob_dsc_combmod_star`, is kept in the catalogues and not used in the selection.

We measured the outcome of the selection per G bin on the 1 per cent subsample at |b| > 20° (`07_subsample.py`, 1.96 million sources), see the table below.

| G bin | `IS_STAR` | moving | point source only | point source only, BP − RP < 0.7 | `classprob_dsc_combmod_star` < 0.5 among `IS_STAR` | `classprob_dsc_combmod_star` < 0.5 among point source only |
|---|---|---|---|---|---|---|
| < 10 | 0.997 | 0.918 | 0.079 | 0.019 | 0.001 | 0.000 |
| 10–12 | 0.998 | 0.933 | 0.065 | 0.012 | 0.001 | 0.000 |
| 12–13 | 0.998 | 0.933 | 0.066 | 0.007 | 0.000 | 0.000 |
| 13–14 | 0.997 | 0.932 | 0.065 | 0.004 | 0.000 | 0.000 |
| 14–15 | 0.998 | 0.942 | 0.056 | 0.001 | 0.000 | 0.000 |
| 15–16 | 0.999 | 0.962 | 0.037 | 0.000 | 0.000 | 0.001 |
| 16–18 | 0.999 | 0.990 | 0.009 | 0.000 | 0.001 | 0.070 |
| 18–19 | 0.998 | 0.994 | 0.004 | 0.002 | 0.004 | 0.805 |
| 19–20 | 0.993 | 0.982 | 0.011 | 0.005 | 0.010 | 0.771 |
| 20–21.5 | 0.939 | 0.868 | 0.071 | 0.031 | 0.017 | 0.197 |

The first five columns after the G bin are fractions of all the sources of the bin; the last two are fractions of the `IS_STAR` and of the point-source-only sources.
"Moving" is `PLX_SNR > 3` or `PM_SNR > 3`; "point source only" is `IS_STAR` without moving.
`classprob_dsc_combmod_star` is defined for 94.9 per cent of the sources.

At G < 16, the point-source-only sources, 4 to 8 per cent of a bin, are stars: Gaia classifies none of them otherwise.
At G = 16–20, the sources that move make up 98 to 99 per cent of a bin; among the point-source-only sources, Gaia classifies 77 to 81 per cent as non-stars at G = 18–20, but these hold only 0.4 to 1.1 per cent of a bin.
At G = 20–21.5, 7.1 per cent of the sources pass on morphology alone, and 3.1 per cent are blue and do not move, which is the locus of quasars; the colour maps drop the latter, and their sum is 98.3 per cent of the G map.
The extragalactic contamination is thus below 1 per cent in the G maps brighter than G = 20 and of a few per cent in the G = 20–21.5 map.

Three cuts would remove more of it, at the cost of rerunning steps 05, 05b and 06.
Counting only the sources that move at G > 18 is the cleanest, and loses the distant halo stars whose motion is below 3σ.
Requiring `classprob_dsc_combmod_star` ≥ 0.5 needs a rule for the 5.1 per cent of sources without it.
Removing the sources listed in the Gaia DR4 quasar and galaxy candidate tables needs one more download from the archive.

## Running on a cluster

`cc_env.sh.example` lists the environment variables; copy it to `cc_env.sh` (git-ignored) and set the paths of the site.
`job.sh` sources `cc_env.sh` before each step.

```bash
cp scripts/stars_gaia_dr4/cc_env.sh.example scripts/stars_gaia_dr4/cc_env.sh   # then edit the paths
source scripts/stars_gaia_dr4/cc_env.sh
python scripts/stars_gaia_dr4/01_gaia_download.py --check-schema   # login node: the workers have no internet
python scripts/stars_gaia_dr4/01_gaia_download.py                  # resumes; --pix FIRST STOP for a range
bash scripts/stars_gaia_dr4/02_ls_north_download.sh
sbatch -a 0-31 -t 12:00:00 -c 1 --mem 16G -J stars_match scripts/stars_gaia_dr4/job.sh 03_match_sweeps.py --region south
sbatch -a 0-15 -t 12:00:00 -c 1 --mem 16G -J stars_match scripts/stars_gaia_dr4/job.sh 03_match_sweeps.py --region north
sbatch -t 12:00:00 -c 1 --mem 32G -J stars_compl scripts/stars_gaia_dr4/job.sh 04_completeness.py
sbatch -t 12:00:00 -c 1 --mem 32G -J stars_bins  scripts/stars_gaia_dr4/job.sh 05_bin_catalogues.py
sbatch -t 12:00:00 -c 1 --mem 32G -J stars_tmpl  scripts/stars_gaia_dr4/job.sh 06_make_templates.py
sbatch -t 12:00:00 -c 1 --mem 16G -J stars_colour scripts/stars_gaia_dr4/job.sh 05b_colour_split.py
sbatch -t 12:00:00 -c 1 --mem 32G -J stars_tmplc  scripts/stars_gaia_dr4/job.sh 06_make_templates.py --catalogues catalogues_colour
sbatch -t 12:00:00 -c 1 --mem 16G -J stars_sub   scripts/stars_gaia_dr4/job.sh 07_subsample.py
sbatch -t 12:00:00 -c 1 --mem 48G -J stars_bright scripts/stars_gaia_dr4/job.sh 08_bright_stars.py
sbatch -t 12:00:00 -c 1 --mem 8G  -J stars_removal scripts/stars_gaia_dr4/job.sh 09_removal_catalogue.py
```

The matching needs 16 GB per task at high latitude, and up to 36 GB for the sweeps of the Large Magellanic Cloud (RA 75–80°, Dec < −65°); rerun failed sweeps with `--sweeps <names>` and `--mem 96G`.
Steps 04, 05 and 06 reach the memory they are given, 32 GB is enough.

## Disc space

We measured the sizes of the run at CC-IN2P3 (December 2026).

| Item | Size |
|---|---|
| Gaia DR4, 26 columns, G < 21.5, all sky (4.8 × 10⁸ rows) | 60–100 GB |
| DR11 north sweeps and photo-z files | 0.4–0.8 TB |
| Matched files (`matched/`), 1 600 south and 526 north sweeps | 183 GB |
| Binned catalogues (`catalogues/`), 2.25 × 10⁸ sources, 306 bytes per source | 69 GB |
| Templates at N_side 1024 (`templates/1024/`), 11 maps | 0.5 GB |

The global G95 is 20.40; per N_side 64 pixel, the median is 20.80 and the 5th percentile 18.10.
At |b| > 20°, the footprint covers 26 306 deg² and holds 1.9 × 10⁸ sources below G95.

On three south sweeps (75 deg² at b ≈ −60°), with the Gaia DR3 values of the sweeps standing in for DR4, we find 2 130 sources per deg² below G95 and G95 = 20.5.

## Remaining steps

1. Release the new templates on Zenodo, as version 1.5.0 of [doi:10.5281/zenodo.24600374](https://doi.org/10.5281/zenodo.24600374): copy `templates/1024/` (density maps and footprint fraction, with `catalogues_colour/`) to `~/data/stars_gaia_dr4/templates/1024/`, run `python scripts/zenodo/make_package.py`, which writes the folder `Gaia_DR4/` in place of the Gaia DR2 star counts, and upload the package as a new version of the record.
