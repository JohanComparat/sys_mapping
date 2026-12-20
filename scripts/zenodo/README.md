# Code of the template maps on Zenodo

This folder holds the code that made the template maps of [doi:10.5281/zenodo.24600373](https://doi.org/10.5281/zenodo.24600373) (`sys_mapping_templates_v1.5.0`; version 1.4.6 had Gaia DR2 star counts in place of the Gaia DR4 densities).
`make_package.py` takes the original maps under `~/data` and writes the record: one HEALPix map per file (RING, equatorial, float32), one figure per map and `MANIFEST.csv`.

```bash
python scripts/zenodo/make_package.py --out /path/to/package [--src ~/data] [--only SFD,Planck,HI,DIRBE,Gaia,Gaia_DR4,LS_DR10,LS_DR11]
```

Without `--out`, it writes to `~/data/zenodo/sys_mapping_templates_v1.5.0`.

## Origin of each folder of the record

| Folder of the record | Made by |
|---|---|
| `SFD/`, `Planck/`, `HI/`, `DIRBE/` | `make_package.py`, resampled from the original Galactic maps |
| `Gaia_DR4/`, star densities (N_side 1024) | [../stars_gaia_dr4/06_make_templates.py](../stars_gaia_dr4/06_make_templates.py), per G bin and per G × BP − RP bin, read from `$SRC/stars_gaia_dr4/templates/1024/` |
| `Gaia/`, summed fluxes (N_side 256) | `build_gaia_maps` in [../archive/build_systematic_maps.py](../archive/build_systematic_maps.py) |
| `LS_DR10/` | `build_ls10_maps` in [../archive/build_systematic_maps.py](../archive/build_systematic_maps.py) |
| `LS_DR11/`, all maps but `LS11_PSF_DENS` | `ls_dr11/05_final_footprint.py` |
| `LS_DR11/LS11_PSF_DENS` (N_side 64) | `ls_dr11/05b_extra_templates.py` |

`make_package.py` reads the Legacy Surveys maps, the summed Gaia fluxes and the Gaia DR4 densities from disc and rewrites them with the header convention of the record.

## Legacy Surveys DR11 maps

`ls_dr11/` holds the code that made the DR11 maps, copied from two repositories.
It runs from this folder with numpy, healpy, fitsio, pyyaml and matplotlib; the scripts import the two packages `ls11rmag` and `ls11samples` from the folder itself.

| File | Repository | Commit |
|---|---|---|
| `01_columns.py`, `02_randoms.py`, `04a_cut_masks.py`, `05_final_footprint.py`, `05b_extra_templates.py` | [ls11-rmagGAL](https://github.com/JohanComparat/ls11-rmagGAL), `scripts/` | `749d9ed` |
| `ls11rmag/` (`common`, `masks`, `table`, `cuts`, `plotstyle`) | [ls11-rmagGAL](https://github.com/JohanComparat/ls11-rmagGAL), `ls11rmag/` | `749d9ed` |
| `cc/make_summary_bgsr21.py`, `config/bgsr21_sweeps.txt` | [ls11-rmagGAL](https://github.com/JohanComparat/ls11-rmagGAL) | `749d9ed` |
| `ls11samples/` (`maps`, `photometry`, `io`, `randoms`, `selection`, `bits`, `config`) | [make-sample-ls11](https://github.com/JohanComparat/make-sample-ls11), `ls11samples/` | `8132765` |
| `config/default.yaml`, `config/bgs_r21_dr10bits.yaml` | [make-sample-ls11](https://github.com/JohanComparat/make-sample-ls11), `config/` | `8132765` |

The files are unchanged, except one line of `ls11rmag/common.py`: the configuration of make-sample-ls11 is read from `config/` in this folder.

### Input data

| Input | Default path | Origin |
|---|---|---|
| DR11 south randoms | `$LS11_DIR/south/randoms/randoms-south-1-0.fits` | Legacy Surveys DR11 |
| Gaia DR2 star counts, 14 < G < 17 | `$LS11_GAIA_MAPS/<nside>/GAIA_nstar_faint_NSIDE_<nside>.fits` | `../archive/build_systematic_maps.py --source gaia` |
| Summary table of the `bgsr21` objects | `$LS11_DIR/south/bgsr21/summary/LS11_bgsr21_summary.fits` | `cc/make_summary_bgsr21.py`, from the DR11 sweeps, their photo-z files and the per-sweep products of make-sample-ls11 |

`LS11_DIR` defaults to `~/data/legacysurvey/dr11`, `LS11_GAIA_MAPS` to `~/data/legacysurvey/dr10/systematics`.
The outputs go to `$LS11_RUN`, by default `$LS11_DIR/south/bgsr21s`.
The summary table is needed for `LS11_PSF_DENS` only; the other maps need the randoms and the Gaia maps.
The per-sweep products that `cc/make_summary_bgsr21.py` reads (selection, stellar masses) are not made here.

### Steps

```bash
cd scripts/zenodo/ls_dr11
python 02_randoms.py              # randoms of the footprint
python 01_columns.py              # column store of the summary table
python 04a_cut_masks.py           # object cuts
python 05_final_footprint.py      # final footprint, LS_DR11 maps
python 05b_extra_templates.py     # LS11_PSF_DENS
```

1. `02_randoms.py` keeps the randoms inside the 1600 sweep boxes of `config/bgsr21_sweeps.txt` that pass the `bgsr21` footprint (NOBS ≥ 1 and positive GALDEPTH in g, r and z, `MASKBITS` 0, 1, 11, 12, 13, E(B−V) < 0.1, DESI south) and the region cuts of `cc/make_summary_bgsr21.py` (Dec ≥ −85°, |b| ≥ 20°, E(B−V) ≤ 0.15).
   It writes `LS11_bgsr21s_RAND.fits`.
2. `01_columns.py` writes each column of the summary table to one `.npy` file and adds the dereddened magnitudes and the N_side 256 pixel of each object.
3. `04a_cut_masks.py` adds the object cuts of `ls11rmag/cuts.py`, from which `05_final_footprint.py` sets the selection flag `SEL_FINAL`.
4. `05_final_footprint.py` applies the masks of `ls11rmag/masks.py` (10° around the Large Magellanic Cloud, 5° around the Small Magellanic Cloud, more than 3000 Gaia stars per deg²) to the randoms and to the objects, and averages each quantity over the remaining randoms in each pixel, with `MapAccumulator` of `ls11samples/maps.py`.
   The footprint fraction is the number of randoms in a pixel over the number expected at the density of the random file (2500 deg⁻²).
   The maps are written under `$LS11_RUN/final/`, which `make_package.py` reads.
5. `05b_extra_templates.py` counts the point sources (`TYPE = PSF`) with 20 < r ≤ 21 in each N_side 64 pixel of the final footprint and divides by the area given by the randoms.
   It also writes a figure under `ls_dr11/reports/`, which git ignores.

The depths are 5σ AB magnitudes, converted from the inverse variances of the randoms by `depth_mag` of `ls11samples/photometry.py`.
The quantities and resolutions are set in the `maps` section of `config/default.yaml`: `GALDEPTH`, `PSFSIZE` and `NOBS` in g, r, i and z, `PSFDEPTH_W1` and `EBV`, at N_side 32, 64, 128 and 256.
The record holds the N_side 256 maps.
