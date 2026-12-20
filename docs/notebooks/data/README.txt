uchuu_z0p25_counts_nside64.npz
==============================

Counts of the central haloes (upid == -1) of the full-sky Uchuu lightcone
(Ishiyama et al. 2021, MNRAS 506, 4210) in the shell 0.21975 < z < 0.27482,
built from eight octant replications of the simulation box, in HEALPix pixels
(RING, equatorial) at NSIDE 64, above six minimum virial masses
log10(M_min / (Msun/h)) = 11.0, 11.5, ..., 13.5.

Arrays:
  counts   (6, 49152) int32   halo counts per pixel, one row per threshold
  logm     (6,)               the thresholds
  grid, ncum                  abundance n(>M_min) per deg2 on a fine grid of log10 M
  area_pix, nside, z_lo, z_hi
  b_eff    (6,)               halo bias of Comparat et al. (2017, MNRAS 469, 4157)
                              averaged over their mass function above M_min
  lm_fine, b_fine             the same on a fine grid
  sig2_m                      variance of the linear matter field in a disc of one
                              pixel, Limber projection over the shell
  provenance                  this description, in one string

The counts were measured by scripts/plot_pedagogy_bias_broadening.py
(function measure) and the theory computed by its function theory, with
colossus (Diemer 2018) in the Planck 2015 cosmology, so that the notebooks
need neither the lightcone (18 GB) nor colossus.
Used by docs/notebooks/02_halo_bias_and_contamination.ipynb and
docs/notebooks/12_correction_budget.ipynb; Figs. 2-4 of the sys_mapping
technical paper (Comparat, in prep., Sect. 3).
