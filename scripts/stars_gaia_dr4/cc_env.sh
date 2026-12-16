# Environment of the star catalogues at CC-IN2P3:  source scripts/stars_gaia_dr4/cc_env.sh
# Reuses the python environment of make-sample-ls11 (numpy, fitsio, healpy, scipy, astropy, requests).
export STARS_SPS=${STARS_SPS:-/sps/lsst/users/$USER}
export STARS_REPO=${STARS_REPO:-$STARS_SPS/software/sys_mapping}
export STARS_GAIA_DIR=${STARS_GAIA_DIR:-/sps/lsst/datasets/gaia/dr4/slim}
export STARS_LS_DIR=${STARS_LS_DIR:-/sps/lsst/datasets/desi/legacysurveys/dr11}
export STARS_LS_NORTH_DIR=${STARS_LS_NORTH_DIR:-$STARS_LS_DIR/north/sweep}
export STARS_OUT_DIR=${STARS_OUT_DIR:-$STARS_SPS/stars_gaia_dr4}
export STARS_ACTIVATE=${STARS_ACTIVATE:-"source $HOME/miniforge3/bin/activate $STARS_SPS/envs/ls11"}
