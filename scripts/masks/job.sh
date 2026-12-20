#!/bin/bash
# One driver run as a Slurm job:  sbatch [options] scripts/masks/job.sh <script> [args]
# The masks of one LS11 sample of the data vector, stars split in G and BP - RP:
#   sbatch -t 12:00:00 -c 1 --mem 48G -J masks_red scripts/masks/job.sh fit_star_mask_by_colour.py \
#       --sample LS11_RED_10.80_Mstar_11.75_0.20_z_0.30_N_1239630
# --sample <id> expands to --data/--randoms in $MASKS_TIER/samples/gal and --out-dir $MASKS_OUT_DIR/<id>.
#SBATCH -o logs/masks_%x_%j.log
set -euo pipefail
here=$(dirname "$0")
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    here=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -1)")
fi
if [[ -f "$here/cc_env.sh" ]]; then source "$here/cc_env.sh"; else source "${MASKS_REPO:?}/scripts/masks/cc_env.sh"; fi
eval "$MASKS_ACTIVATE"
cd "$MASKS_REPO/scripts/masks"
script=$1; shift
args=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == --sample ]]; then
        s=$2; shift 2
        args+=(--data "$MASKS_TIER/samples/gal/${s}_DATA.fits" --randoms "$MASKS_TIER/samples/gal/${s}_RAND.fits"
               --stars "$MASKS_STARS" --out-dir "$MASKS_OUT_DIR/$s")
    else
        args+=("$1"); shift
    fi
done
echo "$(date -Is) $(hostname) $script ${args[*]}"
python "$script" "${args[@]}"
echo "$(date -Is) done"
