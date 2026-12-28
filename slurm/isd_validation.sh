#!/bin/bash
#SBATCH --job-name=sys_map_isd_val
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/%A_%a_isd_validation.out
#SBATCH --error=logs/%A_%a_isd_validation.err

# ── ISD validation: bin count at high resolution, and the w(theta) route ──
# One array task per (NSIDE, n_bins, surface density):
#   NSIDE   in 128 256
#   n_bins  in 10 20
#   N_GLASS in 120000 (the sparsest LS10 sample, log M* >= 11.5) and 3000000
# Each task runs the non-linear response grid with OLS, ISD-1 and ISD-3 on the
# LS10 DR10 templates, scores the weighted and the debiased w(theta) of ISD,
# and writes data/simulations/isd_validation/nside<N>_bins<B>_n<G>/.
#
# Submit:
#   sbatch slurm/isd_validation.sh
# One cell (task 5 = NSIDE 256, 10 bins, 3 000 000 galaxies):
#   sbatch --array=5 slurm/isd_validation.sh

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -d "$HOME/miniforge3/envs/sys_map" ]]; then
    _MAMBA_ROOT="$HOME/miniforge3"
elif [[ -d "$HOME/mamba/envs/sys_map" ]]; then
    _MAMBA_ROOT="$HOME/mamba"
else
    echo "ERROR: sys_map environment not found in $HOME/miniforge3 or $HOME/mamba" >&2; exit 1
fi
source "$_MAMBA_ROOT/etc/profile.d/mamba.sh" && mamba activate sys_map

mkdir -p logs

SYST_DIR=${SYST_DIR:-$HOME/data/legacysurvey/dr10/systematics}
ISD_N_MOCKS=${ISD_N_MOCKS:-100}

NSIDES=(128 256)
BINS=(10 20)
NGAL=(120000 3000000)
i=${SLURM_ARRAY_TASK_ID:-0}
NSIDE=${NSIDES[$(( i / 4 ))]}
NBINS=${BINS[$(( (i / 2) % 2 ))]}
NG=${NGAL[$(( i % 2 ))]}
OUT=data/simulations/isd_validation/nside${NSIDE}_bins${NBINS}_n${NG}

echo "task $i: NSIDE=$NSIDE n_bins=$NBINS n_glass=$NG -> $OUT"

python scripts/run_simulation_tests.py \
    --nside "$NSIDE" \
    --glass-only \
    --responses \
    --methods OLS ISD-1 ISD-3 \
    --n-glass "$NG" \
    --isd-n-mocks "$ISD_N_MOCKS" \
    --isd-kwargs "{\"isd_n_bins\": $NBINS}" \
    --syst-dir "$SYST_DIR" \
    --output-dir "$OUT" \
    "$@"
