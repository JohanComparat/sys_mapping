#!/bin/bash
# One step as a Slurm job:  sbatch [options] scripts/stars_gaia_dr4/job.sh <script> [args]
# For 03_match_sweeps.py in a job array, each task takes the slice
# [task * N / count, (task + 1) * N / count) of the sweeps of the region (N = 1601 south):
#   sbatch -a 0-31 -t 12:00:00 --mem 16G -J stars_match scripts/stars_gaia_dr4/job.sh 03_match_sweeps.py --region south
#SBATCH -o logs/stars_%x_%A_%a.log
set -euo pipefail
# Slurm runs a copy of this script from its spool directory: take the submitted path from scontrol.
here=$(dirname "$0")
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    here=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -1)")
fi
if [[ -f "$here/cc_env.sh" ]]; then source "$here/cc_env.sh"; else source "${STARS_REPO:?}/scripts/stars_gaia_dr4/cc_env.sh"; fi
eval "$STARS_ACTIVATE"
cd "$STARS_REPO/scripts/stars_gaia_dr4"
args=("${@:2}")
if [[ "$1" == 03_match_sweeps.py && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    region=$(printf '%s\n' "${args[@]}" | grep -A1 -x -- --region | tail -1)
    n=$(ls "$STARS_LS_DIR/$region/sweep/${STARS_LS_VERSION:-11.0}"/sweep-*.fits | wc -l)
    cnt=$SLURM_ARRAY_TASK_COUNT; i=$SLURM_ARRAY_TASK_ID
    args+=(--first $(( i * n / cnt )) --stop $(( (i + 1) * n / cnt )))
fi
echo "$(date -Is) $(hostname) $1 ${args[*]}"
python "$1" "${args[@]}"
echo "$(date -Is) done"
