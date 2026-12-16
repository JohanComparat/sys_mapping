#!/bin/bash
# Download the Legacy Surveys DR11 north sweeps and their photo-z files (kept on disc).
#
#   bash 02_ls_north_download.sh [subfolder ...]      # default: 11.0 11.0-photo-z
#
# Source: https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/north/sweep/<subfolder>/
# Destination: $STARS_LS_NORTH_DIR/<subfolder> (default /sps/lsst/datasets/desi/legacysurveys/dr11/north/sweep),
# the same layout as dr11/south. wget -c resumes partial files; complete ones are skipped.
# The subfolder names are checked against the NERSC listing before anything is downloaded.
set -euo pipefail
BASE="https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/north/sweep/"
DEST=${STARS_LS_NORTH_DIR:-/sps/lsst/datasets/desi/legacysurveys/dr11/north/sweep}
if [[ $# -eq 0 ]]; then set -- 11.0 11.0-photo-z; fi

listing=$(wget -q -O - "$BASE")
for sub in "$@"; do
    if ! grep -q "href=\"${sub}/\"" <<< "$listing"; then
        echo "no subfolder ${sub}/ in $BASE; available:" >&2
        grep -o 'href="[^"?/][^"]*/"' <<< "$listing" | sed 's/href=//' >&2
        exit 1
    fi
done

for sub in "$@"; do
    mkdir -p "$DEST/$sub"
    cd "$DEST/$sub"
    wget -q -O - "${BASE}${sub}/" | grep -o 'href="sweep-[^"]*\.fits"' | sed 's/href="//; s/"$//' | sort -u > files.txt
    echo "${sub}: $(wc -l < files.txt) files"
    while read -r f; do
        wget -q -c "${BASE}${sub}/${f}" || echo "failed: ${sub}/${f}" >&2
    done < files.txt
    du -sh "$DEST/$sub"
done
