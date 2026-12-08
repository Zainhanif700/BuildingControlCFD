#!/usr/bin/env bash
# Leave-one-station-out on real days (real_loso.py): one real station is hidden, the model estimates it from the other five.
# For every date: 06:00-18:00 UTC, offsets between the stations removed with the quiet hours 02:00-05:00 UTC of the same day,
# one forecast per minute. Needs the model st_real6. Then the days are pooled.
# Usage: bash runs/run_real_loso.sh <dump csv> <date> [<date> ...]
# Result: ~/real_layout/loso/<date>.txt and .npz, and the table on the screen (also ~/real_layout/loso/summary.txt)
set -u
CSV="${1:?usage: bash run_real_loso.sh <dump csv> <date> [<date> ...]}"
shift
[ $# -ge 1 ] || { echo "give at least one date, e.g. 2026-12-04"; exit 1; }
[ -e "$CSV" ] || { echo "not found: $CSV"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
TAG="${TAG:-st_real6}"     # TAG=<model name> tests another model (default st_real6)
[ -d "checkpoints/$TAG" ] || { echo "no model $TAG in checkpoints/"; exit 1; }
export SENSOR_NO_DOORS=1
# DOORS8=1: the 8-station model (window AND door stations, model name via TAG); the doors are taken from the door stations
if [ "${DOORS8:-0}" = 1 ]; then unset SENSOR_NO_DOORS; XARGS="${XARGS:-} --auto-doors measured"; fi
OUT=~/loso
[ "$TAG" = st_real6 ] || OUT=~/loso_$TAG
# SUFFIX=_name puts the results into another folder, XARGS="..." adds options for real_loso.py (for example --auto-people ...)
OUT="$OUT${SUFFIX:-}"
mkdir -p "$OUT"
rm -f "$OUT"/*.npz
FILES=""
for D in "$@"; do
    python real_loso.py --csv "$CSV" --tag "$TAG" --t-from "$D 06:00" --t-to "$D 18:00" \
        --calibrate-from "$D 02:00" --calibrate-to "$D 05:00" --save "$OUT/$D.npz" ${XARGS:-} > "$OUT/$D.txt" 2>&1
    echo "=== $D"
    grep -E "^shift|hidden station|^saved|Error|error:" "$OUT/$D.txt" | grep -v "mean absolute"
    [ -f "$OUT/$D.npz" ] && FILES="$FILES $OUT/$D.npz"
done
echo
{ python real_loso.py --summary $FILES; } 2>&1 | tee "$OUT/summary.txt"
