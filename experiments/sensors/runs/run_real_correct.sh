#!/usr/bin/env bash
# Correction learned from real days (real_correct.py). For every date it runs real_check.py (06:00-18:00 UTC, offsets between the
# stations removed with the quiet hours 02:00-05:00 UTC of the same day, doors 0,0, measured speeds) with --save-rows, then
# real_correct.py fits the correction on all days but one and scores the day that was left out. Needs the model st_real6.
# Days without enough data are skipped (the line of the calibration shows if the quiet hours of a day are missing).
# AUTO=1 bash runs/run_real_correct.sh ...: people and doors are not fixed but chosen at every forecast time from the past
# (--auto of real_check.py); the fixed settings with 45, 20 and 0 people are run for comparison, and the table of
# real_correct.py is for the automatic setting. Result folder ~/real_layout/correct_auto.
# T_FROM=HH:MM and T_TO=HH:MM (UTC) change the time window of every day (default 06:00 and 18:00); T_TO=18:15 reaches 19:15 local time.
# Usage: bash runs/run_real_correct.sh <dump csv> <date> [<date> ...]
# Result: ~/real_layout/correct/<date>.npz and .txt, and the table on the screen (also ~/real_layout/correct/summary.txt)
set -u
CSV="${1:?usage: bash run_real_correct.sh <dump csv> <date> [<date> ...]}"
shift
[ $# -ge 2 ] || { echo "give at least two dates, e.g. 2026-12-03 2026-12-04"; exit 1; }
[ -e "$CSV" ] || { echo "not found: $CSV"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
TAG="${TAG:-st_real6}"     # TAG=<model name> tests another model (default st_real6)
[ -d "checkpoints/$TAG" ] || { echo "no model $TAG in checkpoints/"; exit 1; }
export SENSOR_NO_DOORS=1
# DOORS8=1: the 8-station model (window AND door stations, model name via TAG); the doors are taken from the door stations
DOORS="0,0"
if [ "${DOORS8:-0}" = 1 ]; then unset SENSOR_NO_DOORS; DOORS=measured; fi
OUT=~/correct
EXTRA=""
[ "$TAG" = st_real6 ] || OUT=~/correct_$TAG
if [ "${AUTO:-0}" = 1 ]; then OUT=~/correct_auto; [ "$TAG" = st_real6 ] || OUT=~/correct_auto_$TAG; EXTRA="--auto --save-which auto --people 45 20 0"; [ "$DOORS" = measured ] && EXTRA="$EXTRA --auto-doors measured"; fi
# SUFFIX=_name puts the results into another folder, XARGS="..." adds options for real_check.py (run_real_auto_grid.sh uses both)
OUT="$OUT${SUFFIX:-}"
EXTRA="$EXTRA ${XARGS:-}"
mkdir -p "$OUT"
rm -f "$OUT"/*.npz
FILES=""
for D in "$@"; do
    python real_check.py --csv "$CSV" --tag "$TAG" --t-from "$D ${T_FROM:-06:00}" --t-to "$D ${T_TO:-18:00}" --doors $DOORS --open-speed 0 \
        --calibrate-from "$D 02:00" --calibrate-to "$D 05:00" --save-rows "$OUT/$D.npz" $EXTRA --out "$OUT/$D.png" > "$OUT/$D.txt" 2>&1
    echo "=== $D"
    grep -E "calibration window|forecast times|^saved|no forecast|^auto:|^  drop" "$OUT/$D.txt"
    [ -f "$OUT/$D.npz" ] && FILES="$FILES $OUT/$D.npz"
done
echo
{ python real_correct.py $FILES; } 2>&1 | tee "$OUT/summary.txt"
