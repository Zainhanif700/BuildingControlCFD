#!/usr/bin/env bash
# Correction learned from real days (real_correct.py). For every date it runs real_check.py (06:00-18:00 UTC, offsets between the
# stations removed with the quiet hours 02:00-05:00 UTC of the same day, doors 0,0, measured speeds) with --save-rows, then
# real_correct.py fits the correction on all days but one and scores the day that was left out. Needs the model st_real6.
# Days without enough data are skipped (the line of the calibration shows if the quiet hours of a day are missing).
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
[ -d checkpoints/st_real6 ] || { echo "no model st_real6: run run_real_check.sh first"; exit 1; }
export SENSOR_NO_DOORS=1
OUT=~/correct
mkdir -p "$OUT"
rm -f "$OUT"/*.npz
FILES=""
for D in "$@"; do
    python real_check.py --csv "$CSV" --tag st_real6 --t-from "$D 06:00" --t-to "$D 18:00" --doors 0,0 --open-speed 0 \
        --calibrate-from "$D 02:00" --calibrate-to "$D 05:00" --save-rows "$OUT/$D.npz" --out "$OUT/$D.png" > "$OUT/$D.txt" 2>&1
    echo "=== $D"
    grep -E "calibration window|forecast times|^saved|no forecast" "$OUT/$D.txt"
    [ -f "$OUT/$D.npz" ] && FILES="$FILES $OUT/$D.npz"
done
echo
{ python real_correct.py $FILES; } 2>&1 | tee "$OUT/summary.txt"
