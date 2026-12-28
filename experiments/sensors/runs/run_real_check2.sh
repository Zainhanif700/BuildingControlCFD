#!/usr/bin/env bash
# Second run of the check on the REAL sensor dump, with the model st_real6 of run_real_check.sh (no training).
# Stations with a gap are left out ("drop") or rebuilt from the others ("ratio"); a window that counts as open (distance
# < 400 mm) gets the measured speed or 0.5 m/s. Times are UTC, as in the dump.
#   event_3dec: 14:20-15:10 (the window event), people 30, 45, 60
#   day_3dec, day_4dec: the lectures with closed windows
# Usage: bash runs/run_real_check2.sh <dump csv>        Result: ~/real_layout/real_check2/*.txt and *.png (ends with done.txt)
set -u
CSV="${1:?usage: bash run_real_check2.sh <dump csv>}"
[ -e "$CSV" ] || { echo "not found: $CSV"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
[ -d checkpoints/st_real6 ] || { echo "no model st_real6: run run_real_check.sh first"; exit 1; }
export SENSOR_NO_DOORS=1
OUT=~/real_check2
mkdir -p "$OUT"
python real_check.py --csv "$CSV" --tag st_real6 --t-from "2026-12-03 14:20" --t-to "2026-12-03 15:10" --people 30 45 60 \
    --out "$OUT/event_3dec.png" > "$OUT/event_3dec.txt" 2>&1
python real_check.py --csv "$CSV" --tag st_real6 --t-from "2026-12-03 07:00" --t-to "2026-12-03 17:30" \
    --out "$OUT/day_3dec.png" > "$OUT/day_3dec.txt" 2>&1
python real_check.py --csv "$CSV" --tag st_real6 --t-from "2026-12-04 06:30" --t-to "2026-12-04 18:00" \
    --out "$OUT/day_4dec.png" > "$OUT/day_4dec.txt" 2>&1
echo ALL_DONE > "$OUT/done.txt"
