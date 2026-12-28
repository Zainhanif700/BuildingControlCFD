#!/usr/bin/env bash
# Third run of the check on the REAL sensor dump, with the model st_real6 (no training). New: the offsets between the stations
# are removed (each station is shifted so that its median in the quiet hours 02:00-05:00 UTC of the same day equals the median
# of all stations), the baseline "persistence with trend" is printed next to persistence, and the warning test is added
# (the station mean passes 700 / 800 / 1000 ppm within 3 min: model, trend and persistence). Times are UTC, as in the dump.
# Usage: bash runs/run_real_check3.sh <dump csv>        Result: ~/real_layout/real_check3/*.txt and *.png (ends with done.txt)
set -u
CSV="${1:?usage: bash run_real_check3.sh <dump csv>}"
[ -e "$CSV" ] || { echo "not found: $CSV"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
[ -d checkpoints/st_real6 ] || { echo "no model st_real6: run run_real_check.sh first"; exit 1; }
export SENSOR_NO_DOORS=1
OUT=~/real_check3
mkdir -p "$OUT"
python real_check.py --csv "$CSV" --tag st_real6 --t-from "2026-12-03 14:20" --t-to "2026-12-03 15:10" --people 30 45 60 \
    --calibrate-from "2026-12-03 02:00" --calibrate-to "2026-12-03 05:00" --out "$OUT/event_3dec.png" > "$OUT/event_3dec.txt" 2>&1
python real_check.py --csv "$CSV" --tag st_real6 --t-from "2026-12-03 07:00" --t-to "2026-12-03 17:30" --doors 0,0 --open-speed 0 \
    --calibrate-from "2026-12-03 02:00" --calibrate-to "2026-12-03 05:00" --out "$OUT/day_3dec.png" > "$OUT/day_3dec.txt" 2>&1
python real_check.py --csv "$CSV" --tag st_real6 --t-from "2026-12-04 06:30" --t-to "2026-12-04 18:00" --doors 0,0 --open-speed 0 \
    --calibrate-from "2026-12-04 02:00" --calibrate-to "2026-12-04 05:00" --out "$OUT/day_4dec.png" > "$OUT/day_4dec.txt" 2>&1
echo ALL_DONE > "$OUT/done.txt"
