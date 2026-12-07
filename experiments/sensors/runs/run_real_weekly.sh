#!/usr/bin/env bash
# Weekly check of the sensor model on a new dump of the real sensors. No training: it uses the model st_real6 of
# run_real_check.sh. For every date you give, it runs real_check.py for 06:00-18:00 UTC of that day (UTC, as in the dump),
# with the offsets between the stations removed (quiet hours 02:00-05:00 UTC of the same day, so the dump has to contain them),
# doors 0,0 and the measured speeds, and writes one file per day. Then it prints the key lines of every day.
# Development days (3 and 4 Dec 2026) are not meant for this: use new days only, and do not change the code after looking.
# Usage: bash runs/run_real_weekly.sh <dump csv> <date> [<date> ...]      e.g.  bash runs/run_real_weekly.sh ~/sensor_dump.csv 2026-12-09 2026-12-10
# Result: ~/real_layout/weekly/<date>.txt, and a summary on the screen (also ~/real_layout/weekly/summary_<first date>.txt)
set -u
CSV="${1:?usage: bash run_real_weekly.sh <dump csv> <date> [<date> ...]}"
shift
[ $# -ge 1 ] || { echo "give at least one date, e.g. 2026-12-09"; exit 1; }
[ -e "$CSV" ] || { echo "not found: $CSV"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
[ -d checkpoints/st_real6 ] || { echo "no model st_real6: run run_real_check.sh first"; exit 1; }
export SENSOR_NO_DOORS=1
OUT=~/weekly
mkdir -p "$OUT"
SUM="$OUT/summary_$1.txt"
: > "$SUM"
for D in "$@"; do
    python real_check.py --csv "$CSV" --tag st_real6 --t-from "$D 06:00" --t-to "$D 18:00" --doors 0,0 --open-speed 0 \
        --calibrate-from "$D 02:00" --calibrate-to "$D 05:00" --out "$OUT/$D.png" > "$OUT/$D.txt" 2>&1
    {
        echo "=== $D"
        grep -v "NVML\|warnings.warn" "$OUT/$D.txt" | grep -E "calibration window|forecast times|with a window|error of the MEAN|^  drop|^  ratio|limit [0-9]+ ppm|persistence \(mean|trend \(now|model (drop|ratio)|best margin|margin +-?[0-9]+ ppm" 
    } >> "$SUM"
done
cat "$SUM"
echo ALL_DONE >> "$SUM"
