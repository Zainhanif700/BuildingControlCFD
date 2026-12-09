#!/usr/bin/env bash
# The model at the position of Station-C1 on real data (real_c1_forecast.py): the six wall stations go in, the forecast at the C1
# position is compared with the C1 readings. Two time windows with C1 data (UTC): 8 Dec 13:00-17:30 and 9 Dec 06:00-17:00; the wall
# stations are shifted to each other with the hours 02:00-05:00 UTC of the same day (C1 is never calibrated). Models: st_real6g,
# st_real6q and st_real6pbsf (or the names you give after the csv). People 0, 20 and 45 are tried (the number is not measured).
# Usage: bash runs/run_c1_forecast.sh <export csv with station 9> [<model> ...]
# --auto: besides the fixed numbers, the number of people is also chosen from the past at every forecast time (from the wall stations only).
# Result: ~/real_layout/c1_forecast_auto_<model>.txt (also on the screen; the files c1_forecast_<model>.txt of the first run without --auto stay)
set -u
CSV="${1:?usage: bash run_c1_forecast.sh <export csv with station 9> [<model> ...]}"
shift
[ -e "$CSV" ] || { echo "not found: $CSV"; exit 1; }
MODELS="${*:-st_real6g st_real6q st_real6pbsf}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
for T in $MODELS; do
    [ -d "checkpoints/$T" ] || { echo "no model $T in checkpoints/"; continue; }
    OUT=~/c1_forecast_auto_$T.txt
    : > "$OUT"
    for W in "2026-12-08 13:00|2026-12-08 17:30|2026-12-08" "2026-12-09 06:00|2026-12-09 17:00|2026-12-09"; do
        F="${W%%|*}"; REST="${W#*|}"; TO="${REST%%|*}"; DAY="${REST#*|}"
        {
            echo "=== $T, $F - $TO UTC, wall stations shifted with $DAY 02:00-05:00"
            python real_c1_forecast.py --csv "$CSV" --tag "$T" --t-from "$F" --t-to "$TO" \
                --calibrate-from "$DAY 02:00" --calibrate-to "$DAY 05:00" --auto 2>&1 | grep -v -i warning
            echo
        } | tee -a "$OUT"
    done
done
echo "ALL_DONE $(date +%T)"
