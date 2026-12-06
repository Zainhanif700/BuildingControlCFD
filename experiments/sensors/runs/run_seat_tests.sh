#!/usr/bin/env bash
# Sensor model with the 8 wall stations PLUS the CO2 sensor in the middle of the seating area (virtual sensor "1"),
# on the three random splits (default settings, 5000 steps, 3 members, about 4-5 min per run), then the diagnosis
# (strict error, error in the definition of the paper, seating-area error in ppm, warning test) for each split.
# Same setup as st_chk_d1..d3 (8 stations only), so the two can be compared directly.
# Usage: bash run_seat_tests.sh <data dir> <scenario file>
# Result: ~/seat_summary.txt (test errors), ~/diag_st_seat_d<split>.txt, ~/seat_diag_summary.txt (warning counts)
set -u
DATA="${1:?usage: bash run_seat_tests.sh <data dir> <scenario file>}"
SCEN="${2:?usage: bash run_seat_tests.sh <data dir> <scenario file>}"
cd "$(dirname "$0")/.." || exit 1
for s in 1 2 3; do
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 5000 --members 3 \
        --log-every 5000 --noise 10 --virtual 1 --split-seed $s --tag st_seat_d$s > ~/st_seat_d$s.log 2>&1
done
for s in 1 2 3; do
    python diagnose_sensor.py --data-dir "$DATA" --transitions --scenarios "$SCEN" --tag st_seat_d$s --split-seed $s \
        > ~/diag_st_seat_d$s.txt 2>&1
done
{ for s in 1 2 3; do echo "st_seat_d$s: $(grep '^test:' ~/st_seat_d$s.log)"; done; echo ALL_DONE; } > ~/seat_summary.txt
{
echo "== events found / missed / false alarms, summed over the three splits"
for lim in 700 800; do
    for s in 1 2 3; do grep -A 6 "limit   real" ~/diag_st_seat_d$s.txt | grep -E "^ +$lim "; done \
        | awk -v l=$lim '{r+=$2; f+=$3; m+=$4; a+=$5} END {printf "  %s ppm: real %d, found %d, missed %d, false alarms %d\n", l, r, f, m, a}'
done
echo ALL_DONE
} > ~/seat_diag_summary.txt
