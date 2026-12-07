#!/usr/bin/env bash
# The tests of the sensor chapter, repeated with the real station positions (stations.py of 6 Dec 2026).
# Settings as before: 5000 steps, 3 members, default settings, three random splits (seeds 1, 2, 3).
#   1. nine stations (8 wall stations + 1 virtual station in the seating area): run_seat_tests.sh, run_seat_more.sh
#   2. eight wall stations, for the comparison: st_chk_d1..d3 with the diagnosis (errors, warning test with margins)
#   3. the synthetic lecture for all test scenarios that fit the plan (model st_lecture_seat of step 1)
# All files go to ~/real_layout/ (HOME is changed for this script), so the old results in ~ stay as they are.
# Usage: bash runs/run_real_layout_ch9.sh <transition data dir> <scenario file> <direct data dir>
# Result: ~/real_layout/seat_summary.txt, seat_diag_summary.txt, seat_more_summary.txt, checks_d_summary.txt, lecture_all/
set -u
DATA="${1:?usage: bash run_real_layout_ch9.sh <transition data dir> <scenario file> <direct data dir>}"
SCEN="${2:?usage: bash run_real_layout_ch9.sh <transition data dir> <scenario file> <direct data dir>}"
DIRECT="${3:?usage: bash run_real_layout_ch9.sh <transition data dir> <scenario file> <direct data dir>}"
for p in "$DATA" "$SCEN" "$DIRECT"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout"
cd "$HERE" || exit 1

# 1. nine stations
bash runs/run_seat_tests.sh "$DATA" "$SCEN"
bash runs/run_seat_more.sh "$DATA" "$SCEN" "$DIRECT"

# 2. eight wall stations on the same three splits
for s in 1 2 3; do
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 5000 --members 3 \
        --log-every 5000 --noise 10 --split-seed $s --tag st_chk_d$s > ~/st_chk_d$s.log 2>&1
    python diagnose_sensor.py --data-dir "$DATA" --transitions --scenarios "$SCEN" --tag st_chk_d$s --split-seed $s \
        > ~/diag_st_chk_d$s.txt 2>&1
done
{
for s in 1 2 3; do echo "st_chk_d$s: $(grep '^test:' ~/st_chk_d$s.log)"; done
echo "== events found / missed / false alarms, summed over the three splits"
for lim in 700 800; do
    for m in 0 50; do
        for s in 1 2 3; do grep -A 20 "^warning with a safety margin" ~/diag_st_chk_d$s.txt | grep -E "^ +$lim\.? +$m +"; done \
            | awk -v l=$lim -v m=$m '{r+=$3; f+=$4; x+=$5; a+=$6} END {printf "  limit %s ppm, margin %2d ppm: real %d, found %d, missed %d, false alarms %d\n", l, m, r, f, x, a}'
    done
done
echo ALL_DONE
} > ~/checks_d_summary.txt

# 3. synthetic lecture, all test scenarios that fit the plan (people-blind, direction-blind, margin 50)
SENSOR_SEAT=1 python lecture_demo.py --data-dir "$DIRECT" --scenarios "$SCEN" --tag st_lecture_seat --all-plan --smooth 7 \
    --out-dir ~/lecture_all --device cuda > ~/lecture_all.txt 2>&1
echo ALL_DONE >> ~/lecture_all.txt
