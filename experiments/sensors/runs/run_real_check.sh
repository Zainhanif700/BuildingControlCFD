#!/usr/bin/env bash
# First check of the sensor model on the REAL sensor dump (6 window stations, no door stations, room 1).
# 1. trains a model of the 6 window stations on the simulation data (direction-blind, transition data, 5000 steps, 3 members,
#    about 8 min on the lab GPU, estimate from the earlier runs)
# 2. real_check.py on three time windows of the dump (times are UTC, as in the dump):
#    a) the window event of 3 Dec 2026, 14:20-15:10 (distance readings of the stations fell while the CO2 dropped)
#    b) the whole day 3 Dec 07:00-17:30 and c) 4 Dec 06:30-18:00 (lectures with closed windows: no such case is in the training data)
# The dump is NOT in the repository. Usage: bash runs/run_real_check.sh <transition data dir> <scenario file> <dump csv>
# Result: ~/real_layout/real_check/*.txt and *.png (HOME is changed for this script)
set -u
DATA="${1:?usage: bash run_real_check.sh <transition data dir> <scenario file> <dump csv>}"
SCEN="${2:?usage: bash run_real_check.sh <transition data dir> <scenario file> <dump csv>}"
CSV="${3:?usage: bash run_real_check.sh <transition data dir> <scenario file> <dump csv>}"
for p in "$DATA" "$SCEN" "$CSV"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
OUT=~/real_check
mkdir -p "$OUT"
python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 5000 --members 3 \
    --log-every 5000 --noise 10 --direction-blind --tag st_real6 > ~/st_real6.log 2>&1
run() {   # name, from, to
    python real_check.py --csv "$CSV" --tag st_real6 --t-from "$2" --t-to "$3" --out "$OUT/$1.png" > "$OUT/$1.txt" 2>&1
}
run event_3dec   "2026-12-03 14:20" "2026-12-03 15:10"
run day_3dec     "2026-12-03 07:00" "2026-12-03 17:30"
run day_4dec     "2026-12-04 06:30" "2026-12-04 18:00"
echo ALL_DONE > "$OUT/done.txt"
