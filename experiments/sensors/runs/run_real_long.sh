#!/usr/bin/env bash
# Longer training, to see whether the model gets better and more repeatable. The earlier models had 5000 steps and 3 members;
# the same settings with another random seed gave 28.29 and 31.41 ppm (hidden-station test), so the seed noise was larger than the
# differences between the settings. Here: 20000 steps, 5 members (the defaults of train_sensor.py), gain 10 %, offset 15 ppm
# (as st_real6a), two random seeds:
#   st_real6g     seed 0
#   st_real6g_s1  seed 1
# Training takes about 4 min for 5000 steps and 3 members (measured); 20000 steps and 5 members is about 27 min (estimate, 4 x 5/3 x 4).
# Each model is tested with the hidden-station test (run_real_loso.sh) and the station-mean test with automatic people and doors
# (run_real_correct.sh, AUTO=1) on the dates. Use the same dates as for the earlier models to compare (hidden-station: others + trend
# 29.32, st_real6a 28.29, st_real6a_s1 31.41 ppm on 20 Nov and 3-6 Dec).
# The days are development days; the new days of the weekly dump decide.
# Usage: bash runs/run_real_long.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]
# Result: ~/real_layout/loso_<model>/summary.txt and ~/real_layout/correct_auto_<model>/summary.txt
set -u
DATA="${1:?usage: bash run_real_long.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
SCEN="${2:?usage: bash run_real_long.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
CSV="${3:?usage: bash run_real_long.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
shift 3
for p in "$DATA" "$SCEN" "$CSV"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
[ $# -ge 2 ] || { echo "give at least two dates"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
for v in "st_real6g 0" "st_real6g_s1 1"; do
    read -r TAG SEED <<< "$v"
    echo "=== training $TAG (20000 steps, 5 members, seed $SEED) $(date +%T)"
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 20000 --members 5 --log-every 5000 \
        --noise 10 --direction-blind --gain-sd 0.10 --offset-sd 15 --seed "$SEED" --tag "$TAG" > ~/"$TAG".log 2>&1
    [ -f "checkpoints/$TAG/member4.pth" ] || { echo "training of $TAG failed, see ~/$TAG.log"; continue; }
    echo "=== leave-one-station-out, $TAG $(date +%T)"
    TAG="$TAG" bash "$HERE/runs/run_real_loso.sh" "$CSV" "$@" | tail -n 16
    echo "=== station mean, automatic people and doors, $TAG $(date +%T)"
    TAG="$TAG" AUTO=1 bash "$HERE/runs/run_real_correct.sh" "$CSV" "$@" | tail -n 22
done
echo "ALL_DONE $(date +%T)"
