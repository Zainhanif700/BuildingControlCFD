#!/usr/bin/env bash
# Trains sensor models that are robust against station differences, then tests each on the real days.
# Real stations differ by a gain and an offset that stay the same for hours (the offsets between the stations were 70-150 ppm
# on 4 Dec, while the simulation training only had noise of 10 ppm per value). Here every station gets a random gain and
# offset in each training sample (train_sensor.py --gain-sd --offset-sd), so the model cannot rely on the exact level of one
# station. Two strengths: st_real6a (gain 10 %, offset 15 ppm) and st_real6b (gain 20 %, offset 30 ppm). Everything else is as
# for st_real6 (6 stations, direction-blind, transition data, 5000 steps, 3 members, noise 10 ppm; about 8 min per model,
# estimate of the earlier runs). Then run_real_loso.sh and run_real_correct.sh (AUTO=1) run for each model on the dates given.
# Usage: bash runs/run_real_robust.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]
# Result: ~/real_layout/loso_<model>/summary.txt and ~/real_layout/correct_auto_<model>/summary.txt for st_real6a, st_real6b
set -u
DATA="${1:?usage: bash run_real_robust.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
SCEN="${2:?usage: bash run_real_robust.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
CSV="${3:?usage: bash run_real_robust.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
shift 3
for p in "$DATA" "$SCEN" "$CSV"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
[ $# -ge 2 ] || { echo "give at least two dates"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
for v in "st_real6a 0.10 15" "st_real6b 0.20 30"; do
    read -r TAG GAIN OFFS <<< "$v"
    echo "=== training $TAG (gain $GAIN, offset $OFFS ppm)"
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 5000 --members 3 --log-every 5000 \
        --noise 10 --direction-blind --gain-sd "$GAIN" --offset-sd "$OFFS" --tag "$TAG" > ~/"$TAG".log 2>&1
    [ -f "checkpoints/$TAG/member2.pth" ] || { echo "training of $TAG failed, see ~/$TAG.log"; continue; }
    echo "=== leave-one-station-out, $TAG"
    TAG="$TAG" bash "$HERE/runs/run_real_loso.sh" "$CSV" "$@" | tail -n 16
    echo "=== station mean, automatic people and doors, $TAG"
    TAG="$TAG" AUTO=1 bash "$HERE/runs/run_real_correct.sh" "$CSV" "$@" | tail -n 22
done
echo ALL_DONE
