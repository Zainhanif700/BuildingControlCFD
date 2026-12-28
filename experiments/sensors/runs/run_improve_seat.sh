#!/usr/bin/env bash
# Two changes that aim at the seating-area forecast, tested in simulation (6 wall stations, no virtual station). Same settings as st_real6g
# (20000 steps, 5 members, gain 10 %, offset 15 ppm, noise 10 ppm, direction-blind, seed 0; ITERS and MEMBERS can be changed for a quick look):
#   st_real6pb    --people-blind: the model is NOT given the number of people (on the real days it is not known; with a wrong number the
#                 seating-area error of st_real6g rose from 26.08 to 40.93 ppm)
#   st_real6sf    --seat-frac 0.5: half of the training questions lie in the seating area (before: all plane points equally likely, and the
#                 seating area is only a part of the plane)
#   st_real6pbsf  both changes
# Then sim_baselines.py on the 16 test scenarios (seating area, hidden station, warning). Reference st_real6g: seating-area error 26.08 (true
# people) / 40.93 (40 people), warning at 800 ppm 7 of 9 found, 0 false. A model that exists is not trained again.
# Usage: bash runs/run_improve_seat.sh <transition data dir> <scenario file>
# Result: ~/real_layout/improve_<model>.txt (end of the log: ALL_DONE)
set -u
DATA="${1:?usage: bash run_improve_seat.sh <transition data dir> <scenario file>}"
SCEN="${2:?usage: bash run_improve_seat.sh <transition data dir> <scenario file>}"
for p in "$DATA" "$SCEN"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
ITERS="${ITERS:-20000}"
MEMBERS="${MEMBERS:-5}"
for v in "st_real6pb --people-blind" "st_real6sf --seat-frac 0.5" "st_real6pbsf --people-blind --seat-frac 0.5"; do
    set -- $v
    TAG=$1; shift
    if [ ! -f "checkpoints/$TAG/member$((MEMBERS - 1)).pth" ]; then
        echo "=== training $TAG ($*, $ITERS steps, $MEMBERS members) $(date +%T)"
        python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters "$ITERS" --members "$MEMBERS" --log-every 5000 \
            --noise 10 --direction-blind --gain-sd 0.10 --offset-sd 15 --seed 0 --tag "$TAG" "$@" > ~/"$TAG".log 2>&1
        [ -f "checkpoints/$TAG/member$((MEMBERS - 1)).pth" ] || { echo "training of $TAG failed, see ~/$TAG.log"; continue; }
    fi
    echo "=== simulation test, $TAG $(date +%T)"
    python sim_baselines.py --data-dir "$DATA" --scenarios "$SCEN" --tag "$TAG" --transitions > ~/improve_$TAG.txt 2>&1
    sed -n '/^1\. station/,/^Station-mean error by the size/p' ~/improve_$TAG.txt
done
echo "ALL_DONE $(date +%T)"
