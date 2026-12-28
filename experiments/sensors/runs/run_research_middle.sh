#!/usr/bin/env bash
# What would a sensor in the middle of the seating area give? Simulation only (the sensor does not exist in the room).
# Trains the 6-station model (windows W2..W7, no door stations) PLUS 1 or 2 virtual stations in the seating area, with the settings of
# st_real6g (20000 steps, 5 members, gain 10 %, offset 15 ppm, noise 10 ppm, direction-blind, seed 0; ITERS and MEMBERS can be changed
# for a quick look). Virtual set "1" = middle of the seating area (7.75, 4.5), set "2" = two stations (5.4, 4.5) and (10.1, 4.5).
# Then sim_baselines.py runs on the 16 test scenarios: seating-area mean (model against "the sensor in the seats stays" and the wall
# stations), hidden wall station, and the warning on the seating-area mean. The reference without a middle sensor is st_real6g
# (~/real_layout/research_st_real6g.txt: seating area 26.08 ppm with the true people, 40.93 with 40 people).
# A model that exists is not trained again.
# Usage: bash runs/run_research_middle.sh <transition data dir> <scenario file>
# Result: ~/real_layout/middle_st_real6v1.txt and middle_st_real6v2.txt (end of the log: ALL_DONE)
set -u
DATA="${1:?usage: bash run_research_middle.sh <transition data dir> <scenario file>}"
SCEN="${2:?usage: bash run_research_middle.sh <transition data dir> <scenario file>}"
for p in "$DATA" "$SCEN"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
ITERS="${ITERS:-20000}"
MEMBERS="${MEMBERS:-5}"
for V in 1 2; do
    TAG="st_real6v$V"
    if [ ! -f "checkpoints/$TAG/member$((MEMBERS - 1)).pth" ]; then
        echo "=== training $TAG (6 wall stations + virtual set $V, $ITERS steps, $MEMBERS members) $(date +%T)"
        python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters "$ITERS" --members "$MEMBERS" --log-every 5000 \
            --noise 10 --direction-blind --gain-sd 0.10 --offset-sd 15 --seed 0 --virtual "$V" --tag "$TAG" > ~/"$TAG".log 2>&1
        [ -f "checkpoints/$TAG/member$((MEMBERS - 1)).pth" ] || { echo "training of $TAG failed, see ~/$TAG.log"; continue; }
    fi
    echo "=== simulation test, $TAG $(date +%T)"
    python sim_baselines.py --data-dir "$DATA" --scenarios "$SCEN" --tag "$TAG" --transitions 2>&1 | tee ~/middle_$TAG.txt
done
echo "ALL_DONE $(date +%T)"
