#!/usr/bin/env bash
# Training with empty-room samples (--empty-frac 0.25): the old training always had 10..80 people, but on the real quiet days
# (weekends, nights) nobody is in the room and the old model forecast a rise that did not happen. A quarter of the training samples
# now has 0 people now (and either 0 or 10..80 people before the window change). Everything else as st_real6g (20000 steps, 5 members,
# gain 10 %, offset 15 ppm, noise 10 ppm, direction-blind, seed 0).
# 1. trains st_real6q (not again if it exists), 2. simulation test on the 16 test scenarios (people 10..80, so this shows whether the
# empty samples cost anything there), 3. the 7 real days with the automatic people choice (same call as for st_real6g).
# Reference st_real6g: simulation seating area 26.08 ppm (true people), 800 ppm warning 7 of 9 found, 0 false; real days (station mean,
# next 3 min, all samples) persistence 5.72, trend 4.73, model 7.05, scaled 5.65, model + trend 5.71.
# Usage: bash runs/run_quiet.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]
# Result: ~/real_layout/improve_st_real6q.txt (simulation), ~/real_layout/correct_auto_st_real6q/summary.txt (real days); log ends with ALL_DONE
set -u
DATA="${1:?usage: bash run_quiet.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
SCEN="${2:?usage: bash run_quiet.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
CSV="${3:?usage: bash run_quiet.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
shift 3
[ $# -ge 2 ] || { echo "give at least two dates"; exit 1; }
for p in "$DATA" "$SCEN" "$CSV"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
ITERS="${ITERS:-20000}"
MEMBERS="${MEMBERS:-5}"
TAG="${TAG:-st_real6q}"
FRAC="${FRAC:-0.25}"
if [ ! -f "checkpoints/$TAG/member$((MEMBERS - 1)).pth" ]; then
    echo "=== training $TAG (--empty-frac $FRAC, $ITERS steps, $MEMBERS members) $(date +%T)"
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters "$ITERS" --members "$MEMBERS" --log-every 5000 \
        --noise 10 --direction-blind --gain-sd 0.10 --offset-sd 15 --seed 0 --empty-frac "$FRAC" --tag "$TAG" > ~/"$TAG".log 2>&1
    [ -f "checkpoints/$TAG/member$((MEMBERS - 1)).pth" ] || { echo "training of $TAG failed, see ~/$TAG.log"; exit 1; }
fi
echo "=== simulation test, $TAG $(date +%T)"
python sim_baselines.py --data-dir "$DATA" --scenarios "$SCEN" --tag "$TAG" --transitions > ~/improve_$TAG.txt 2>&1
sed -n '/^1\. station/,/^Station-mean error by the size/p' ~/improve_$TAG.txt
echo "=== real days, $TAG $(date +%T)"
TAG="$TAG" AUTO=1 bash runs/run_real_correct.sh "$CSV" "$@"
echo "ALL_DONE $(date +%T)"
