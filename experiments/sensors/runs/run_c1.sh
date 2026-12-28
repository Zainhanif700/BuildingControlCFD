#!/usr/bin/env bash
# The new station in the room: Station-C1 (id 9) at x 4.7935, y 4.5711 (dashboard, 8 Dec 2026), inside the seating area. Simulation test with
# the exact position: the 6 wall stations (W2..W7) PLUS one station at this place (virtual set "c1"), trained with the empty-room samples
# (--empty-frac 0.25) and otherwise the settings of st_real6q (20000 steps, 5 members, gain 10 %, offset 15 ppm, noise 10 ppm, direction-blind,
# seed 0; ITERS and MEMBERS can be changed for a quick look). The station is placed on the plane at the model height (1.6 m); the real one hangs at 2.10 m.
# Then sim_baselines.py on the 16 test scenarios. Reference without the station, st_real6q: seating-area error 22.68 ppm (true people) / 35.08
# (40 people), 800 ppm warning 7 of 9 found, 0 false. A model that exists is not trained again.
# Usage: bash runs/run_c1.sh <transition data dir> <scenario file>
# Result: ~/real_layout/c1_st_real6c1q.txt (end of the log: ALL_DONE)
set -u
DATA="${1:?usage: bash run_c1.sh <transition data dir> <scenario file>}"
SCEN="${2:?usage: bash run_c1.sh <transition data dir> <scenario file>}"
for p in "$DATA" "$SCEN"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
ITERS="${ITERS:-20000}"
MEMBERS="${MEMBERS:-5}"
TAG="st_real6c1q"
if [ ! -f "checkpoints/$TAG/member$((MEMBERS - 1)).pth" ]; then
    echo "=== training $TAG (6 wall stations + C1, --empty-frac 0.25, $ITERS steps, $MEMBERS members) $(date +%T)"
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters "$ITERS" --members "$MEMBERS" --log-every 5000 \
        --noise 10 --direction-blind --gain-sd 0.10 --offset-sd 15 --seed 0 --empty-frac 0.25 --virtual c1 --tag "$TAG" > ~/"$TAG".log 2>&1
    [ -f "checkpoints/$TAG/member$((MEMBERS - 1)).pth" ] || { echo "training of $TAG failed, see ~/$TAG.log"; exit 1; }
fi
echo "=== simulation test, $TAG $(date +%T)"
python sim_baselines.py --data-dir "$DATA" --scenarios "$SCEN" --tag "$TAG" --transitions > ~/c1_$TAG.txt 2>&1
sed -n '/^1\. station/,/^Station-mean error by the size/p' ~/c1_$TAG.txt
echo "ALL_DONE $(date +%T)"
