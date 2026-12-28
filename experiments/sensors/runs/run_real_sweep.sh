#!/usr/bin/env bash
# Which strength of the station-difference training works best on the real days, and how much does the result change when
# only the random numbers change? run_real_robust.sh gave (hidden-station test, 3-6 Dec, my weighted calculation):
#   st_real6 (no gain/offset) 24.5 ppm, st_real6a (gain 10 %, offset 15 ppm) 21.05, st_real6b (gain 20 %, offset 30 ppm) 26.6.
# Here four more models (same training as st_real6a otherwise: 5000 steps, 3 members, about 4 min each):
#   st_real6a_s1  gain 10 %, offset 15 ppm, other random numbers (--seed 1)   -> how much a repeat differs
#   st_real6c     gain  5 %, offset  8 ppm
#   st_real6d     gain 10 %, offset 30 ppm                                    -> offset alone stronger than in 6a
#   st_real6e     gain 20 %, offset 15 ppm                                    -> gain alone stronger than in 6a
# Each model is tested with the hidden-station test only (run_real_loso.sh, about 17 min for 5 days, measured for 6a).
# The days are development days; choosing among several models on them is optimistic. The new days of the weekly dump decide.
# Usage: bash runs/run_real_sweep.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]
# Result: ~/real_layout/loso_<model>/summary.txt
set -u
DATA="${1:?usage: bash run_real_sweep.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
SCEN="${2:?usage: bash run_real_sweep.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
CSV="${3:?usage: bash run_real_sweep.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
shift 3
for p in "$DATA" "$SCEN" "$CSV"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
[ $# -ge 2 ] || { echo "give at least two dates"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
for v in "st_real6a_s1 0.10 15 1" "st_real6c 0.05 8 0" "st_real6d 0.10 30 0" "st_real6e 0.20 15 0"; do
    read -r TAG GAIN OFFS SEED <<< "$v"
    echo "=== training $TAG (gain $GAIN, offset $OFFS ppm, seed $SEED) $(date +%T)"
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 5000 --members 3 --log-every 5000 \
        --noise 10 --direction-blind --gain-sd "$GAIN" --offset-sd "$OFFS" --seed "$SEED" --tag "$TAG" > ~/"$TAG".log 2>&1
    [ -f "checkpoints/$TAG/member2.pth" ] || { echo "training of $TAG failed, see ~/$TAG.log"; continue; }
    echo "=== leave-one-station-out, $TAG $(date +%T)"
    TAG="$TAG" bash "$HERE/runs/run_real_loso.sh" "$CSV" "$@" | tail -n 16
done
echo "ALL_DONE $(date +%T)"
