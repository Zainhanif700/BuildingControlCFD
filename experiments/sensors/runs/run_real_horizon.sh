#!/usr/bin/env bash
# Sensor model with a LONGER forecast than 3 min. The simulated runs last 30 min, so no new OpenFOAM runs are needed. The number of
# 30 s steps that are forecast is set with SENSOR_T_OUT (6 = 3 min, the default and the thesis models; 12 = 6 min; 20 = 10 min).
# For every value in STEPS (default "12 20") this script
#   1. trains a model with the settings of st_real6g (gain 10 %, offset 15 ppm, direction-blind, transition data, noise 10 ppm,
#      seed 0). ITERS (default 20000) and MEMBERS (default 5) can be changed, for example ITERS=5000 MEMBERS=3 for a first quick look
#      (about 4 min per model, measured for 3 min models; 20000 steps and 5 members about 27 min, an estimate)
#   2. runs the station-mean test on the dates (run_real_correct.sh, automatic people and doors, look-back 180 360 540 720 s; the
#      automatic choice only uses the steps of its past forecasts that are already in the past)
#   3. runs real_warn.py: warning rules (best margin per rule) and the margin sweep at 800 ppm. A real case reaches the limit within
#      the horizon, and a warning is false if the limit is not reached within the horizon.
# At the longer horizon persistence and trend are also worse, so compare the model with them in the SAME table (same horizon).
# The days are development days; the new days of the weekly dump decide.
# Usage: bash runs/run_real_horizon.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]
# Other seed / second model: SEED=1 TAGSUF=_s1 (the model is then called st_real6h<steps>_s1).
# Result: ~/real_layout/correct_auto_<model>/ (summary.txt, npz), ~/real_layout/<model>_warn.txt and <model>_sweep.txt
#         (<model> = st_real6h<steps> plus TAGSUF)
set -u
DATA="${1:?usage: bash run_real_horizon.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
SCEN="${2:?usage: bash run_real_horizon.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
CSV="${3:?usage: bash run_real_horizon.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
shift 3
for p in "$DATA" "$SCEN" "$CSV"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
[ $# -ge 2 ] || { echo "give at least two dates"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
STEPS="${STEPS:-12 20}"
ITERS="${ITERS:-20000}"
MEMBERS="${MEMBERS:-5}"
for H in $STEPS; do
    export SENSOR_T_OUT="$H"
    TAG="st_real6h$H${TAGSUF:-}"
    echo "=== training $TAG ($H steps = $((H / 2)) min, $ITERS steps, $MEMBERS members, seed ${SEED:-0}) $(date +%T)"
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters "$ITERS" --members "$MEMBERS" --log-every 5000 \
        --noise 10 --direction-blind --gain-sd 0.10 --offset-sd 15 --seed "${SEED:-0}" --tag "$TAG" > ~/"$TAG".log 2>&1
    [ -f "checkpoints/$TAG/member$((MEMBERS - 1)).pth" ] || { echo "training of $TAG failed, see ~/$TAG.log"; continue; }
    grep -E "it +$ITERS" ~/"$TAG".log | tail -n "$MEMBERS"
    echo "=== station mean, automatic people and doors, $TAG $(date +%T)"
    TAG="$TAG" AUTO=1 XARGS="--auto-back 180 360 540 720" bash "$HERE/runs/run_real_correct.sh" "$CSV" "$@" | tail -n 22
    OUT=$HOME/correct_auto_$TAG
    echo "=== warning rules, $TAG $(date +%T)"
    python real_warn.py "$OUT"/20??-??-??.npz > ~/${TAG}_warn.txt 2>&1
    python real_warn.py "$OUT"/20??-??-??.npz --sweep > ~/${TAG}_sweep.txt 2>&1
    sed -n '1,2p;/^sum over/,$p' ~/${TAG}_warn.txt
    sed -n '/limit 800/,$p' ~/${TAG}_sweep.txt | head -n 56
done
echo "ALL_DONE $(date +%T)"
