#!/usr/bin/env bash
# Why does the model not beat the simple rules? Two tests, nothing is trained.
# 1. SIMULATION: the same test as on the real days (station mean, hidden station, seating-area mean against rules without a model),
#    plus how much the forecast reacts to windows, people and doors (sim_baselines.py). Uses the test scenarios of the scenario file.
# 2. REAL: when does the model help (falling / flat / rising CO2) and does it forecast the change (real_regimes.py)? Reads the saved
#    results of earlier runs (run_real_correct.sh with AUTO=1).
# Usage: bash runs/run_research.sh <transition data dir> <scenario file> [<model> ...]       (default model: st_real6g)
# Result: ~/real_layout/research_<model>.txt (simulation) and ~/real_layout/regimes_<model>.txt (real days), also on the screen
set -u
DATA="${1:?usage: bash run_research.sh <transition data dir> <scenario file> [<model> ...]}"
SCEN="${2:?usage: bash run_research.sh <transition data dir> <scenario file> [<model> ...]}"
shift 2
for p in "$DATA" "$SCEN"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
MODELS="${*:-st_real6g}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
export SENSOR_NO_DOORS=1
for TAG in $MODELS; do
    [ -d "checkpoints/$TAG" ] || { echo "no model $TAG in checkpoints/"; continue; }
    echo "=== simulation, $TAG $(date +%T)"
    python sim_baselines.py --data-dir "$DATA" --scenarios "$SCEN" --tag "$TAG" --transitions 2>&1 | tee ~/research_$TAG.txt
    if ls ~/correct_auto_$TAG/20??-??-??.npz > /dev/null 2>&1; then
        echo "=== real days, $TAG $(date +%T)"
        python real_regimes.py ~/correct_auto_$TAG/20??-??-??.npz 2>&1 | tee ~/regimes_$TAG.txt
    else
        echo "no real results of $TAG in ~/correct_auto_$TAG (run_real_correct.sh with AUTO=1 makes them)"
    fi
done
echo "ALL_DONE $(date +%T)"
