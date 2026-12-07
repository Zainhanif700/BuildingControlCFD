#!/usr/bin/env bash
# Does a better automatic choice of the people number help? The choice (real_check.py --auto) runs the model with every candidate
# people number and uses the one whose forecast from 3 and 6 min ago matched the measurements best. Four variants, same model:
#   base       6 people values (0 10 20 35 50 70), look back 180 360 s       (as before)
#   base_back  the same people values, look back 180 360 540 720 s           -> only the look-back changes
#   fine       14 people values (0 5 10 ... 45 50 60 70 80), look back 180 360 s -> only the people grid changes
#   fine_back  14 people values, look back 180 360 540 720 s
# The model is only run once per candidate, so a longer look-back costs almost nothing; the finer grid costs about 2.3 times more
# forecasts (estimate: 14 instead of 6 values). Every variant is the station-mean test of run_real_correct.sh (AUTO=1) on the dates.
# At the end compare_auto.py prints one table of all variants (station-mean error and warning episodes).
# The days are development days; the new days of the weekly dump decide.
# Usage: [TAG=st_real6a] bash runs/run_real_auto_grid.sh <dump csv> <date> [<date> ...]
# Result: ~/real_layout/correct_auto_<TAG>_<variant>/ and the table on the screen
set -u
CSV="${1:?usage: bash run_real_auto_grid.sh <dump csv> <date> [<date> ...]}"
shift
[ $# -ge 2 ] || { echo "give at least two dates"; exit 1; }
[ -e "$CSV" ] || { echo "not found: $CSV"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
TAG="${TAG:-st_real6a}"
[ -d "checkpoints/$TAG" ] || { echo "no model $TAG in checkpoints/"; exit 1; }
FINE="0 5 10 15 20 25 30 35 40 45 50 60 70 80"
DIRS=""
for v in "base|" "base_back|--auto-back 180 360 540 720" "fine|--auto-people $FINE" "fine_back|--auto-people $FINE --auto-back 180 360 540 720"; do
    NAME="${v%%|*}"
    ARGS="${v#*|}"
    echo "=== $NAME $(date +%T)"
    TAG="$TAG" AUTO=1 SUFFIX="_$NAME" XARGS="$ARGS" bash "$HERE/runs/run_real_correct.sh" "$CSV" "$@" > ~/auto_grid_$NAME.log 2>&1
    grep -E "^auto:|no forecast" ~/correct_auto_${TAG}_$NAME/*.txt | tail -n 4
    DIRS="$DIRS $HOME/correct_auto_${TAG}_$NAME"
done
echo
python compare_auto.py $DIRS | tee ~/auto_grid_table.txt
echo "ALL_DONE $(date +%T)"
