#!/usr/bin/env bash
# Whole-day pictures of the real days, local time 08:00-19:15, with the lectures of room 1-130 as grey blocks.
# Usage: bash runs/real_day_pictures.sh <dump csv> [--model name] [--days "2026-12-02 2026-12-03 ..."] [--limits 700 800]
# Example: bash runs/real_day_pictures.sh ~/sensor_dump_new.csv
#          bash runs/real_day_pictures.sh ~/sensor_dump_new.csv --model st_real6g_h30     (the model with 15 minutes of history)
# Without options: the model st_real6g (6 minutes of history), the 13 days of the thesis, the limits 700 and 800 ppm.
# Days that are not in the dump are skipped.
#
# What it does:
#  1. The same forecasts as pipeline.sh realdata (people and doors chosen from the past, offsets of the stations removed with the
#     quiet hours), but up to 18:15 UTC, which is 19:15 local time (the replay of the thesis stops at 18:00 UTC).
#     Result files: ~/real_layout/correct_auto_<model>_day/ (one .npz and one .txt per day).
#  2. One picture per day and limit with plot_real_day.py: ~/real_layout/day_pictures_<model>/day_<date>_<limit>.png
# The numbers of the thesis are not changed by this script: it writes to its own folders.
set -u
USAGE="usage: bash runs/real_day_pictures.sh <dump csv> [--model name] [--days \"2026-12-02 2026-12-03 ...\"] [--limits 700 800]"
[ $# -ge 1 ] || { echo "$USAGE"; exit 1; }
CSV="$1"; shift
TAG="st_real6g"; LIMITS="700 800"
DAYS_LIST="2026-11-20 2026-11-21 2026-12-02 2026-12-03 2026-12-04 2026-12-05 2026-12-06 2026-12-07 2026-12-08 2026-12-09 2026-12-10 2026-12-11 2026-12-12"
while [ $# -gt 0 ]; do
    case "$1" in
        --model)  [ $# -ge 2 ] || { echo "real_day_pictures.sh: --model needs a name"; exit 1; }; TAG="$2"; shift 2 ;;
        --days)   [ $# -ge 2 ] || { echo "real_day_pictures.sh: --days needs dates in quotes"; exit 1; }; DAYS_LIST="$2"; shift 2 ;;
        --limits) shift; LIMITS=""
                  while [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; do LIMITS="$LIMITS $1"; shift; done
                  [ -n "$LIMITS" ] || { echo "real_day_pictures.sh: --limits needs numbers, for example --limits 700 800"; exit 1; } ;;
        *) echo "real_day_pictures.sh: unknown option '$1'"; echo "$USAGE"; exit 1 ;;
    esac
done
[ -f "$CSV" ] || { echo "real_day_pictures.sh: file not found: $CSV"; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$HERE/checkpoints/$TAG/member0.pth" ] || {
    echo "real_day_pictures.sh: no model '$TAG' in $HERE/checkpoints. Make it once with: bash pipeline.sh realmodel $TAG"; exit 1; }
command -v python > /dev/null 2>&1 || { echo "real_day_pictures.sh: python not found. Activate your Python environment first."; exit 1; }

CSV="$(cd "$(dirname "$CSV")" && pwd)/$(basename "$CSV")"
case "$HOME" in */real_layout) RL="$HOME" ;; *) RL="$HOME/real_layout" ;; esac
OUT="$RL/correct_auto_${TAG}_day"
PIC="$RL/day_pictures_${TAG}"
mkdir -p "$RL" "$PIC"

echo "=== [$(date '+%F %T')] forecasts of the model $TAG for the days: $DAYS_LIST (until 18:15 UTC = 19:15 local time)"
cd "$HERE" || exit 1
set -- $DAYS_LIST
[ $# -ge 2 ] || set -- "$1" "$1"          # run_real_correct.sh wants two dates
SUFFIX="_day" TAG="$TAG" AUTO=1 T_TO="18:15" bash runs/run_real_correct.sh "$CSV" "$@" > "$OUT.log" 2>&1
grep -E "^===|forecast times between|no forecast|no data|not found|Error|Traceback" "$OUT.log"
FILES="$(ls "$OUT"/20??-??-??.npz 2>/dev/null)"
[ -n "$FILES" ] || { echo "real_day_pictures.sh: no day gave forecasts. See $OUT.log and the .txt files in $OUT"; exit 1; }

echo "=== [$(date '+%F %T')] pictures"
for f in $FILES; do
    day="$(basename "$f" .npz)"
    for L in $LIMITS; do
        python plot_real_day.py "$f" --limit "$L" --out "$PIC/day_${day}_${L}.png" 2>&1 | grep -E "lecture blocks|Error|Traceback"
    done
done
echo "=== [$(date '+%F %T')] finished. Pictures: $PIC"
ls "$PIC"
