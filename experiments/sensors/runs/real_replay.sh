#!/usr/bin/env bash
# Test of the warning on real sensor data, in one command.
# Usage: bash runs/real_replay.sh <dump csv> <first date> <last date> [--limits 700 800 ...] [--model name]
#        (or from the project folder: bash pipeline.sh realdata <dump csv> <first date> <last date> [--limits ...] [--model name])
# Example: bash runs/real_replay.sh ~/sensor_dump.csv 2026-12-10 2026-12-12
#          bash runs/real_replay.sh ~/sensor_dump.csv 2026-12-10 2026-12-12 --limits 700 800   (only these limits)
# Without --limits the limits 700, 800 and 1000 ppm are checked. The model is st_real6g unless --model gives another name.
#
# What it does, for every day from the first to the last date:
#  1. The model gets the last 6 minutes of the six wall stations and forecasts the next 3 minutes (every 30 s, 06:00-18:00 UTC).
#     The offsets between the stations are removed with the quiet hours 02:00-05:00 UTC of the same day. The number of people
#     and the state of the doors are chosen from the past (the forecasts of 3 and 6 minutes earlier are compared with the stations).
#  2. The warning is checked at the mean of the six stations, with margin 0 (nothing is tuned), for 700, 800 and 1000 ppm.
#  3. One picture per day and limit is drawn from the same forecasts (700 and 800 ppm, or the limits of --limits).
# It prints one short table, explains how to read it and the pictures. The pictures are in the folder 'pictures' of the result folder. The files stay in ~/real_layout/correct_auto_<model>_replay_<first>_<last>/ (one .npz and one .txt per day).
# The model is made once with: bash pipeline.sh realmodel
set -u
USAGE="usage: bash runs/real_replay.sh <dump csv> <first date> <last date> [--limits 700 800 ...] [--model name]   (dates like 2026-12-10)"
[ $# -ge 3 ] || { echo "$USAGE"; exit 1; }
CSV="$1"; FIRST="$2"; LAST="$3"; TAG="st_real6g"; LIMITS=""
shift 3
while [ $# -gt 0 ]; do
    case "$1" in
        --model)  [ $# -ge 2 ] || { echo "real_replay.sh: --model needs a name"; exit 1; }; TAG="$2"; shift 2 ;;
        --limits) shift
                  while [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; do LIMITS="$LIMITS $1"; shift; done
                  [ -n "$LIMITS" ] || { echo "real_replay.sh: --limits needs numbers, for example --limits 700 800"; exit 1; } ;;
        *) echo "real_replay.sh: unknown option '$1'"; echo "$USAGE"; exit 1 ;;
    esac
done
[ -f "$CSV" ] || { echo "real_replay.sh: file not found: $CSV"; exit 1; }
for d in "$FIRST" "$LAST"; do
    [[ "$d" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || { echo "real_replay.sh: '$d' is not a date like 2026-12-10"; exit 1; }
done
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$HERE/checkpoints/$TAG/member0.pth" ] || {
    echo "real_replay.sh: no model '$TAG' in $HERE/checkpoints. Make it once with: bash pipeline.sh realmodel $TAG"; exit 1; }
command -v python > /dev/null 2>&1 || { echo "real_replay.sh: python not found. Activate your Python environment first."; exit 1; }

# all days from the first to the last date (a single day is allowed)
DATES="$(python - "$FIRST" "$LAST" <<'PY'
import sys, datetime as dt
a, b = (dt.date.fromisoformat(x) for x in sys.argv[1:3])
if b < a:
    sys.exit(1)
print(" ".join(str(a + dt.timedelta(days=i)) for i in range((b - a).days + 1)))
PY
)" || { echo "real_replay.sh: the last date is before the first date"; exit 1; }
[ -z "${DAYS:-}" ] || DATES="$DAYS"          # DAYS="d1 d2 ..." runs exactly these days (first/last date only name the folder)
set -- $DATES
[ $# -ge 2 ] || set -- "$1" "$1"          # run_real_correct.sh wants two dates; the same day twice gives one result

CSV="$(cd "$(dirname "$CSV")" && pwd)/$(basename "$CSV")"
SUFFIX="_replay_${FIRST}_${LAST}"
case "$HOME" in */real_layout) RL="$HOME" ;; *) RL="$HOME/real_layout" ;; esac
OUT="$RL/correct_auto_${TAG}${SUFFIX}"
mkdir -p "$RL"

echo "Replay of the days $FIRST to $LAST with the model $TAG"
echo "Every day takes a few minutes. A line appears when a day starts and one when it is finished. The table follows after the last day."
cd "$HERE" || exit 1
# the full output goes to the log file (tee); the important lines are shown in plain words while the days run
PATTERN="^===|forecast times between|no forecast|no data|not found|Error|Traceback"
NICE='/^=== / { print "Day " $2 ": forecasting ..."; fflush(); next }
/forecast times between/ { printf "  finished: %d forecasts, one every 30 s from %s to %s UTC; %d times skipped (not enough sensor data)\n", $1, $6, $9, substr($11, 2); fflush(); next }
{ print; fflush() }'
if [ "$FIRST" = "$LAST" ]; then      # a single day was run twice (see above): show it once
    SUFFIX="$SUFFIX" TAG="$TAG" AUTO=1 bash runs/run_real_correct.sh "$CSV" "$@" 2>&1 | tee "$OUT.log" \
        | grep --line-buffered -E "$PATTERN" | awk "$NICE" | awk '!seen[$0]++ { print; fflush() }'
else
    SUFFIX="$SUFFIX" TAG="$TAG" AUTO=1 bash runs/run_real_correct.sh "$CSV" "$@" 2>&1 | tee "$OUT.log" \
        | grep --line-buffered -E "$PATTERN" | awk "$NICE"
fi
FILES="$(ls "$OUT"/20??-??-??.npz 2>/dev/null)"
[ -n "$FILES" ] || { echo "real_replay.sh: no day gave forecasts. See $OUT.log and the .txt files in $OUT"; exit 1; }

echo
if [ -n "$LIMITS" ]; then LIMARG="--limits $LIMITS"; NL=$(echo $LIMITS | wc -w); else LIMARG=""; NL=3; fi
python real_warn.py $FILES --fixed-margin 0 $LIMARG > "$OUT/warnings.txt" 2>&1
awk -v nl="$NL" '
/^limit [0-9]+ ppm/            { lim = $2; sec = "limit"; next }
/^sum over/                    { sec = "sum"; next }
/^  (trend|model|average) +[0-9]/ {
    rule = ($1 == "average") ? "average of both" : $1
    if (sec == "limit") {
        printf "%-10s %6d  %-16s %6d  %12d  %12s\n", lim " ppm", $3, rule, $4, $5, ($9 == "nan" ? "-" : $9)
    } else if (sec == "sum" && nl > 1) {
        printf "%-10s %6d  %-16s %6d  %12d  %12s\n", "all limits", $2, rule, $3, $4, ($5 == "nan" ? "-" : $5)
    }
}' "$OUT/warnings.txt" | {
    printf "%-10s %6s  %-16s %6s  %12s  %12s\n" "limit" "events" "rule" "found" "false alarms" "warning [s]"
    cat
}

# One picture per day and limit, drawn from the same day files (no new forecast). Limits: those of --limits, else 700 and 800.
echo "Drawing the pictures ..."
PIC="$OUT/pictures"
mkdir -p "$PIC"
PLIM="${LIMITS:-700 800}"
for f in $FILES; do
    day="$(basename "$f" .npz)"
    for L in $PLIM; do
        python plot_real_day.py "$f" --limit "$L" --out "$PIC/day_${day}_${L}.png" 2>&1 | grep -E "Error|Traceback"
    done
done
NF=$(echo $FILES | wc -w)
if [ "$NF" -ge 2 ] && [ "$NF" -le 8 ]; then
    for L in $PLIM; do
        python plot_real_day.py $FILES --limit "$L" --out "$PIC/all_days_${L}.png" 2>&1 | grep -E "Error|Traceback"
    done
fi

echo
echo "How to read the table (one row for each limit and rule):"
echo "  events        how often the mean CO2 of the six stations was below the limit and reached it within 3 minutes"
echo "  found         for how many of these events the rule warned before the limit was reached"
echo "  false alarms  warnings after which the limit was not reached within 3 minutes (warnings in a row count once)"
echo "  warning [s]   mean time between the first warning and the limit (at most 180 s)"
echo "  rules         trend: the CO2 continued with the slope of the last 3 minutes. model: the sensor model."
echo "                average of both: the mean of the two"
echo "  A rise that reaches several limits counts once for each limit. The row 'all limits' is the sum of the rows above it."
echo
echo "Pictures (one for each day and limit): $PIC"
echo "  Open the .png files. Black line: measured CO2. Blue line: the forecast made 3 minutes earlier."
echo "  Green bar: warning in time. Orange bar: false alarm. Red cross: the limit was reached without a warning."
echo "  The time of day is local time."
echo "Details of the numbers: $OUT/warnings.txt"
