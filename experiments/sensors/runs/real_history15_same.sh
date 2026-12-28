#!/usr/bin/env bash
# Counts the 6-minute and the 15-minute model on the same forecast times (no new forecasts, takes a few seconds).
# Usage: bash runs/real_history15_same.sh
# It needs the two replays of runs/real_history15.sh (~/real_layout/correct_auto_<model>_replay_2026-11-20_2026-12-12).
# Why: with 15 minutes of history, fewer stations have enough past data at some forecast times. The mean of the stations (and the
# events built from it) is then taken over other stations, so the two tables of real_history15.sh count different events.
# Here only the forecast times are kept that both models have with the same stations (real_same_rows.py). Same limits, margin 0.
# The forecasts are not changed. The numbers of the thesis are not changed.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$HOME" in */real_layout) RL="$HOME" ;; *) RL="$HOME/real_layout" ;; esac
A="$RL/correct_auto_st_real6g_replay_2026-11-20_2026-12-12"
B="$RL/correct_auto_st_real6g_h30_replay_2026-11-20_2026-12-12"
OUT="$RL/same_rows_6min_15min"
for d in "$A" "$B"; do [ -d "$d" ] || { echo "real_history15_same.sh: folder not found: $d (run runs/real_history15.sh first)"; exit 1; }; done
command -v python > /dev/null 2>&1 || { echo "real_history15_same.sh: python not found. Activate your Python environment first."; exit 1; }
cd "$HERE" || exit 1
rm -rf "$OUT"; mkdir -p "$OUT"
echo "Forecast times that both models have with the same stations:"
python real_same_rows.py "$A" "$B" "$OUT" || exit 1

table() {      # $1 = folder with the day files, $2 = title
    echo
    echo "=============== $2 ==============="
    python real_warn.py "$1"/20??-??-??.npz --fixed-margin 0 > "$1/warnings.txt" 2>&1
    awk '
    /^limit [0-9]+ ppm/            { lim = $2; sec = "limit"; next }
    /^sum over/                    { sec = "sum"; next }
    /^  (trend|model|average) +[0-9]/ {
        rule = ($1 == "average") ? "average of both" : $1
        if (sec == "limit") {
            printf "%-10s %6d  %-16s %6d  %12d  %12s\n", lim " ppm", $3, rule, $4, $5, ($9 == "nan" ? "-" : $9)
        } else if (sec == "sum") {
            printf "%-10s %6d  %-16s %6d  %12d  %12s\n", "all limits", $2, rule, $3, $4, ($5 == "nan" ? "-" : $5)
        }
    }' "$1/warnings.txt" | {
        printf "%-10s %6s  %-16s %6s  %12s  %12s\n" "limit" "events" "rule" "found" "false alarms" "warning [s]"
        cat
    }
}
table "$OUT/A" "6 minutes of history (st_real6g), same forecast times"
table "$OUT/B" "15 minutes of history (st_real6g_h30), same forecast times"
echo
echo "Details: $OUT/A/warnings.txt and $OUT/B/warnings.txt"
