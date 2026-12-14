#!/usr/bin/env bash
# Test of a longer history: the sensor model gets 15 minutes of station data (30 steps of 30 s) instead of 6 minutes (12 steps).
# Usage: bash runs/real_history15.sh <dump csv>
# Example: bash runs/real_history15.sh ~/sensor_dump_new.csv
# Model names: st_real6g (6 minutes, the model of the thesis, not changed) and st_real6g_h30 (15 minutes, made here).
#
# What it does:
#  1. Trains st_real6g_h30 with the settings of st_real6g (pipeline.sh realmodel) and the extra option --hist 30.
#     If the model already exists, the training is skipped.
#  2. Replays the 13 days of the thesis (20-21 Nov and 2-12 Dec) with the 15-minute model, then with the 6-minute model,
#     and prints one table for each (same limits, same margin 0, same rules). Days that are not in the dump are skipped.
#  3. Makes the whole-day pictures with the lectures for the 15-minute model (runs/real_day_pictures.sh).
# The thesis uses the 6-minute model. The 15-minute model is only a test. The training takes a long time, so start it in tmux.
set -u
[ $# -ge 1 ] || { echo "usage: bash runs/real_history15.sh <dump csv>"; exit 1; }
CSV="$1"
[ -f "$CSV" ] || { echo "real_history15.sh: file not found: $CSV"; exit 1; }
TAG6="st_real6g"; TAG15="st_real6g_h30"
export DAYS="2026-11-20 2026-11-21 2026-12-02 2026-12-03 2026-12-04 2026-12-05 2026-12-06 2026-12-07 2026-12-08 2026-12-09 2026-12-10 2026-12-11 2026-12-12"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CSV="$(cd "$(dirname "$CSV")" && pwd)/$(basename "$CSV")"
[ -f "$HERE/checkpoints/$TAG6/member0.pth" ] || { echo "real_history15.sh: the 6-minute model $TAG6 is missing. Make it with: bash pipeline.sh realmodel $TAG6"; exit 1; }

if [ -f "$HERE/checkpoints/$TAG15/member0.pth" ]; then
    echo "=== [$(date '+%F %T')] the model $TAG15 exists, training skipped"
else
    echo "=== [$(date '+%F %T')] training $TAG15 (15 minutes of history, --hist 30)"
    ( cd "$ROOT" && bash pipeline.sh realmodel "$TAG15" --hist 30 ) || { echo "real_history15.sh: the training failed (message above)"; exit 1; }
fi

cd "$HERE" || exit 1
for TAG in "$TAG15" "$TAG6"; do
    echo
    echo "=============== replay of the 13 days with the model $TAG ==============="
    bash runs/real_replay.sh "$CSV" 2026-11-20 2026-12-12 --model "$TAG"
done

echo
echo "=============== whole-day pictures with the model $TAG15 ==============="
bash runs/real_day_pictures.sh "$CSV" --model "$TAG15"
echo "=== [$(date '+%F %T')] all finished"
