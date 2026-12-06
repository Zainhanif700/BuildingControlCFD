#!/usr/bin/env bash
# Stage 2b of the repeat with the real station positions (6 Dec 2026). Run it AFTER run_real_layout_appb.sh (needs its models).
# No training. It runs the diagnosis for the models of stage 2 that only have the "test:" line of the training log, so that
# every row of the tables of Appendix B has the paper and the strict error from the same diagnosis (about 1 to 1.5 min each).
# Usage: bash runs/run_real_layout_appb2.sh <transition data dir> <scenario file>
# Result: ~/real_layout/appb2_summary.txt (ends with ALL_DONE)
set -u
DATA="${1:?usage: bash run_real_layout_appb2.sh <transition data dir> <scenario file>}"
SCEN="${2:?usage: bash run_real_layout_appb2.sh <transition data dir> <scenario file>}"
for p in "$DATA" "$SCEN"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
OUT=~/appb2_summary.txt
: > "$OUT"
for tag in st_noise30 st_sdrop st_wd st_vfront st_vback st_vwindowside st_vdoorside st_h12 st_h24 st_h40 st_lc13 st_lc26 st_lc39 sensors_v4_anch; do
    python diagnose_sensor.py --data-dir "$DATA" --transitions --scenarios "$SCEN" --tag "$tag" > ~/diag_"$tag".txt 2>&1
    echo "$tag: $(grep '^test:' ~/$tag.log)" >> "$OUT"
    grep -A 20 "^TEST scenarios  (relative" ~/diag_"$tag".txt | grep -E "^  mean" | head -1 \
        | awk '{print "    strict " $2 " %, paper-style " $8 " %, persistence strict " $3 " %"}' >> "$OUT"
    grep -A 3 "the room average" ~/diag_"$tag".txt | grep -E "seating|whole" >> "$OUT"
done
echo ALL_DONE >> "$OUT"
