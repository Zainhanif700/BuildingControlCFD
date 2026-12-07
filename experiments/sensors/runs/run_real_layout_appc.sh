#!/usr/bin/env bash
# Stage 3 of the repeat with the real station positions (6 Dec 2026). Run it AFTER run_real_layout_appb.sh (needs its models).
# No new training except the chain demo model (about 4 min). Everything else is a diagnosis or an evaluation of trained models.
#   1. margin rule chosen on two splits and counted on the third (margin_loso.py), for the eight wall stations (st_chk_d1..3)
#      and for tuned + physics (st_chk_ps1..3)
#   2. warning rule with the ensemble spread (warning_rules.py), eight wall stations, three splits summed
#   3. the whole chain: sensor file in the server format -> reader -> mapper -> model (run_chain_demo.sh), test scenarios that fit the plan
# All files go to ~/real_layout/ (HOME is changed for this script).
# Usage: bash runs/run_real_layout_appc.sh <transition data dir> <scenario file> <direct data dir>
# Result: ~/real_layout/margin_loso.txt, warning_rules.txt, chain_demo.txt (ends with ALL_DONE)
set -u
DATA="${1:?usage: bash run_real_layout_appc.sh <transition data dir> <scenario file> <direct data dir>}"
SCEN="${2:?usage: bash run_real_layout_appc.sh <transition data dir> <scenario file> <direct data dir>}"
DIRECT="${3:?usage: bash run_real_layout_appc.sh <transition data dir> <scenario file> <direct data dir>}"
for p in "$DATA" "$SCEN" "$DIRECT"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout"
cd "$HERE" || exit 1

python margin_loso.py ~ diag_st_chk_ > ~/margin_loso.txt 2>&1
python warning_rules.py --data-dir "$DATA" --scenarios "$SCEN" --runs st_chk_d1:1,st_chk_d2:2,st_chk_d3:3 --transitions \
    > ~/warning_rules.txt 2>&1
bash runs/run_chain_demo.sh "$DIRECT" "$SCEN"
