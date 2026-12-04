#!/bin/bash
# Overview figures of Chapter 6 with the same title wording ("Model trained on ..."), 20 people, one test scenario each.
# Run after the set 3 training has finished (needs the GPU free, or add --device cpu).  Usage:  bash make_overview_figures.sh
cd "$(dirname "$0")" || exit 1
mk() {   # checkpoint, transition file, title start, output
    if [ ! -d "$1" ] || [ ! -f "$2" ]; then echo "MISSING: $1 or $2"; return; fi
    python3 overview_any_model.py --ckpt "$1" --file "$2" --people 20 20 --title-prefix "$3" --out "$4"
}
mk checkpoints/rans_tr   data_transitions/S37.npz    "Model trained on scenario set 1"         overview_set1_S37.png
mk checkpoints/v2_tr     data_transitions_v2/N14.npz "Model trained on scenario set 2"         overview_set2_N14.png
mk checkpoints/v4_tr_tau09_long data_transitions_v4/N14.npz                "Model trained on scenario sets 2 and 3"  overview_final_N14.png
mk checkpoints/v4_tr_set3 data_transitions_v4/A02.npz "Model trained on scenario set 3"        overview_set3_A02.png
ls -l overview_set1_S37.png overview_set2_N14.png overview_final_N14.png overview_set3_A02.png
