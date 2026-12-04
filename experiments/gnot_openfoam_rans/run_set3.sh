#!/bin/bash
# Model trained on scenario set 3 only (A01-A40: 32 training, 8 test scenarios, same split as the final model).
# Same settings as the final model (90 % change samples, tau input, 40,000 steps, 5 networks).
# About 3 h 15 (5 x 38 min measured on the final model). Usage (in tmux):  bash run_set3.sh
cd "$(dirname "$0")" || exit 1
echo "=== $(date) start v4_tr_set3"
python3 train_forecast.py --data-dir data_transitions_v4 --transitions --scenarios scenarios_v4_set3.txt \
    --tag v4_tr_set3 --z 1.6 --c-offset 400 --open-flags --pad-prob 0.9 --tau --iters 40000 > v4_tr_set3.log 2>&1
echo "=== $(date) ALL DONE (exit $?)"
