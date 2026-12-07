#!/usr/bin/env bash
# The tests of Appendix B (details of the sensor model tests), repeated with the real station positions.
# Run it AFTER run_real_layout_ch9.sh has finished: it uses st_chk_d1..d3 of that run (eight wall stations, default
# settings, three random splits) and writes to the same folder ~/real_layout/ (HOME is changed, old results stay).
# Short runs: 5000 steps, 3 members (about 4 min each, measured in the first runs of the chapter series).
# Long runs: 20000 steps, 5 members (about 3 min per member in the old logs, so about 15 min each, estimate).
#   Table "Changes that helped":    st_v16, st_v4, st_v1, st_rel_small, st_rel, st_noise30, st_sdrop, st_wd
#   Table "No clear effect":        sensors_v4 (7 stations), sensors_v4_d2 (8 stations), sensors_v4_anch (anchoring),
#                                   st_h12 / st_h24 / st_h40 (history 6 / 12 / 20 min), st_lc52 (basic setting)
#   Table "Four test splits":       st_lc52, st_rel_small, st_chk_phys (first split); st_chk_d1..3 (chapter run),
#                                   st_chk_s1..3, st_chk_ps1..3 (random splits)
#   Text: learning curve st_lc13 / st_lc26 / st_lc39 / st_lc52; other places of the seating station (Appendix F):
#         st_vfront, st_vback, st_vwindowside, st_vdoorside, and the diagnosis of st_v16 and st_lc52.
# Usage: bash runs/run_real_layout_appb.sh <transition data dir> <scenario file>
# Result: ~/real_layout/appb_summary.txt (read this), logs ~/real_layout/<tag>.log, diagnoses ~/real_layout/diag_<tag>.txt
set -u
DATA="${1:?usage: bash run_real_layout_appb.sh <transition data dir> <scenario file>}"
SCEN="${2:?usage: bash run_real_layout_appb.sh <transition data dir> <scenario file>}"
for p in "$DATA" "$SCEN"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
TUNED="--relative-loss --d 64 --layers 2"
OUT=~/appb_summary.txt
: > "$OUT"

train() {   # tag, extra options (short run)
    tag=$1; shift
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 5000 --members 3 \
        --log-every 5000 --noise 10 --tag "$tag" "$@" > ~/"$tag".log 2>&1
}
train_long() {   # tag, extra options (full settings)
    tag=$1; shift
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 20000 --members 5 \
        --log-every 5000 --noise 10 --tag "$tag" "$@" > ~/"$tag".log 2>&1
}
diag() {    # tag, extra options (split seed)
    tag=$1; shift
    python diagnose_sensor.py --data-dir "$DATA" --transitions --scenarios "$SCEN" --tag "$tag" "$@" > ~/diag_"$tag".txt 2>&1
}
report() {  # tag: test error of the ensemble, and strict / paper-style error and room average from the diagnosis
    echo "$1: $(grep '^test:' ~/$1.log)" >> "$OUT"
    if [ -s ~/diag_$1.txt ]; then
        grep -A 20 "^TEST scenarios  (relative" ~/diag_$1.txt | grep -E "^  mean" | head -1 \
            | awk '{print "    strict " $2 " %, paper-style " $8 " %, persistence strict " $3 " %"}' >> "$OUT"
        grep -A 3 "the room average" ~/diag_$1.txt | grep -E "seating|whole" >> "$OUT"
    fi
}

# first split (fixed): basic setting, tuned, tuned + physics, and the single changes
train st_lc52 --n-train 52;                  diag st_lc52;       report st_lc52
train st_rel_small $TUNED;                   diag st_rel_small;  report st_rel_small
train st_chk_phys $TUNED --physics;          diag st_chk_phys;   report st_chk_phys
train st_rel --relative-loss;                diag st_rel;        report st_rel
train st_noise30 --noise 30;                 report st_noise30
train st_sdrop --station-dropout 0.5;        report st_sdrop
train st_wd --wd 1e-2;                       report st_wd

# random splits: tuned and tuned + physics (the default ones, st_chk_d1..d3, come from the chapter run)
for s in 1 2 3; do
    train st_chk_s$s $TUNED --split-seed $s;             diag st_chk_s$s --split-seed $s;  report st_chk_s$s
    train st_chk_ps$s $TUNED --physics --split-seed $s;  diag st_chk_ps$s --split-seed $s; report st_chk_ps$s
done
for s in 1 2 3; do report st_chk_d$s; done

# virtual stations (simulation only) and other places of the seating station
train st_v1 --virtual 1;                     diag st_v1;   report st_v1
train st_v4 --virtual 4;                     diag st_v4;   report st_v4
train st_v16 --virtual 16;                   diag st_v16;  report st_v16
for v in front back windowside doorside; do train st_v$v --virtual $v; report st_v$v; done

# history of the stations (the same samples, t0 >= 39 min)
for h in 12 24 40; do train st_h$h --hist $h --t0-min 39; report st_h$h; done

# learning curve
for n in 13 26 39; do train st_lc$n --n-train $n; report st_lc$n; done
report st_lc52

# long runs (full settings): eight stations, seven stations (door 2 without a station), anchoring
train_long sensors_v4_d2;                    diag sensors_v4_d2;  report sensors_v4_d2
SENSOR_NO_DOOR2=1 train_long sensors_v4;     diag sensors_v4;     report sensors_v4
train_long sensors_v4_anch --anchor;         report sensors_v4_anch
echo ALL_DONE >> "$OUT"
