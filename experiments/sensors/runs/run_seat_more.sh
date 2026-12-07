#!/usr/bin/env bash
# More tests of the sensor model with the 8 wall stations PLUS the station in the seating area (virtual sensor "1").
# Follows run_seat_tests.sh (st_seat_d1..d3 must exist). Settings as in run_checks.sh: 5000 steps, 3 members each.
#  1. every sample of the test scenarios (--every 1): strict and paper error, warning with margins, st_seat_d1..d3
#  2. only the scenarios that fit the plan (W5 and W8 closed): st_seat_d1..d3
#  3. direction-blind (a speed sensor gives only the size of the speed): training on the three splits (st_seatdir_1..3)
#  4. people-blind (the number of people is not known): training on the three splits (st_seatpeople_1..3)
#  5. wrong window speeds (x0.5, x0.75, x1.5, x2) for st_seat_d1..d3, no retraining
#  6. the synthetic lecture with the nine stations (direction-blind and people-blind, direct data), scenarios N24 and N23
# Usage: bash run_seat_more.sh <transition data dir> <scenario file> <direct data dir>
# Result: ~/seat_more_summary.txt (read this), details in ~/seatmore_*.txt, lecture graphs ~/lecture_seat_*.png
set -u
DATA="${1:?usage: bash run_seat_more.sh <transition data dir> <scenario file> <direct data dir>}"
SCEN="${2:?usage: bash run_seat_more.sh <transition data dir> <scenario file> <direct data dir>}"
DIRECT="${3:?usage: bash run_seat_more.sh <transition data dir> <scenario file> <direct data dir>}"
cd "$(dirname "$0")/.." || exit 1
OUT=~/seat_more_summary.txt
: > $OUT
mean_lines() {   # file: strict and paper-style error and the room average
    grep -A 20 "^TEST scenarios  (relative" "$1" | grep -E "^  mean" | head -1 | awk '{print "  strict " $2 " %, paper-style " $8 " %, persistence strict " $3 " %"}'
    grep -A 3 "the room average" "$1" | grep -E "seating|whole"
}
sum_warning() {  # tag prefix, kind: sums the warning rows over the three splits for the margins 0 / 25 / 50 / 75
    for lim in 700 800; do
        for m in 0 25 50 75; do
            for s in 1 2 3; do grep -A 20 "^warning with a safety margin" "$1$s.txt" | grep -E "^ +$lim +$m +"; done \
                | awk -v l=$lim -v m=$m '{r+=$3; f+=$4; x+=$5; a+=$6} END {printf "  limit %s ppm, margin %2d ppm: real %d, found %d, missed %d, false alarms %d\n", l, m, r, f, x, a}'
        done
    done
}

# 1. every sample, 2. plan only
for s in 1 2 3; do
    python diagnose_sensor.py --data-dir "$DATA" --transitions --scenarios "$SCEN" --tag st_seat_d$s --split-seed $s --every 1 \
        > ~/seatmore_all_$s.txt 2>&1
    python diagnose_sensor.py --data-dir "$DATA" --transitions --scenarios "$SCEN" --tag st_seat_d$s --split-seed $s --plan-only \
        > ~/seatmore_plan_$s.txt 2>&1
done
{ echo "== 1. every sample (--every 1)"; for s in 1 2 3; do echo "split $s"; mean_lines ~/seatmore_all_$s.txt; done
  echo "warning summed over the three splits:"; sum_warning ~/seatmore_all_
  echo "== 2. only scenarios that fit the plan"; for s in 1 2 3; do echo "split $s"; grep -E "^PLAN ONLY" ~/seatmore_plan_$s.txt | cut -c1-120; mean_lines ~/seatmore_plan_$s.txt; done
  echo "warning summed over the three splits:"; sum_warning ~/seatmore_plan_
} >> $OUT

# 3. direction-blind, 4. people-blind (training)
for s in 1 2 3; do
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 5000 --members 3 --log-every 5000 \
        --noise 10 --virtual 1 --split-seed $s --direction-blind --tag st_seatdir_$s > ~/st_seatdir_$s.log 2>&1
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters 5000 --members 3 --log-every 5000 \
        --noise 10 --virtual 1 --split-seed $s --people-blind --tag st_seatpeople_$s > ~/st_seatpeople_$s.log 2>&1
done
{ echo "== 3. direction-blind (reference: st_seat_d1..d3 above)"; for s in 1 2 3; do echo "st_seatdir_$s: $(grep '^test:' ~/st_seatdir_$s.log)"; done
  echo "== 4. people-blind"; for s in 1 2 3; do echo "st_seatpeople_$s: $(grep '^test:' ~/st_seatpeople_$s.log)"; done
} >> $OUT

# 5. wrong window speeds
echo "== 5. wrong window speeds (no retraining), strict / paper-style error" >> $OUT
for sc in 1.0 0.5 0.75 1.5 2.0; do
    for s in 1 2 3; do
        python diagnose_sensor.py --data-dir "$DATA" --transitions --scenarios "$SCEN" --tag st_seat_d$s --split-seed $s --v-scale $sc --quick \
            > ~/seatmore_scale_${sc}_$s.txt 2>&1
        echo "speeds x$sc, split $s: $(grep -A 20 '^TEST scenarios  (relative' ~/seatmore_scale_${sc}_$s.txt | grep -E '^  mean' | head -1 | awk '{print "strict " $2 " %, paper-style " $8 " %"}')" >> $OUT
    done
done

# 6. synthetic lecture
python train_sensor.py --data-dir "$DIRECT" --scenarios "$SCEN" --iters 5000 --members 3 --log-every 5000 --noise 10 \
    --virtual 1 --direction-blind --people-blind --tag st_lecture_seat > ~/st_lecture_seat.log 2>&1
{
for sc in N24 N23; do
    echo "== 6. lecture $sc"
    SENSOR_SEAT=1 python lecture_demo.py --data-dir "$DIRECT" --scenarios "$SCEN" --tag st_lecture_seat --scenario $sc --out ~/lecture_seat_$sc.png --device cuda
done
} >> $OUT 2>&1
echo ALL_DONE >> $OUT
