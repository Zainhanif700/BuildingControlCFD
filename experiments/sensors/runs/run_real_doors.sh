#!/usr/bin/env bash
# The 8-station test: window stations AND the two door stations (ids 7 and 8). Run it when the door stations deliver data.
# 1. checks that the dump has data from the stations 7 and 8 of room 1 (prints the station ids, the number of values and the time range)
# 2. trains the 8-station model st_real8g with the same settings as the 6-station model st_real6g (20000 steps, 5 members, gain 10 %,
#    offset 15 ppm, noise 10 ppm, direction-blind, seed 0; ITERS and MEMBERS can be changed for a quick look). If st_real8g exists
#    it is not trained again.
# 3. runs the 6-station model st_real6g and the 8-station model st_real8g on the SAME dates (station-mean test with automatic people,
#    hidden-station test). The 8-station model gets the door states from the door stations (the distance sensor, same limit as the
#    windows); the 6-station model gets doors 0,0 (as before).
# 4. prints both models in one table and the warning rules of the 8-station model.
# Use dates on which the door stations delivered. Nothing about doors is assumed to help: the table shows it.
# Usage: bash runs/run_real_doors.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]
# Result: ~/real_layout/correct_auto_st_real{6,8}g_doors/, ~/real_layout/loso_st_real{6,8}g_doors/, ~/real_layout/st_real8g_warn.txt
set -u
DATA="${1:?usage: bash run_real_doors.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
SCEN="${2:?usage: bash run_real_doors.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
CSV="${3:?usage: bash run_real_doors.sh <transition data dir> <scenario file> <dump csv> <date> [<date> ...]}"
shift 3
for p in "$DATA" "$SCEN" "$CSV"; do [ -e "$p" ] || { echo "not found: $p"; exit 1; }; done
[ $# -ge 2 ] || { echo "give at least two dates"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$HOME" in */real_layout) ;; *) mkdir -p "$HOME/real_layout" && export HOME="$HOME/real_layout" ;; esac
cd "$HERE" || exit 1
[ -d checkpoints/st_real6g ] || { echo "no model st_real6g in checkpoints/ (run_real_long.sh trains it)"; exit 1; }

echo "=== door stations in the dump"
python - "$CSV" <<'PY' || exit 1
import sys
import readers
recs = readers.read_export_csv(sys.argv[1], room_id=1)
ids = sorted({r["station"] for r in recs})
for i in ids:
    t = [r["time"] for r in recs if r["station"] == i]
    d = [r["distance"] for r in recs if r["station"] == i and r["distance"] is not None]
    print(f"station {i}: {len(t)} values, from {min(t):.0f} to {max(t):.0f} (unix s), distance sensor: "
          + (f"{min(d):.0f}-{max(d):.0f} mm" if d else "no values"))
if not (7 in ids and 8 in ids):
    print("the stations 7 and 8 have no data in room 1 of this dump: nothing to test yet")
    sys.exit(1)
PY

ITERS="${ITERS:-20000}"
MEMBERS="${MEMBERS:-5}"
if [ ! -f "checkpoints/st_real8g/member$((MEMBERS - 1)).pth" ]; then
    echo "=== training st_real8g (8 stations, $ITERS steps, $MEMBERS members) $(date +%T)"
    python train_sensor.py --data-dir "$DATA" --scenarios "$SCEN" --transitions --iters "$ITERS" --members "$MEMBERS" --log-every 5000 \
        --noise 10 --direction-blind --gain-sd 0.10 --offset-sd 15 --seed 0 --tag st_real8g > ~/st_real8g.log 2>&1
    [ -f "checkpoints/st_real8g/member$((MEMBERS - 1)).pth" ] || { echo "training failed, see ~/st_real8g.log"; exit 1; }
fi
echo "=== 6 stations (st_real6g), station mean $(date +%T)"
TAG=st_real6g SUFFIX=_doors AUTO=1 bash "$HERE/runs/run_real_correct.sh" "$CSV" "$@" | tail -n 22
echo "=== 8 stations (st_real8g), station mean $(date +%T)"
TAG=st_real8g SUFFIX=_doors AUTO=1 DOORS8=1 bash "$HERE/runs/run_real_correct.sh" "$CSV" "$@" | tail -n 22
echo "=== hidden station, 6 stations $(date +%T)"
TAG=st_real6g SUFFIX=_doors bash "$HERE/runs/run_real_loso.sh" "$CSV" "$@" | tail -n 14
echo "=== hidden station, 8 stations $(date +%T)"
TAG=st_real8g SUFFIX=_doors DOORS8=1 bash "$HERE/runs/run_real_loso.sh" "$CSV" "$@" | tail -n 16
echo "=== both models, station mean and warnings (same dates)"
python compare_auto.py ~/correct_auto_st_real6g_doors ~/correct_auto_st_real8g_doors
python real_warn.py ~/correct_auto_st_real8g_doors/20??-??-??.npz > ~/st_real8g_warn.txt 2>&1
echo "=== when the model helps (8 stations, real change of the station mean)"
python real_regimes.py ~/correct_auto_st_real8g_doors/20??-??-??.npz
echo "ALL_DONE $(date +%T)"
