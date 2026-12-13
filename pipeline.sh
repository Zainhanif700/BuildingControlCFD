#!/usr/bin/env bash
# pipeline.sh -- one command for each step of the chain from the room to the forecast.
# It only calls the existing scripts with the right folders and options, so it can be started from any folder.
# Show all commands:  bash pipeline.sh help
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RANS="$ROOT/experiments/gnot_openfoam_rans"
SAMP="$ROOT/experiments/co2_sampling"
SENS="$ROOT/experiments/sensors"
SCEN="${SAMPLING_SCEN:-$RANS/scenarios_v4.txt}"
CASES="${SAMPLING_CASES:-$SAMP/cases}"
DATA="$RANS/data_v4"
TRANS="$RANS/data_transitions_v4"
PY="$(command -v "${CFD_PY:-python3}" || true)"

die() { echo "pipeline.sh: $*" >&2; exit 1; }
warn() { echo "pipeline.sh: $*" >&2; }
trap 'echo "pipeline.sh: stopped because a command failed (line $LINENO). See the message above." >&2' ERR

usage() {
    cat <<'EOF'
pipeline.sh: one command for each step. Start it from any folder, for example from the project folder.

  bash pipeline.sh cores                           how many CPU cores this computer has
  bash pipeline.sh list                            names of all scenarios
  bash pipeline.sh scenarios --yes                 step 1: make a new scenario file (overwrites scenarios_v4.txt)
  bash pipeline.sh airflow <name|all> [--cores N]  step 2: OpenFOAM airflow (default 4 cores per scenario)
  bash pipeline.sh dataset <name|all>              step 3: CO2 dataset (GPU)
  bash pipeline.sh transitions <name|all>          step 4: transition files (GPU), after step 3 for all scenarios
  bash pipeline.sh train <model name>              step 5: train the forecast model (GPU)
  bash pipeline.sh test <model name>               step 6: test the model and the code
  bash pipeline.sh sensor <model name>             step 7: sensor model and warning test (GPU)
  bash pipeline.sh realmodel [model name]          extra: sensor model for the six real wall stations (GPU, once; default name st_real6g)
  bash pipeline.sh realdata <csv> <from> <to> [model name]
                                                   extra: warning test on real sensor data, days <from> to <to> (like 2026-12-10)

<name> is a scenario name such as N01 (see: bash pipeline.sh list); all means every scenario, one after the other.
Extra options for the Python program of a step can be added at the end, for example --device cpu or --iters 2000.
EOF
}

names() {
    [ -f "$SCEN" ] || die "scenario file not found: $SCEN"
    awk '!/^#/ && NF {print $1}' "$SCEN"
}

# a name, or all  ->  list of names (one per line)
targets() {
    local t="${1:-}"
    [ -n "$t" ] || die "a scenario name or 'all' is missing. Show the names with: bash pipeline.sh list"
    if [ "$t" = all ]; then
        names
    else
        names | grep -x -- "$t" > /dev/null || die "'$t' is not a scenario name. Show all names with: bash pipeline.sh list"
        echo "$t"
    fi
}

cores_total() {
    if command -v nproc > /dev/null 2>&1; then nproc
    elif sysctl -n hw.ncpu > /dev/null 2>&1; then sysctl -n hw.ncpu
    elif getconf _NPROCESSORS_ONLN > /dev/null 2>&1; then getconf _NPROCESSORS_ONLN
    else echo 0; fi
}

need_python() {
    [ -n "$PY" ] || die "python3 not found. Activate your Python environment first (or set CFD_PY=/path/to/python)."
    "$PY" -c "import numpy, torch" 2> /dev/null \
        || die "the Python packages are missing in this environment. Install them once with: bash experiments/gnot_openfoam_rans/setup_env.sh"
}

gpu_hint() {
    "$PY" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" 2> /dev/null \
        || warn "no GPU found. This step needs one; with --device cpu at the end it can run on the CPU, but much slower."
}

need_tag() {
    local tag="${1:-}"
    [ -n "$tag" ] || die "the model name is missing, for example: bash pipeline.sh $2 my_model"
    [[ "$tag" =~ ^[A-Za-z0-9_.-]+$ ]] || die "the model name may only have letters, numbers, _ . - (you gave '$tag')"
}

# all scenarios must have a file in the folder $1 (data_v4 or data_transitions_v4); $2 = what to run if not
need_files() {
    local dir="$1" fix="$2" missing="" n
    [ -f "$SCEN" ] || die "scenario file not found: $SCEN"
    for n in $(names); do [ -f "$dir/$n.npz" ] || missing="$missing $n"; done
    [ -z "$missing" ] || die "files are missing in $dir for:$missing. Make them first with: $fix"
}

cmd_cores() {
    local n use
    n="$(cores_total)"
    [ "$n" -gt 0 ] || die "could not find the number of cores of this computer"
    use=$((n - 2)); [ "$use" -ge 1 ] || use=1
    echo "This computer has $n CPU cores. A good number for --cores is up to $use (this leaves 2 cores free)."
}

cmd_scenarios() {
    [ "${1:-}" = --yes ] || die "this overwrites $SCEN. If you want that, run: bash pipeline.sh scenarios --yes"
    need_python
    ( cd "$RANS" && "$PY" scenarios_v4.py ) || die "scenarios_v4.py failed (message above)"
}

cmd_airflow() {
    local target="${1:-}" cores=4 list n total
    [ -n "$target" ] || die "usage: bash pipeline.sh airflow <name|all> [--cores N]"
    shift
    while [ $# -gt 0 ]; do
        case "$1" in
            --cores) [ $# -ge 2 ] || die "--cores needs a number, for example --cores 8"; cores="$2"; shift 2 ;;
            *) die "unknown option '$1'. usage: bash pipeline.sh airflow <name|all> [--cores N]" ;;
        esac
    done
    [[ "$cores" =~ ^[1-9][0-9]*$ ]] || die "--cores must be a whole number such as 8 (you gave '$cores')"
    total="$(cores_total)"
    if [ "$total" -gt 0 ] && [ "$cores" -gt "$total" ]; then
        warn "you asked for $cores cores, but this computer has $total. See: bash pipeline.sh cores"
    fi
    list="$(targets "$target")" || exit 1
    ( source "$RANS/foam_env.sh" ) || die "OpenFOAM v2412 was not found. Install it first (see the install step of the guide), then check with: bash experiments/gnot_openfoam_rans/setup_env.sh"
    for n in $list; do
        echo "=== [$(date '+%F %T')] airflow $n with $cores cores"
        SAMPLING_SCEN="$SCEN" SAMPLING_CASES="$CASES" bash "$SAMP/run_full_case.sh" "$n" "$cores" \
            || die "OpenFOAM stopped for scenario $n. See the message above and $CASES/${n}ws1_dx0.08.log. Starting the same command again continues where it stopped."
    done
    echo "=== [$(date '+%F %T')] airflow finished"
}

cmd_dataset() {
    local target="${1:-}" list n missing=""
    shift || true
    list="$(targets "$target")" || exit 1
    need_python; gpu_hint
    for n in $list; do
        [ -f "$DATA/$n.npz" ] || [ -f "$CASES/${n}ws1_dx0.08/done" ] || missing="$missing $n"
    done
    [ -z "$missing" ] || die "OpenFOAM is not finished for:$missing (no file 'done' in $CASES/<name>ws1_dx0.08). Run first: bash pipeline.sh airflow <name> --cores <number>"
    for n in $list; do
        if [ -f "$DATA/$n.npz" ]; then echo "$n: dataset file exists, skipped"; continue; fi
        echo "=== [$(date '+%F %T')] dataset $n"
        ( cd "$SAMP" && "$PY" build_v4.py --name "$n" --case "$CASES/${n}ws1_dx0.08" --out "$DATA" \
            --scen "$SCEN" --trans-out "$TRANS" --no-transition ${@+"$@"} ) \
            || die "the dataset for scenario $n failed (message above)"
    done
    echo "=== [$(date '+%F %T')] datasets finished: $DATA"
}

cmd_transitions() {
    local target="${1:-}" list n missing="" pairs p
    shift || true
    list="$(targets "$target")" || exit 1
    need_python; gpu_hint
    pairs="$( cd "$SAMP" && "$PY" -c "
import sys
from build_v4 import scenario_names, partner
names = scenario_names(sys.argv[1])
print('\n'.join(n + ' ' + partner(n, names) for n in names))
" "$SCEN" )" || die "could not compute the partner scenarios (message above)"
    for n in $list; do
        [ -f "$TRANS/$n.npz" ] && continue
        p="$(echo "$pairs" | awk -v n="$n" '$1 == n {print $2}')"
        [ -f "$DATA/$n.npz" ] || missing="$missing $n"
        [ -f "$DATA/$p.npz" ] || missing="$missing $p"
    done
    missing="$(echo $missing | tr ' ' '\n' | sort -u | tr '\n' ' ')"
    [ -z "${missing// /}" ] || die "dataset files are missing for: $missing. Make them first with: bash pipeline.sh dataset all"
    for n in $list; do
        if [ -f "$TRANS/$n.npz" ]; then echo "$n: transition file exists, skipped"; continue; fi
        echo "=== [$(date '+%F %T')] transition $n"
        ( cd "$SAMP" && "$PY" build_v4.py --name "$n" --out "$DATA" --scen "$SCEN" --trans-out "$TRANS" \
            --only-transition ${@+"$@"} ) \
            || die "the transition file for scenario $n failed (message above)"
    done
    echo "=== [$(date '+%F %T')] transition files finished: $TRANS"
}

cmd_train() {
    local tag="${1:-}"
    need_tag "$tag" train
    shift
    need_python; gpu_hint
    need_files "$TRANS" "bash pipeline.sh transitions all"
    ls "$RANS/checkpoints/$tag"/member*.pth > /dev/null 2>&1 \
        && die "a model named '$tag' already exists in $RANS/checkpoints. Choose another name."
    echo "=== [$(date '+%F %T')] training $tag (5 networks)"
    ( cd "$RANS" && "$PY" train_forecast.py --data-dir data_transitions_v4 --transitions --scenarios "$SCEN" \
        --tag "$tag" --z 1.6 --c-offset 400 --open-flags --pad-prob 0.9 --tau --iters 40000 ${@+"$@"} ) \
        || die "the training failed (message above)"
    echo "=== [$(date '+%F %T')] training finished: $RANS/checkpoints/$tag"
}

cmd_test() {
    local tag="${1:-}"
    need_tag "$tag" test
    need_python
    ls "$RANS/checkpoints/$tag"/member*.pth > /dev/null 2>&1 \
        || die "no model named '$tag' in $RANS/checkpoints. Train it first: bash pipeline.sh train $tag"
    need_files "$TRANS" "bash pipeline.sh transitions all"
    cd "$RANS"
    echo "=== [$(date '+%F %T')] test: history change"
    "$PY" eval_history_change.py --ckpt "checkpoints/$tag" --data-dir data_transitions_v4 --scenarios "$SCEN" \
        || die "eval_history_change.py failed (message above)"
    echo "=== [$(date '+%F %T')] test: CO2 solver"
    "$PY" test_fv_cons.py || die "test_fv_cons.py failed (message above)"
    echo "=== [$(date '+%F %T')] test: forecast code"
    "$PY" test_forecast.py || die "test_forecast.py failed (message above)"
    echo "=== [$(date '+%F %T')] tests finished"
}

cmd_sensor() {
    local tag="${1:-}"
    need_tag "$tag" sensor
    shift
    need_python; gpu_hint
    need_files "$TRANS" "bash pipeline.sh transitions all"
    ls "$SENS/checkpoints/$tag"/member*.pth > /dev/null 2>&1 \
        && die "a sensor model named '$tag' already exists in $SENS/checkpoints. Choose another name."
    cd "$SENS"
    echo "=== [$(date '+%F %T')] training sensor model $tag"
    "$PY" train_sensor.py --data-dir "$TRANS" --transitions --scenarios "$SCEN" --tag "$tag" --noise 10 --virtual 1 ${@+"$@"} \
        || die "train_sensor.py failed (message above)"
    echo "=== [$(date '+%F %T')] diagnosis and warning test"
    "$PY" diagnose_sensor.py --data-dir "$TRANS" --transitions --scenarios "$SCEN" --tag "$tag" \
        || die "diagnose_sensor.py failed (message above)"
    echo "=== [$(date '+%F %T')] sensor model finished: $SENS/checkpoints/$tag"
}

cmd_realmodel() {
    local tag="${1:-st_real6g}"
    need_tag "$tag" realmodel
    [ $# -eq 0 ] || shift
    need_python; gpu_hint
    need_files "$TRANS" "bash pipeline.sh transitions all"
    ls "$SENS/checkpoints/$tag"/member*.pth > /dev/null 2>&1 \
        && die "a sensor model named '$tag' already exists in $SENS/checkpoints. Choose another name."
    cd "$SENS"
    echo "=== [$(date '+%F %T')] training the model $tag for the six wall stations (20000 steps, 5 networks)"
    SENSOR_NO_DOORS=1 "$PY" train_sensor.py --data-dir "$TRANS" --scenarios "$SCEN" --transitions --iters 20000 --members 5 \
        --log-every 5000 --noise 10 --direction-blind --gain-sd 0.10 --offset-sd 15 --seed 0 --tag "$tag" ${@+"$@"} \
        || die "train_sensor.py failed (message above)"
    echo "=== [$(date '+%F %T')] model finished: $SENS/checkpoints/$tag. Next: bash pipeline.sh realdata <csv> <from> <to>"
}

cmd_realdata() {
    local csv="${1:-}" first="${2:-}" last="${3:-}" tag="${4:-st_real6g}"
    [ -n "$csv" ] && [ -n "$first" ] && [ -n "$last" ] \
        || die "usage: bash pipeline.sh realdata <csv file> <first date> <last date> [model name]   (dates like 2026-12-10)"
    need_python
    bash "$SENS/runs/real_replay.sh" "$csv" "$first" "$last" "$tag" || exit 1
}

CMD="${1:-help}"
[ $# -eq 0 ] || shift
case "$CMD" in
    help|-h|--help) usage ;;
    cores)       cmd_cores ;;
    list)        names ;;
    scenarios)   cmd_scenarios "$@" ;;
    airflow)     cmd_airflow "$@" ;;
    dataset)     cmd_dataset "$@" ;;
    transitions) cmd_transitions "$@" ;;
    train)       cmd_train "$@" ;;
    test)        cmd_test "$@" ;;
    sensor)      cmd_sensor "$@" ;;
    realmodel)   cmd_realmodel "$@" ;;
    realdata)    cmd_realdata "$@" ;;
    *) echo "pipeline.sh: unknown command '$CMD'" >&2; usage >&2; exit 2 ;;
esac
