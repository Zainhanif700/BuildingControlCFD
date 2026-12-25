# Shows the progress of runs/run_real_correct.sh in plain words (used by real_replay.sh and real_day_pictures.sh).
# It reads the important lines of run_real_correct.sh from the standard input and prints, for every day, a line when the day
# starts and a line when it is finished, with the time that day took (measured) and an estimate of the time left
# (the average time of the finished days times the days still to do).
# Usage: ... | progress_lines <number of days> [once]
#        once: the run goes over a single day that is run twice (run_real_correct.sh wants two dates); show it once.
progress_lines() {
    local total="$1" once="${2:-}" start dstart now el avg left idx fin=0 line msg
    start=$(date +%s); dstart=$start
    while IFS= read -r line; do
        case "$line" in
            "=== "*)
                [ "$once" = once ] && [ "$fin" -ge 1 ] && continue
                idx=$((fin + 1)); [ "$idx" -gt "$total" ] && idx="$total"
                dstart=$(date +%s)
                echo "Day ${line#=== } ($idx of $total): forecasting ..."
                ;;
            *"forecast times between"*)
                [ "$once" = once ] && [ "$fin" -ge 1 ] && continue
                set -- $line
                now=$(date +%s); el=$((now - dstart)); fin=$((fin + 1))
                msg="  finished in $((el / 60)) min $((el % 60)) s: $1 forecasts, one every 30 s from $6 to $9 UTC; ${11#\(} times skipped (not enough sensor data)"
                if [ "$fin" -lt "$total" ]; then
                    avg=$(((now - start) / fin)); left=$((avg * (total - fin)))
                    msg="$msg. Estimated time left: $((left / 60)) min $((left % 60)) s (average of the finished days)"
                fi
                echo "$msg"
                ;;
            *)
                echo "$line"
                ;;
        esac
    done
}
