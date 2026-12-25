# Shows the progress of runs/run_real_correct.sh in plain words (used by real_replay.sh and real_day_pictures.sh).
# run_real_correct.sh makes the forecasts of a day first and prints the lines of that day afterwards ("=== <date>" and the
# line with the number of forecasts). So the time of a day is the time since the previous day was finished.
# For every finished day this prints one line with the time it took (measured) and an estimate of the time left
# (the average time of the finished days times the days still to do). The next day is announced when the day before is finished.
# Usage: ... | progress_lines <number of days> <once|-> <dates, separated by spaces>
#        once: a single day that is run twice (run_real_correct.sh wants two dates); show it once. Use - otherwise.
progress_lines() {
    local total="$1" once="$2" dates=($3) start dstart now el avg left fin=0 line msg cur="" pending=0
    start=$(date +%s); dstart=$start
    [ "${#dates[@]}" -ge 1 ] && echo "Day ${dates[0]} (1 of $total): forecasting ..."
    while IFS= read -r line; do
        case "$line" in
            "=== "*)
                if [ "$pending" = 1 ]; then echo "Day $cur ($fin of $total): no forecasts (see the lines below)"; pending=0; fi
                [ "$once" = once ] && [ "$fin" -ge 1 ] && { cur=""; continue; }
                cur="${line#=== }"; fin=$((fin + 1)); pending=1
                now=$(date +%s); el=$((now - dstart)); dstart=$now
                ;;
            *"forecast times between"*)
                [ -n "$cur" ] || continue
                set -- $line
                msg="Day $cur ($fin of $total) finished in $((el / 60)) min $((el % 60)) s: $1 forecasts, one every 30 s from $6 to $9 UTC; ${11#\(} times skipped (not enough sensor data)"
                pending=0
                if [ "$fin" -lt "$total" ]; then
                    avg=$(((now - start) / fin)); left=$((avg * (total - fin)))
                    msg="$msg. Estimated time left: $((left / 60)) min $((left % 60)) s (average of the finished days)"
                fi
                echo "$msg"
                if [ "$fin" -lt "$total" ] && [ "${#dates[@]}" -gt "$fin" ]; then
                    echo "Day ${dates[$fin]} ($((fin + 1)) of $total): forecasting ..."
                fi
                ;;
            *"no forecast"*)
                echo "$line"
                if [ "$pending" = 1 ]; then
                    echo "Day $cur ($fin of $total) finished in $((el / 60)) min $((el % 60)) s: no forecasts for this day"
                    pending=0
                    if [ "$fin" -lt "$total" ] && [ "${#dates[@]}" -gt "$fin" ]; then
                        echo "Day ${dates[$fin]} ($((fin + 1)) of $total): forecasting ..."
                    fi
                fi
                ;;
            *)
                echo "$line"
                ;;
        esac
    done
    if [ "$pending" = 1 ]; then echo "Day $cur ($fin of $total): no forecasts (see the lines above)"; fi
}
