# Sensor code (classroom 1-130)

Code for the forecast with the real sensor stations (CO2 at 8 stations: the windows W2 to W7 and both doors; W1 and W8
have no station). Most of it runs on simulated sensor data in the format of the sensor server. The test on real readings is
described at the end.

## Files
| File | What it does |
|---|---|
| `stations.py` | The 8 stations (names and the positions from the station list of the sensor server), the windows without a station (W1, W8), and the virtual stations used for the "what if a sensor stood in the middle" tests. |
| `synthetic.py` | Makes sensor data in the format of the sensor server from one simulation file (with noise). |
| `readers.py` | Reads sensor data: server CSV export, old CSV dump, database (the database reader is not tested). |
| `mapper.py` | Turns sensor records into the model input: 12 CO2 values per station (6 min), window speeds, door states. |
| `sensor_model.py` | The forecast model that only sees the station values (and options such as the physics token). |
| `train_sensor.py` | Trains it (5 members by default). |
| `diagnose_sensor.py` | Errors per scenario, error in ppm, the warning test, error by time. |
| `demo_chain.py` | The whole path: sensor file, reader, mapper, trained model, forecast, compared with the simulation. |
| `sensor_forecast.py` | Forecast at any point of the room from a sensor file (input: the last 6 min of the 8 stations; output: the next 3 min); makes one overview image. |
| `sensor_overview.py` | Overview image for a trained sensor model on one test setting (maps, seating-area average, one point). |
| `warning_rules.py` | Found cases and false alarms for other warning rules (no training; uses trained sensor models). |
| `lecture_demo.py` | A synthetic lecture (420 ppm start, students come and go) through the whole chain, with the warning. |
| `diagnose_position.py` | How well a place in the room tells the average CO2 of the seating area (why one place gives no gain). |
| `test_sensors.py` | Small tests with fake data. They run on a CPU in a few minutes. |
| `real_check.py` | Replays real sensor data: for every 30 s the model reads the last 6 minutes of the stations and forecasts the next 3 minutes. Saves the forecasts of each day. |
| `real_warn.py` | Warning test on the saved forecasts of real days: events found, false alarms, warning time. Takes seconds, no model is run. |
| `real_metrics.py` | RMSE, MAE and the confusion matrix of the warning on real days. |
| `real_metrics_more.py` | More measures on real days: bias, skill compared with "stays as it is", error of each step, bootstrap range, precision, recall, F1, CSI and the precision-recall curves. |
| `real_same_rows.py` | Keeps only the forecast times that two replays have in common (for the 6 and 15 minute models). |
| `plot_real_zoom.py` | Picture of one rise with the three forecasts (trend, model, mixed). |
| `plot_real_day.py` | Picture of a whole day with the lectures of room 1-130. |
| `plot_real_events.py`, `plot_real_example.py` | Pictures of the events and examples of real days. |
| `runs/real_history15.sh`, `runs/real_history15_same.sh` | Test of a longer station history: the model gets 15 minutes instead of 6, and the two are counted on the same forecast times. |
| `runs/run_*.sh` | The test series I ran (each script says what it does in its first lines; start them as `bash runs/run_final.sh <data dir> <scenario file>`). |

## Quick start
```
python test_sensors.py
python train_sensor.py --data-dir <data_transitions dir> --transitions --scenarios <scenarios_v4.txt> --tag my_run
python diagnose_sensor.py --data-dir <data_transitions dir> --transitions --scenarios <scenarios_v4.txt> --tag my_run
```
The data files and the trained models are not in the repository (they are large). The scenario file is
`experiments/gnot_openfoam_rans/scenarios_v4.txt`. The dataset with the all-openings scenarios is made with
`experiments/co2_sampling/run_full_case.sh` (OpenFOAM with a save every second, then my CO2 solver).

## Test of the warning on real sensor data
Step 8 of the guide `experiments/gnot_openfoam_rans/README.md` has the short version (the model and the warning table). Here
are all the options, the pictures and the error measures. Commands 1 to 3 start in the project folder, command 4 starts here.

**The data file.** It is a CSV export of the sensor server, with the columns `time` (UTC), `room_id`, `station_id`,
`scd41_co2_ppm`, `scd41_temperature_c`, `scd41_humidity_pct`, `pav1015v_velocity_m_s`, `vl53l1x_distance_mm` and
`battery_voltage_mv`. The 13 days of the thesis (20 and 21 Nov, 2 to 12 Dec 2026) are in the repository:
`real_data/sensor_thesis_days.csv` (from the project folder: `experiments/sensors/real_data/sensor_thesis_days.csv`). For another
export, put it anywhere outside the project folder and give its path in the commands. Days that are not in the file are
skipped. All times are UTC (local time is UTC + 1 in winter).

**1. Model for the six wall stations, once (GPU).** It needs the files of step 4 of the guide.
```
bash pipeline.sh realmodel [name]
```
The default name is `st_real6g`. A name that exists is refused. For another name, add `--model <name>` to the commands below.

**2. Warning table.** For every day, the model gets the last 6 minutes of the six wall stations and forecasts the next
3 minutes, every 30 s between 06:00 and 18:00 UTC.
```
bash pipeline.sh realdata <csv file> <first date> <last date> [--limits 700 800] [--model name]
```
It prints the events, the found ones, the false alarms and the warning time for 700, 800 and 1000 ppm (or the limits you
give), for the trend, the model and the average of both. The day files (one `.npz` and one `.txt` per day, and `warnings.txt`)
are in `~/real_layout/correct_auto_<model>_replay_<first>_<last>/`. The same command also draws one picture per day and limit
(700 and 800 ppm, or the limits you give) into the folder `pictures` there, and prints how to read the table and the pictures.
Details are in the first lines of `runs/real_replay.sh`.

**3. One picture per day.** The same forecasts, until 18:15 UTC (19:15 local time).
```
bash experiments/sensors/runs/real_day_pictures.sh <csv file> --days "<dates>" --limits 700 800 --folder <name> [--model name] [--plot-only]
```
Black is the measured CO2, blue is the forecast made 3 minutes earlier. Green is a warning in time, orange a false alarm,
a red cross a limit reached without a warning. The grey and purple blocks are the lectures and teaching periods of the
timetable of winter semester 2026/27 (status 20 Nov 2026), written in `plot_real_day.py`.
- `--days`: the dates in quotes. Without it, the 13 days of the thesis.
- `--folder`: the name of the run. The forecasts go to `~/real_layout/correct_auto_<model>_<name>/` and the pictures to
  `~/real_layout/day_pictures_<model>_<name>/` (`day_<date>_<limit>.png`, and `all_days_<limit>.png` for up to 8 days). A run
  with another name does not delete an earlier one.
- `--plot-only`: draws the pictures again from the forecasts of an earlier run. No GPU, a few seconds.

**4. Error of the forecast.** It makes no new forecast. It reads the day files of step 2 or 3.
```
python real_metrics_more.py <day files> --limits 700 800 1000
```
For example `~/real_layout/correct_auto_st_real6g_replay_2026-11-20_2026-12-12/20*.npz`. It compares persistence (the CO2
stays as it is), the trend, the model and the average of model and trend, for the mean CO2 of the wall stations. It prints
six parts: (1) RMSE, MAE, bias and skill against persistence, for all 6 steps and for 3 minutes ahead; (2) the RMSE of each
step; (3) the RMSE with a range from 2000 draws of the days (95 % of the draws); (4) the warning per forecast time
(precision, recall, F1); (5) the same for margins from -50 to 100 ppm; (6) the events, as in the table of step 2.

## Results
The results are in Chapter 7 of the thesis: simulated data in Sections 7.7 to 7.9, real readings in Sections 7.10 to 7.12.
The tests in `runs/run_*.sh` give the numbers.
