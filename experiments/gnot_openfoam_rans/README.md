# Step-by-step guide: from the room to the forecast

## Start: get the project and open a terminal in it

The terminal must be in the project folder (the folder that contains `README.md`). This is the only `cd` you need.

```bash
git clone https://github.com/Zainhanif700/BuildingControlCFD.git
cd BuildingControlCFD
```

---

## Install the Python packages (once)

```bash
python3 -m venv ~/venv-cfd
source ~/venv-cfd/bin/activate
bash experiments/gnot_openfoam_rans/setup_env.sh
```

Should print **python OK**. It also prints **OpenFOAM OK**, or "OpenFOAM not found yet". OpenFOAM is only needed for step 2.

---

## If OpenFOAM is not found, install it (once)

Run the line for your system, then run the check again.

Linux, no admin rights needed (installs into your home folder, downloads from the internet):

```bash
bash experiments/co2_sampling/server_run.sh setup
```

Mac with Homebrew:

```bash
brew install gerlero/openfoam/openfoam@2412
```

Docker (builds an image with OpenFOAM v2412):

```bash
docker build -t classroom-cfd .
```

Check again:

```bash
bash experiments/gnot_openfoam_rans/setup_env.sh
```

Should now print **OpenFOAM OK**. If it still says not found, tell the scripts where OpenFOAM is and check again:

```bash
export FOAM_BASHRC=<OpenFOAM folder>/etc/bashrc
bash experiments/gnot_openfoam_rans/setup_env.sh
```

---

## Choose what you want to do

### Quick test

Nothing is trained, no OpenFOAM. The 5 trained networks forecast one test scenario (N14).

```bash
bash experiments/gnot_openfoam_rans/run_demo.sh forecast
```

Prints the error of this one scenario and saves `demo_forecast.png`.

### Full chain

From the room to the forecast: steps 1 to 7. Each step can be started alone. Step 8 is optional: it tests the sensor model on real sensor data.

If you already have the folder `data_transitions_v4`, put it into `experiments/gnot_openfoam_rans/` and start at step 5.

> **Long steps** (all scenarios of steps 2 and 3, and the training): start them inside tmux, so they keep running when you close the terminal or the connection drops.
>
> ```bash
> tmux new -s cfd
> ```
>
> Run the step command inside it. Leave tmux with Ctrl+B, then D. Come back later with:
>
> ```bash
> tmux attach -t cfd
> ```
>
> Without tmux: add `nohup` in front and `> run.log 2>&1 &` at the end, and follow the log with `tail -f run.log`.

---

## Step 1: Scenarios

One scenario = one combination of open windows and doors. The file with 68 scenarios is already in the project. These two commands are optional.

Show the names of all scenarios:

```bash
bash pipeline.sh list
```

Make a new scenario set (overwrites `scenarios_v4.txt`):

```bash
bash pipeline.sh scenarios --yes
```

---

## Step 2: Airflow with OpenFOAM

Each scenario runs in two parts. The first part simulates 0 to 150 s and saves the flow every second. The second part starts by itself at 150 s and runs to 600 s, saving every 10 s. Each part ends with `reconstructPar`, which merges the results of the cores.

First ask how many CPU cores this computer has. The same command works on Linux and Mac.

```bash
bash pipeline.sh cores
```

Prints for example: **This computer has 6 CPU cores. A good number for --cores is up to 4 (this leaves 2 cores free).**

### One scenario

Name = N01, cores = 4 (use your own name and number):

```bash
bash pipeline.sh airflow N01 --cores 4
```

Writes the folder `experiments/co2_sampling/cases/N01ws1_dx0.08/` and the log `experiments/co2_sampling/cases/N01ws1_dx0.08.log`. The file `done` in the folder means it finished. A finished scenario is skipped if you start again.

**Check this run.** Open a second terminal in the project folder, so the run keeps going in the first one.

Which part of the run is it in? The log has one line with the time for each stage (mesh, solver, reconstructPar, done):

```bash
grep -E "^\[" experiments/co2_sampling/cases/N01ws1_dx0.08.log
```

How far is the simulation? This prints the last simulated time in seconds. For the second part of the run (150 to 600 s) use `log.pimpleFoam.cont` instead of `log.pimpleFoam`:

```bash
grep "^Time =" experiments/co2_sampling/cases/N01ws1_dx0.08/log.pimpleFoam | tail -n 1
```

When did each log file of the scenario change last? The newest file shows the stage the run is in now:

```bash
ls -lt experiments/co2_sampling/cases/N01ws1_dx0.08/log.*
```

### All 68 scenarios

One after the other, 4 cores each (use your own number):

```bash
bash pipeline.sh airflow all --cores 4
```

Writes one folder and one log per scenario in `experiments/co2_sampling/cases/`, named like the ones above. The file `done` in a folder means this scenario finished. A finished scenario is skipped if you start again. The run time depends on your computer.

**Check this run.** Open a second terminal in the project folder, so the run keeps going in the first one. The scenarios run one after the other, so you do not need a name: the log that changed last belongs to the scenario that runs now.

How many scenarios are finished?

```bash
ls experiments/co2_sampling/cases/*/done 2>/dev/null | wc -l
```

How many scenarios have started? The difference to the number above is how many run now (or stopped with an error):

```bash
ls -d experiments/co2_sampling/cases/*/ | wc -l
```

Which scenario runs now, and which part of its run is it in? The first command prints the name of the log that changed last. The second prints the stage lines of this log:

```bash
ls -t experiments/co2_sampling/cases/*.log | head -n 1
grep -E "^\[" $(ls -t experiments/co2_sampling/cases/*.log | head -n 1)
```

If you started several scenarios yourself at the same time, each one has its own log. This lists them, the one that changed last on top:

```bash
ls -lt experiments/co2_sampling/cases/*.log
```

To look closer at one scenario, use the three commands of "One scenario" with its name.

### Which OpenFOAM program is running now

For one scenario and for all scenarios. This shows the process number, the time it has been running, the CPU use and the program. The solver appears once for each core:

```bash
ps -axo pid,etime,pcpu,command | grep -E "[b]lockMesh|[d]ecomposePar|[p]impleFoam|[r]econstructPar"
```

The solver uses all the cores you gave it. The merge at the end of each part (`reconstructPar`) uses one core, so it is normal when only one core is busy for a while.

### If the run stops without a message

Start it again with `TRACE=1` in front. The log then shows every command with the time and the line.

```bash
TRACE=1 bash pipeline.sh airflow N01 --cores 4
```

---

## Step 3: CO2 dataset (GPU)

Start it when step 2 has finished for all scenarios. A finished scenario has the file `done` in its folder.

Builds the CO2 of each scenario. It makes only the dataset files, not the transition files yet: a transition file needs the dataset file of another scenario (its partner, chosen from all 68), so all dataset files must exist first.

```bash
bash pipeline.sh dataset all
```

Writes `experiments/gnot_openfoam_rans/data_v4/<name>.npz`. One scenario: `bash pipeline.sh dataset N01`

A scenario whose dataset file exists is skipped. If the run stops, start the same command again.

**Check this run.** Open a second terminal in the project folder, so the run keeps going in the first one. How many dataset files exist? The run is finished when the number is 68:

```bash
ls experiments/gnot_openfoam_rans/data_v4/*.npz 2>/dev/null | wc -l
```

---

## Step 4: Transition files (GPU)

Start it when step 3 has finished for all scenarios.

```bash
bash pipeline.sh transitions all
```

Writes `experiments/gnot_openfoam_rans/data_transitions_v4/<name>.npz`

---

## Step 5: Training of the forecast model (GPU)

Trains 5 networks. **my_model** is the name you give your model; a name that exists is refused.

```bash
bash pipeline.sh train my_model
```

Writes `experiments/gnot_openfoam_rans/checkpoints/my_model/` and prints the test error.

---

## Step 6: Testing

Use the same model name as in step 5.

```bash
bash pipeline.sh test my_model
```

Prints the errors; the solver test ends with **ALL PASSED**.

---

## Step 7: Sensor model and warning (GPU)

```bash
bash pipeline.sh sensor my_sensor
```

Writes `experiments/sensors/checkpoints/my_sensor/`, then prints the errors and the warning test.

---

## Step 8: Test on real sensor data (optional, GPU)

Tests the model on real measurements of the sensor stations. The data of the 13 days of the thesis is in `experiments/sensors/real_data/sensor_thesis_days.csv`. For another export of the sensor server, put the CSV file anywhere outside the project folder and use its path.

Make the sensor model once (needs step 4):

```bash
bash pipeline.sh realmodel
```

Forecast the days and check the warning:

```bash
bash pipeline.sh realdata experiments/sensors/real_data/sensor_thesis_days.csv 2026-11-20 2026-12-12
```

The two dates are the first and the last day to test (here 20 Nov to 12 Dec 2026). Days that are not in the file are skipped.

It prints a table with the events, the found ones and the false alarms for the limits 700, 800 and 1000 ppm (CO2), explains how to read it, and draws one picture per day (the folder is printed at the end). To test only some limits, add them at the end, for one limit or more, for example:

```bash
bash pipeline.sh realdata experiments/sensors/real_data/sensor_thesis_days.csv 2026-11-20 2026-12-12 --limits 800
```

Pictures of the days and error measures are explained in [the sensors README](../sensors/README.md).

---

## More ways to run the OpenFOAM simulations

Step 2 is the longest step. If you want to run it on another machine, in Docker or on a SLURM cluster, or run many quick tests
at once, read [README_batch.md](README_batch.md). It has one table with the command for each of these cases.
