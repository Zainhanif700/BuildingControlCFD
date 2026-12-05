# More ways to run the OpenFOAM simulations: other machine, Docker, SLURM

*Updated 2026-12-05.*

**Purpose:** this page shows how to run the OpenFOAM airflow simulations (step 2 of the guide) when the normal command is not
enough: on another machine, in Docker, on a SLURM cluster, and as quick tests of many scenarios. The normal way, on your own
computer, is in the [step-by-step guide](README.md).

Every command starts in the **project folder** (the folder that contains the main `README.md`).

## What do you want to do?

| I want to | Command |
|---|---|
| check that OpenFOAM works (20 s of flow) | `bash experiments/gnot_openfoam_rans/run_demo.sh openfoam` |
| run one scenario (N01) on this computer, with 4 cores | `bash pipeline.sh airflow N01 --cores 4` |
| run all 68 scenarios on this computer, with 4 cores each | `bash pipeline.sh airflow all --cores 4` |
| install OpenFOAM and Python on another machine (once) | `bash experiments/co2_sampling/server_run.sh setup` |
| run the scenarios A01, A02 and A03 on that machine, with 4 cores each | `bash experiments/co2_sampling/server_run.sh run 4 A01 A02 A03` |
| run 20 quick-test scenarios at the same time, with 1 core each | `bash experiments/gnot_openfoam_rans/run_batch.sh scenarios_v2.txt 20 1` |

The rows about `pipeline.sh` are explained in the [step-by-step guide](README.md), step 2. The sections below explain the
last three rows.

## Check that OpenFOAM works

It runs scenario N01 for 20 s of flow on 4 cores. On our lab PC it took about 10 minutes. More cores: `NP=8` in front.

```bash
bash experiments/gnot_openfoam_rans/run_demo.sh openfoam
```

## Another machine

`server_run.sh` installs OpenFOAM v2412 and Python into the home folder of the machine, and then runs a list of scenarios one
after the other at low priority. The first lines of the script say how to remove everything again.

```bash
bash experiments/co2_sampling/server_run.sh setup
bash experiments/co2_sampling/server_run.sh run 4 A01 A02 A03
```

`4` is the number of cores for each scenario. After that, `experiments/co2_sampling/collect_v4.sh` can copy the finished cases from
several machines and build the CO₂ files (see [co2_sampling/README.md](../co2_sampling/README.md)).

## Docker

The image has OpenFOAM v2412 and the Python packages. The project folder is mounted, so all results stay on your computer. The
container only runs OpenFOAM. The CO₂ data and the training run afterwards outside the container, with the GPU version of PyTorch.
Build the image once:

```bash
docker build -t classroom-cfd .
```

The 20 s quick test in the container. We used this image for the 20 s tests of all 28 scenarios on the DGX Spark:

```bash
docker run --rm --user "$(id -u):$(id -g)" --shm-size=2g -v "$PWD":/work -e T_END=20 classroom-cfd bash run_batch.sh scenarios_v2.txt 1 4 N01
```

## SLURM

One job per scenario, 8 at a time. The resources are at the top of `slurm_batch.sh`. This script uses `run_batch.sh`, so it is
meant for quick tests.

```bash
cd experiments/gnot_openfoam_rans
mkdir -p logs
sbatch --array=1-$(grep -v '^#' scenarios_v2.txt | awk 'NF' | wc -l)%8 slurm_batch.sh scenarios_v2.txt
```

A finished scenario gets a file `done` in its case folder and is skipped if you start again. Each scenario has its log in
`logs/cases/<name>.log`.

## Quick tests

`run_batch.sh` runs many scenarios at once. It saves the flow only every 10 s. With that, my CO₂ differed from OpenFOAM's CO₂
by up to 45 % in fast cases, so it is for quick tests and not for new data. For new data use `pipeline.sh airflow` (it saves
every second for the first 150 s).

The arguments are: the scenario file, how many cases run at the same time, and the cores for each case. This runs 20 cases at
the same time with 1 core each:

```bash
nohup bash experiments/gnot_openfoam_rans/run_batch.sh scenarios_v2.txt 20 1 > batch.log 2>&1 &
```

One scenario per core gives the most output. Several cores per case only help when there are fewer scenarios than cores.

## Run time and disk

Measured on our lab PC: one scenario took 15 to 90 hours on one core, depending on the window speeds (faster air needs smaller time
steps). With 4 cores it ran 2.7 times faster. A finished case needs about 2 to 4 GB. On your computer the numbers will differ.

## Why OpenFOAM runs on the CPU

OpenFOAM is sped up by splitting the mesh over more CPU cores. There are add-ons that move only the pressure solver to the GPU
(PETSc4FOAM, AmgX, Ginkgo/OGL), but they must be built separately, and the reported gain for the whole simulation is small. More
cores per case is the simpler way. The GPU is used later, for the CO₂ data and the training.

If a run stops without a message, start it again with `TRACE=1` in front. The log then shows every command with the time and
the line.
