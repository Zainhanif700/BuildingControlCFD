# CO₂ forecast for a classroom with a neural operator

Code of my Master's thesis · Version v2026-12-28 · [changelog](CHANGELOG.md) · [thesis (PDF)](thesis/Thesis.pdf)

In winter, opening the windows lowers the CO₂ in a classroom, but it costs heating energy. This code forecasts the CO₂ of
classroom 1-130 for the **next 3 minutes**, from the CO₂ of the last 6 minutes.

The forecast model is a neural operator (GNOT): a neural network that learns from CFD simulations of the room. I run the
simulations with OpenFOAM. The method follows Bian & Shi (2025) ([arXiv:2504.21243](https://arxiv.org/abs/2504.21243)),
who used it for a classroom with ceiling vents.

![From the room to the forecast](thesis/Figures/pipeline.png)

## Results

Error on 16 test scenarios that the model never saw in training. "Paper" is the definition of the paper (with the 400 ppm of
the outdoor air). "Strict" counts only the CO₂ above the outdoor level. The sensor model in this table was tested with
simulated sensor data. The test on real readings is below the table.

| Model | Paper | Strict |
|---|---|---|
| Published code of Bian & Shi, on their data | 11.46 % (publication: 10.90 %) | 29.8 % |
| **My forecast model for classroom 1-130** | **0.14 %** | **0.40 %** |
| The CO₂ stays as it is now | 0.44 % | 1.77 % |
| My sensor model, which sees 9 sensor stations only | 4.1 % | 22.8 % |

The warning of the sensor model finds 54 of 58 cases (93 %) where the CO₂ in the seating area passes 700 ppm within the next
3 minutes, and 29 of 33 (88 %) at 800 ppm, with 6 and 0 false alarms. This is on simulated sensor data, every fourth sample
of the test scenarios.

## Test on real sensor readings

I also tested the sensor model on real readings of the six wall stations, on thirteen days (20 and 21 November and
2 to 12 December 2026). The model was trained with simulation data only. These numbers are measured on the real readings.
The warning uses the model forecast mixed with a simple trend forecast.

- At 3 minutes ahead, the RMSE of the mixed forecast is 17.92 ppm. The forecast "the CO₂ stays as it is now" has 22.38 ppm.
- The warning came before the limit was reached in 16 of 20 events at 700 ppm, 17 of 21 at 800 ppm and 8 of 9 at 1000 ppm.
  There were 2, 8 and 7 false alarms.

How to run it: [sensor README](experiments/sensors/README.md). The results are explained in Chapter 7 of the thesis.

## Quick test

Two short tests. Nothing is trained. Run the commands in the project folder (the folder with this `README.md`). The
[step-by-step guide](experiments/gnot_openfoam_rans/README.md) explains the same commands, and it also shows how to install
OpenFOAM if it is not found.

```bash
bash experiments/gnot_openfoam_rans/setup_env.sh            # once: installs the Python packages
bash experiments/gnot_openfoam_rans/run_demo.sh forecast    # forecast test, OpenFOAM is not needed
bash experiments/gnot_openfoam_rans/run_demo.sh openfoam    # OpenFOAM test, OpenFOAM v2412 is needed
```

- **Forecast test:** the 5 trained networks forecast one test scenario (N14) and print its error. The numbers are for this one
  scenario. They are not the results in the table above, which use all 16 test scenarios.
- **OpenFOAM test:** OpenFOAM runs scenario N01 for 20 s of flow on 4 cores, to check the OpenFOAM installation. It took about
  10 minutes on our lab PC (measured).

If a run stops without a message, put `TRACE=1` in front of the command. The log then shows every command with the time and
the line.

## Run everything yourself

The seven steps from the room to the forecast have one command each, for example `bash pipeline.sh airflow all --cores 4`.
How to install OpenFOAM and Python, and every step with its command, are in the
**[step-by-step guide](experiments/gnot_openfoam_rans/README.md)**:
scenarios, airflow with OpenFOAM, CO₂ data, training, testing, and the sensor model.
OpenFOAM v2412 is only needed for the airflow, and a GPU for the CO₂ data and the training. If you have the CO₂ files
`data_transitions_v4` (about 1 GB, I can send them), you can train and test the model without OpenFOAM.

## What is where

```
pipeline.sh                       one command for each step
experiments/gnot_openfoam_rans/   scenarios, CO₂ solver, forecast model, training, demo, the guide
experiments/co2_sampling/         airflow with OpenFOAM and the CO₂ dataset
experiments/sensors/              sensor model, warning and the test on real readings
experiments/pinn/  gpu_lbm/  openfoam_versions/   methods that were tested and not used
thesis/                           the thesis (LaTeX and PDF)
learning/ simulation/ control/ local/ scripts/    published code of Bian & Shi
```

The data files and the trained networks are large and are not in the repository, except the small `demo` folder.

## References

- Y. Bian, Y. Shi (2025). Data-driven operator learning for energy-efficient building control. arXiv:2504.21243.
- Z. Hao et al. (2023). GNOT: A general neural operator transformer for operator learning. ICML.

The dataset and code of Bian & Shi are for research use only. How to run their code: [`learning/README.md`](learning/README.md).
