# DELTA — Physical Intelligence Lab

> **Demonstration tool.** The registered S1 benchmark decision is **NO-GO**: Delta did not beat the calibrated baseline, and this project makes no research claim. The decision is recorded in [results/registered/gates.json](results/registered/gates.json).


## Install

From this directory:

```
py -3.14 -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m pip install -r requirements-lab.txt
```

NumPy, SciPy, Matplotlib, and PyTorch come from the existing Python 3.14 installation. Do not reinstall PyTorch into this environment.

## Run the application

```
run_demo.bat
```

The lab listens on http://127.0.0.1:8501.

## Reproduce the experiments

```
run_benchmark.bat
```

This runs the analytical rank checks, calibration on seeds 0–7, and the S1 test on seeds 100–129. Tables, per-seed rows, and figures are written under `results/`.

## Tests

```
.\.venv\Scripts\python.exe -m pytest
```

## Screenshots

![Running comparison, disturbance observer against fixed nominal](docs/screenshots/02_running_comparison.png)

![Controller comparison challenge, disturbance observer against Delta](docs/screenshots/05_controller_challenge.png)

![Motor effectiveness loss](docs/screenshots/17_motor_scenario.png)

![Registered benchmark page, NO-GO](docs/screenshots/14_registered_benchmark.png)
