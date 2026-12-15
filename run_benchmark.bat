@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.14 -m venv .venv --system-site-packages
  .venv\Scripts\python.exe -m pip install -e . --no-deps
  .venv\Scripts\python.exe -m pip install -r requirements-lab.txt
)
.venv\Scripts\python.exe -m experiments.run_benchmark
