@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.14 -m venv .venv --system-site-packages
  .venv\Scripts\python.exe -m pip install -e . --no-deps
  .venv\Scripts\python.exe -m pip install -r requirements-lab.txt
)
.venv\Scripts\python.exe -c "import mujoco, streamlit, plotly" 2>nul || .venv\Scripts\python.exe -m pip install -r requirements-lab.txt
echo DELTA Physical AI Lab: http://127.0.0.1:8501
start "" http://127.0.0.1:8501
.venv\Scripts\python.exe -m streamlit run app\lab.py --server.address 127.0.0.1 --server.port 8501
