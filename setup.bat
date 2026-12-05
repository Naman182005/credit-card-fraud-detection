@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" || (echo Python 3.11 or newer is required. & exit /b 1)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv || exit /b 1
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip || exit /b 1
"%VPY%" -m pip install -r requirements.txt || exit /b 1
for %%p in (xgboost lightgbm shap) do "%VPY%" -m pip install --only-binary=:all: %%p || echo Optional package %%p was not installed.
if not exist ".env" copy ".env.example" ".env" >nul
"%VPY%" -m scripts.init_database || exit /b 1
echo Setup complete. Next: train.bat, then run.bat
