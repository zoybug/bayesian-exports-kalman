@echo off
REM Full local train (plots + holdout). Run from CMD in this folder:
REM   train_local.bat
REM   train_local.bat 8000 4 cuda
REM Args: [ADVI_STEPS] [HOLDOUT_LAST_YEARS] [DEVICE cpu|cuda]
setlocal
cd /d "%~dp0"

set "ADVI_STEPS=50000"
set "HOLDOUT=4"
set "DEVICE=cpu"

if not "%~1"=="" set "ADVI_STEPS=%~1"
if not "%~2"=="" set "HOLDOUT=%~2"
if not "%~3"=="" set "DEVICE=%~3"

echo === 1/2 Full pipeline (BNN + BNN-Kalman^) ADVI=%ADVI_STEPS% device=%DEVICE% ===
python run.py --mode both --advi-steps %ADVI_STEPS% --no-progress --device %DEVICE%
if errorlevel 1 exit /b 1

echo.
echo === 2/2 Holdout metrics ===
python holdout_eval.py --holdout-last-years %HOLDOUT% --advi-steps %ADVI_STEPS% --no-progress --device %DEVICE%
if errorlevel 1 exit /b 1

echo.
echo Done. See results\
endlocal
