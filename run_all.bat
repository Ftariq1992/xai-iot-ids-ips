@echo off
REM Windows: double-click this file, or run it from a terminal in this folder.
setlocal enabledelayedexpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if not exist logs mkdir logs

echo === 1/3 Checking environment and dataset paths ===
python defence_pipeline.py --stage check || goto :fail

echo === 2/3 Quick smoke test (a few minutes) ===
for %%S in (cic_main cic_diag cic_xai ton_main ton_xai) do (
  echo   quick %%S
  python defence_pipeline.py --stage %%S --quick --out quick_results > logs\quick_%%S.log 2>&1 || goto :fail
)

echo === 3/3 Full run (several hours - keep the laptop plugged in and awake) ===
for %%S in (corpus cic_main cic_diag cic_xai ton_main ton_xai) do (
  echo   [%%S] started !date! !time!
  python defence_pipeline.py --stage %%S > logs\%%S.log 2>&1 || goto :fail
  echo   [%%S] finished !date! !time!
)
echo.
echo All stages finished. Results are in defence_results\ - send the summary.txt file from each stage folder.
pause
goto :eof

:fail
echo.
echo A step failed. Open the newest file in the logs folder and send its last 30 lines.
pause
exit /b 1
