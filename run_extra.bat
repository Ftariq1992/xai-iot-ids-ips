@echo off
REM Windows: run_extra.bat          (add "quick" for a smoke test: run_extra.bat quick)
setlocal enabledelayedexpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if not exist logs mkdir logs
set EXTRA=
set STAGES=ton_main manifest mapping_eval cic_natural cic_window cic_improve cic_loto cross_dataset xai_extra
if /i "%1"=="quick" (
  set EXTRA=--quick --out quick_results
  set STAGES=cic_main !STAGES!
)
type nul > logs\failed_stages.txt
for %%S in (%STAGES%) do (
  echo   [%%S] started !time!
  python defence_pipeline.py --stage %%S !EXTRA! > logs\extra_%%S.log 2>&1
  if errorlevel 1 (
    echo   [%%S] FAILED - see logs\extra_%%S.log
    echo %%S>> logs\failed_stages.txt
  ) else (
    echo   [%%S] finished !time!
  )
)
echo.
for %%A in (logs\failed_stages.txt) do if %%~zA gtr 0 (echo Some stages failed - send the last 30 lines of their logs.) else (echo All stages finished. Send the summary.txt file from each folder in defence_results\.)
pause
