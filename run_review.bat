@echo off
REM Windows: run_review.bat   (add "quick" for a smoke test: run_review.bat quick)
REM Runs the analyses requested by the pre-submission review. Needs cic_main and ton_main results already in defence_results.
setlocal enabledelayedexpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if not exist logs mkdir logs
set EXTRA=
set STAGES=review_extras cic_window_files neto
if /i "%1"=="quick" (
  set EXTRA=--quick --out quick_results
  set STAGES=cic_main ton_main review_extras
)
type nul > logs\failed_review.txt
for %%S in (%STAGES%) do (
  echo   [%%S] started !time!
  python defence_pipeline.py --stage %%S !EXTRA! > logs\review_%%S.log 2>&1
  if errorlevel 1 (
    echo   [%%S] FAILED - see logs\review_%%S.log
    echo %%S>> logs\failed_review.txt
  ) else (
    echo   [%%S] finished !time!
  )
)
echo.
for %%A in (logs\failed_review.txt) do if %%~zA gtr 0 (echo Some stages failed - send the last 30 lines of their logs.) else (echo All stages finished. Send defence_results\review_extras\summary.txt and the other summary.txt files.)
pause
