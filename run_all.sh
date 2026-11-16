#!/usr/bin/env bash
# macOS / Linux:  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p logs
PY=python3; command -v python3 >/dev/null || PY=python
KEEP_AWAKE=""
# Keep the machine awake while a stage runs, but only use a helper that actually works here
if command -v caffeinate >/dev/null 2>&1 && caffeinate -i true 2>/dev/null; then KEEP_AWAKE="caffeinate -i"   # macOS
elif command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep true 2>/dev/null; then KEEP_AWAKE="systemd-inhibit --what=sleep"   # Linux
fi
[ -z "$KEEP_AWAKE" ] && echo "Note: could not enable keep-awake automatically - disable sleep in your system settings."

fail() { echo; echo "A step failed. Send the last 30 lines of the newest file in logs/."; exit 1; }
trap fail ERR

echo "=== 1/3 Checking environment and dataset paths ==="
$PY defence_pipeline.py --stage check

echo "=== 2/3 Quick smoke test (a few minutes) ==="
for s in cic_main cic_diag cic_xai ton_main ton_xai; do
  echo "  quick $s"; $PY defence_pipeline.py --stage "$s" --quick --out quick_results > "logs/quick_$s.log" 2>&1
done

echo "=== 3/3 Full run (several hours - keep the laptop plugged in) ==="
for s in corpus cic_main cic_diag cic_xai ton_main ton_xai; do
  echo "  [$s] started $(date '+%H:%M')"
  $KEEP_AWAKE $PY defence_pipeline.py --stage "$s" > "logs/$s.log" 2>&1
  echo "  [$s] finished $(date '+%H:%M')"
done
echo; echo "All stages finished. Results are in defence_results/ - send the summary.txt file from each stage folder."
