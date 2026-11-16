#!/usr/bin/env bash
# macOS / Linux:  bash run_extra.sh          (add "quick" for a smoke test: bash run_extra.sh quick)
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p logs
PY=python3; command -v python3 >/dev/null || PY=python
KEEP_AWAKE=""
if command -v caffeinate >/dev/null 2>&1 && caffeinate -i true 2>/dev/null; then KEEP_AWAKE="caffeinate -i"
elif command -v systemd-inhibit >/dev/null 2>&1 && systemd-inhibit --what=sleep true 2>/dev/null; then KEEP_AWAKE="systemd-inhibit --what=sleep"
fi
EXTRA=""; STAGES="ton_main manifest mapping_eval cic_natural cic_window cic_improve cic_loto cross_dataset xai_extra"
if [ "${1:-}" = "quick" ]; then EXTRA="--quick --out quick_results"; STAGES="cic_main $STAGES"; fi
: > logs/failed_stages.txt
for s in $STAGES; do
  echo "  [$s] started $(date '+%H:%M')"
  if $KEEP_AWAKE $PY defence_pipeline.py --stage "$s" $EXTRA > "logs/extra_$s.log" 2>&1; then
    echo "  [$s] finished $(date '+%H:%M')"
  else
    echo "  [$s] FAILED - see logs/extra_$s.log"; echo "$s" >> logs/failed_stages.txt
  fi
done
echo
if [ -s logs/failed_stages.txt ]; then echo "Failed stages: $(tr '\n' ' ' < logs/failed_stages.txt) - send the last 30 lines of each log."; else echo "All stages finished. Send the summary.txt file from each folder in defence_results/."; fi
