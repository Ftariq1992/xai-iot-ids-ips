#!/usr/bin/env bash
# macOS/Linux: ./run_review.sh   (add "quick" for a smoke test)
cd "$(dirname "$0")"; [ -f .venv/bin/activate ] && . .venv/bin/activate; mkdir -p logs
EXTRA=""; STAGES="review_extras cic_window_files neto"
if [ "$1" = "quick" ]; then EXTRA="--quick --out quick_results"; STAGES="cic_main ton_main review_extras"; fi
: > logs/failed_review.txt
for S in $STAGES; do
  echo "  [$S] started $(date +%T)"
  if python defence_pipeline.py --stage "$S" $EXTRA > "logs/review_$S.log" 2>&1; then echo "  [$S] finished $(date +%T)"; else echo "  [$S] FAILED - see logs/review_$S.log"; echo "$S" >> logs/failed_review.txt; fi
done
