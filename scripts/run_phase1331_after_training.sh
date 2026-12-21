#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
while true; do
  count=$(find "$ROOT/results" -maxdepth 2 -path '*phase1330_fewshot5*/model_final.pt' | wc -l)
  if [[ "$count" -eq 12 ]]; then break; fi
  if ! pgrep -f 'run_phase1330_world_loss_fewshot_train.sh|phase1330_fewshot5_.*train_libero_short.py' >/dev/null; then
    echo "training stopped before all checkpoints were produced: $count/12" >&2
    exit 1
  fi
  sleep 15
done
bash "$ROOT/scripts/run_phase1331_world_loss_fewshot_eval.sh"
python3 "$ROOT/scripts/aggregate_phase1331_world_loss_fewshot.py"
