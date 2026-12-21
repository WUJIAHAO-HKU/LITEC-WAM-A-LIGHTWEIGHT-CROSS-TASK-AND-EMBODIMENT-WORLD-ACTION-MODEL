#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
cd "$ROOT"
exec 9>results/phase1300_1303_pipeline.lock
flock -n 9 || { echo "pipeline already running"; exit 0; }

while true; do
  models=$(find results -maxdepth 2 -path '*phase1300_core_ablation*' -name model_final.pt | wc -l)
  openloop=$(find results -maxdepth 2 -path '*phase1300_core_ablation*' -name openloop_test512.json | wc -l)
  echo "$(date -Is) phase1300 models=$models openloop=$openloop"
  if [[ "$models" -eq 12 && "$openloop" -eq 12 ]]; then break; fi
  if ! pgrep -f 'run_phase1300_core_ablation_train.sh|train_libero_short.py.*phase1300_core_ablation|evaluate_libero_open_loop.py.*phase1300_core_ablation' >/dev/null; then
    echo "phase1300 workers ended before all artifacts completed" >&2
    exit 1
  fi
  sleep 30
done

bash scripts/run_phase1301_core_ablation_closedloop.sh
/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11 \
  scripts/aggregate_phase1301_core_ablation.py

bash scripts/run_phase1302_isolation_ablation_train.sh
bash scripts/run_phase1303_unisolated_libero_retention.sh
echo "$(date -Is) phase1300-1303 complete"
