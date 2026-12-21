#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
READY=/root/blockdata1/eiwam_paper_ablation/phase1401_final_checkpoint_ablation/complete
STARTED=/root/blockdata1/eiwam_paper_ablation/phase1401_final_checkpoint_ablation/started
LOG=/root/blockdata1/eiwam_paper_ablation/phase1402_watcher.log

while [[ ! -e "$READY" ]]; do
  if [[ -e "$STARTED" ]] \
      && ! pgrep -f "run_phase1401_final_checkpoint_ablation.sh" >/dev/null; then
    echo "phase1401 stopped before completion" >>"$LOG"
    exit 1
  fi
  sleep 30
done

echo "phase1401 complete; launching phase1402" >>"$LOG"
cd "$ROOT"
bash scripts/run_phase1402_arx5_lowrank_adapter_ablation.sh \
  >>/root/blockdata1/eiwam_paper_ablation/phase1402_pipeline.log 2>&1
