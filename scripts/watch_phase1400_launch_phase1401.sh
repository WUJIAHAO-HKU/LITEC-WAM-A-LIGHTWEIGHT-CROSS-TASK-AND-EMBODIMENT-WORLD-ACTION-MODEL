#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
READY=/root/blockdata1/eiwam_paper_ablation/phase1400d_selection.complete
LOG=/root/blockdata1/eiwam_paper_ablation/phase1401_watcher.log

while [[ ! -s "$READY" && ! -e "$READY" ]]; do
  sleep 15
done

echo "phase1400 candidate selection complete; launching phase1401" >>"$LOG"
cd "$ROOT"
bash scripts/run_phase1401_final_checkpoint_ablation.sh \
  >>/root/blockdata1/eiwam_paper_ablation/phase1401_pipeline.log 2>&1
