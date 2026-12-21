#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
READY_A=/root/blockdata1/eiwam_paper_ablation/phase1400_training.complete
READY_B=/root/blockdata1/eiwam_paper_ablation/phase1400b_candidates.complete
while [[ ! -e "$READY_A" || ! -e "$READY_B" ]]; do sleep 15; done
cd "$ROOT"
bash scripts/run_phase1400c_world_head_dev_gate.sh \
  >>/root/blockdata1/eiwam_paper_ablation/phase1400c_pipeline.log 2>&1
