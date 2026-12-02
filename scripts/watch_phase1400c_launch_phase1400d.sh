#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
READY=/root/blockdata1/eiwam_paper_ablation/phase1400c_selection.complete
while [[ ! -e "$READY" ]]; do sleep 15; done
cd "$ROOT"
bash scripts/run_phase1400d_inference_dev_gate.sh \
  >>/root/blockdata1/eiwam_paper_ablation/phase1400d_pipeline.log 2>&1
