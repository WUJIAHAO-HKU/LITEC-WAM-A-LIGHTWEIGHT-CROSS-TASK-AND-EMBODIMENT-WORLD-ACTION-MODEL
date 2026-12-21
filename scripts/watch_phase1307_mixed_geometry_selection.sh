#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
RESULTS=/root/blockdata1/eiwam_rlbench_results
DECISION="$RESULTS/phase1304b_1305b_contact_servo_selection_decision.json"
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

while [[ ! -s "$DECISION" ]]; do sleep 20; done
SELECTED=$(
  /root/miniconda3/envs/libero/bin/python -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["selected_variant"])' \
    "$DECISION"
)
if [[ "$SELECTED" != "None" ]]; then exit 0; fi

cd "$ROOT"
if [[ ! -s "$RESULTS/phase1307_rlbench_plug_contact_servo_mixed_geometry_selection/summary.json" ]]; then
  PHASE1304_CONTACT_VARIANT=mixed \
  PHASE1304_MAX_STEP_M=0.004 \
  PHASE1304_MAX_TOTAL_M=0.012 \
  PHASE1304_CONTACT_THRESHOLD=0.55 \
  PHASE1304_MAX_STEPS=12 \
  PHASE1304_GEOMETRY_WEIGHT=0.5 \
  /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase1304_rlbench_plug_contact_servo_selection.py \
    --adapter "$ADAPTER" \
    --out "$RESULTS/phase1307_rlbench_plug_contact_servo_mixed_geometry_selection" \
    --parallel 1 --port-base 36700 --display-base 67
fi
