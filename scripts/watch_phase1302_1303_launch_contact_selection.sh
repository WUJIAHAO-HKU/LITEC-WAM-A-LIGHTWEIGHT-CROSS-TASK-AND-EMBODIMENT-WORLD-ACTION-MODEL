#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
RESULTS=/root/blockdata1/eiwam_rlbench_results
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
SUCCESS_CKPT="$RESULTS/phase1302_rlbench_plug_contact_servo_full/plug_contact_servo.pt"
MIXED_CKPT="$RESULTS/phase1303_rlbench_plug_contact_servo_all_contacts/plug_contact_servo.pt"

while [[ ! -s "$SUCCESS_CKPT" ]]; do sleep 20; done
cd "$ROOT"
if [[ ! -s "$RESULTS/phase1304b_rlbench_plug_contact_servo_bounded_success_only_selection/summary.json" ]]; then
  PHASE1304_CONTACT_VARIANT=success_only \
  PHASE1304_MAX_STEP_M=0.006 \
  PHASE1304_MAX_TOTAL_M=0.012 \
  PHASE1304_CONTACT_THRESHOLD=0.55 \
  PHASE1304_MAX_STEPS=12 \
  /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase1304_rlbench_plug_contact_servo_selection.py \
    --adapter "$ADAPTER" \
    --out "$RESULTS/phase1304b_rlbench_plug_contact_servo_bounded_success_only_selection" \
    --parallel 1 --port-base 36400 --display-base 64
fi

while [[ ! -s "$MIXED_CKPT" ]]; do sleep 20; done
if [[ ! -s "$RESULTS/phase1305b_rlbench_plug_contact_servo_bounded_mixed_selection/summary.json" ]]; then
  PHASE1304_CONTACT_VARIANT=mixed \
  PHASE1304_MAX_STEP_M=0.006 \
  PHASE1304_MAX_TOTAL_M=0.012 \
  PHASE1304_CONTACT_THRESHOLD=0.55 \
  PHASE1304_MAX_STEPS=12 \
  /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase1304_rlbench_plug_contact_servo_selection.py \
    --adapter "$ADAPTER" \
    --out "$RESULTS/phase1305b_rlbench_plug_contact_servo_bounded_mixed_selection" \
    --parallel 1 --port-base 36500 --display-base 65
fi

SELECTED=$(
  /root/miniconda3/envs/libero/bin/python \
    scripts/select_phase1304_1305_contact_servo.py \
    --success-only "$RESULTS/phase1304b_rlbench_plug_contact_servo_bounded_success_only_selection" \
    --mixed "$RESULTS/phase1305b_rlbench_plug_contact_servo_bounded_mixed_selection" \
    --out "$RESULTS/phase1304b_1305b_contact_servo_selection_decision.json"
)
if [[ "$SELECTED" != "reject" ]] && \
   [[ ! -s "$RESULTS/phase1306b_rlbench_plug_contact_servo_bounded_gate/summary.json" ]]; then
  PHASE1304_CONTACT_VARIANT="$SELECTED" \
  PHASE1304_MAX_STEP_M=0.006 \
  PHASE1304_MAX_TOTAL_M=0.012 \
  PHASE1304_CONTACT_THRESHOLD=0.55 \
  PHASE1304_MAX_STEPS=12 \
  /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase1306_rlbench_plug_contact_servo_gate.py \
    --adapter "$ADAPTER" \
    --out "$RESULTS/phase1306b_rlbench_plug_contact_servo_bounded_gate" \
    --parallel 1 --port-base 36600 --display-base 66
fi
