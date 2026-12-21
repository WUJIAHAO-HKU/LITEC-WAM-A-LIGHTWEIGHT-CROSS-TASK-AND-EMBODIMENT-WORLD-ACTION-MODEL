#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
MANIFEST="$ROOT/manifests/libero_four_suite_v2_phase_language_gripper_correct.json"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

train_one() {
  local tag=$1 delta=$2
  local out="$OUTROOT/phase1403_direct_world_${tag}"
  mkdir -p "$out"
  "$PY" "$ROOT/scripts/train_libero_world_innovation_feedback.py" \
    --checkpoint "$BASE" --manifest "$MANIFEST" --output-dir "$out" \
    --feedback-mode latent --steps 2000 --batch-size 12 --workers 1 \
    --learning-rate 2e-4 --bottleneck 128 --max-delta "$delta" \
    --flow-steps 12 --validation-windows 512 --seed 20260917 \
    >"$out/train.log" 2>&1
}

pids=()
train_one d0025 0.025 & pids+=("$!")
train_one d0050 0.050 & pids+=("$!")
train_one d0100 0.100 & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
[[ "$failed" -eq 0 ]]
touch "$OUTROOT/phase1403_direct_world_train.complete"
