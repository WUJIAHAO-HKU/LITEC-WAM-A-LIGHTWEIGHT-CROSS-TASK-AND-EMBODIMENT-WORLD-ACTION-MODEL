#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
MANIFEST="$ROOT/manifests/libero_four_suite_v2_phase_language_gripper_correct.json"
CONTEXT="$OUTROOT/phase1400_phase52_context_zero/adapter_final.pt"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

while [[ ! -s "$CONTEXT" ]]; do sleep 10; done

train_one() {
  local name=$1 max_delta=$2
  local out="$OUTROOT/$name"
  mkdir -p "$out"
  if [[ ! -s "$out/adapter_final.pt" ]]; then
    "$PY" "$ROOT/scripts/train_libero_world_innovation_feedback.py" \
      --checkpoint "$BASE" --context-adapter "$CONTEXT" --manifest "$MANIFEST" \
      --output-dir "$out" --feedback-mode latent --steps 3000 --batch-size 16 \
      --workers 1 --learning-rate 3e-4 --bottleneck 128 --max-delta "$max_delta" \
      --flow-steps 8 --validation-windows 512 --seed 20260863 \
      >"$out/train.log" 2>&1
  fi
}

pids=()
train_one phase1400b_phase52_world_delta010 0.10 & pids+=("$!")
train_one phase1400b_phase52_world_delta040 0.40 & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
[[ "$failed" -eq 0 ]]
touch "$OUTROOT/phase1400b_candidates.complete"
