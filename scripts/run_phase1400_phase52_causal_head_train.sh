#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
OUTROOT=/root/blockdata1/eiwam_paper_ablation
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
MANIFEST="$ROOT/manifests/libero_four_suite_v2_phase_language_gripper_correct.json"
CONTEXT="$OUTROOT/phase1400_phase52_context_zero"
WORLD="$OUTROOT/phase1400_phase52_world_latent"

mkdir -p "$CONTEXT" "$WORLD"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

if [[ ! -s "$CONTEXT/adapter_final.pt" ]]; then
  "$PY" "$ROOT/scripts/train_libero_latent_feedback.py" \
    --checkpoint "$BASE" --manifest "$MANIFEST" --output-dir "$CONTEXT" \
    --feedback-mode zero --steps 3000 --batch-size 16 --workers 1 \
    --learning-rate 3e-4 --bottleneck 128 --max-delta 0.5 --flow-steps 8 \
    --validation-windows 512 --seed 20260863 \
    >"$CONTEXT/train.log" 2>&1
fi

if [[ ! -s "$WORLD/adapter_final.pt" ]]; then
  "$PY" "$ROOT/scripts/train_libero_world_innovation_feedback.py" \
    --checkpoint "$BASE" --context-adapter "$CONTEXT/adapter_final.pt" \
    --manifest "$MANIFEST" --output-dir "$WORLD" --feedback-mode latent \
    --steps 3000 --batch-size 16 --workers 1 --learning-rate 3e-4 \
    --bottleneck 128 --max-delta 0.25 --flow-steps 8 \
    --validation-windows 512 --seed 20260863 \
    >"$WORLD/train.log" 2>&1
fi

python3 - "$CONTEXT/result.json" "$WORLD/result.json" >"$OUTROOT/phase1400_training_summary.json" <<'PY'
import json
import sys

context = json.load(open(sys.argv[1], encoding="utf-8"))
world = json.load(open(sys.argv[2], encoding="utf-8"))
print(json.dumps({
    "schema": "ei-wam.phase1400-phase52-causal-heads.v1",
    "frozen_base": "/root/blockdata/SparseRoute-WAM-Paper/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt",
    "context_head": context,
    "world_head": world,
}, indent=2))
PY

touch "$OUTROOT/phase1400_training.complete"
