#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src

COMMON=(
  scripts/train_libero_short.py
  --dataset-kind libero
  --manifest manifests/phase32_contact_breakthrough.json
  --init-checkpoint results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt
  --steps 800
  --batch-size 32
  --workers 4
  --hidden 776
  --experts 8
  --top-k 2
  --capacity-factor 3.0
  --dispatch-mode dense_reference
  --seed 20260841
  --memory-cap-gib 16
  --action-route-conditioning
  --language-mode tokens
  --use-wrist
  --mode action_only
  --warmup-steps 40
  --min-lr-ratio 0.2
)

mkdir -p results/phase32_contact_breakthrough

CUDA_VISIBLE_DEVICES=0 "$PY" "${COMMON[@]}" \
  --learning-rate 5e-6 \
  --action-finetune-scope full \
  --output-dir results/phase32_contact_breakthrough/full_s800_lr5e6 \
  > results/phase32_contact_breakthrough/full_s800_lr5e6.log 2>&1 &
FULL_PID=$!

CUDA_VISIBLE_DEVICES=0 "$PY" "${COMMON[@]}" \
  --learning-rate 1e-5 \
  --action-finetune-scope flow \
  --output-dir results/phase32_contact_breakthrough/flow_s800_lr1e5 \
  > results/phase32_contact_breakthrough/flow_s800_lr1e5.log 2>&1 &
FLOW_PID=$!

status=0
wait "$FULL_PID" || status=$?
wait "$FLOW_PID" || status=$?
exit "$status"
