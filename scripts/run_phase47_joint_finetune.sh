#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
: "${INIT_CHECKPOINT:?INIT_CHECKPOINT is required}"
: "${OUTPUT_DIR:?OUTPUT_DIR is required}"
: "${STEPS:?STEPS is required}"
: "${LR:?LR is required}"
: "${MANIFEST:=manifests/phase47_five_task_balanced_phase_language.json}"
REPLAY_ARGS=()
if [[ -n "${REPLAY_MANIFEST:-}" ]]; then
  REPLAY_ARGS=(--replay-manifest "$REPLAY_MANIFEST")
fi
TOKEN_ARGS=()
if [[ -n "${LANGUAGE_TRAIN_TOKEN_IDS:-}" ]]; then
  read -r -a TOKEN_IDS <<< "$LANGUAGE_TRAIN_TOKEN_IDS"
  TOKEN_ARGS=(--language-train-token-ids "${TOKEN_IDS[@]}")
fi
exec "$PY" scripts/train_libero_short.py \
  --manifest "$MANIFEST" "${REPLAY_ARGS[@]}" \
  --output-dir "$OUTPUT_DIR" \
  --init-checkpoint "$INIT_CHECKPOINT" \
  --steps "$STEPS" --batch-size 4 --workers 4 \
  --hidden 776 --experts 8 --top-k 2 --capacity-factor 3 \
  --dispatch-mode dense_reference --learning-rate "$LR" \
  --warmup-steps 0 --min-lr-ratio 1 \
  --seed "${SEED:-20260847}" --memory-cap-gib 8 \
  --router-supervision-weight 0.02 --action-route-conditioning \
  --language-mode tokens --use-wrist --phase-class-weighting inverse_sqrt \
  --mode action_only --action-finetune-scope "${SCOPE:-full}" "${TOKEN_ARGS[@]}"
