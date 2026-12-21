#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src

mkdir -p results/phase36_focused_recovery

train_candidate() {
  local task=$1
  local scope=$2
  local learning_rate=$3
  local init_checkpoint=$4
  local seed=$5
  local output="results/phase36_focused_recovery/${task}_${scope}_s800"

  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/train_libero_short.py \
    --dataset-kind libero \
    --manifest "manifests/phase36_${task}_recovery.json" \
    --replay-manifest "manifests/phase36_${task}_official_replay.json" \
    --init-checkpoint "$init_checkpoint" \
    --steps 800 --batch-size 32 --workers 4 \
    --hidden 776 --experts 8 --top-k 2 --capacity-factor 3.0 \
    --dispatch-mode dense_reference --seed "$seed" --memory-cap-gib 16 \
    --action-route-conditioning --language-mode tokens --use-wrist \
    --mode action_only --warmup-steps 60 --min-lr-ratio 0.15 \
    --learning-rate "$learning_rate" --action-finetune-scope "$scope" \
    --output-dir "$output" > "${output}.log" 2>&1
}

train_candidate spatial4 full 2e-6 \
  results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt 20260843 &
P1=$!
train_candidate spatial4 flow 4e-6 \
  results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt 20260844 &
P2=$!
train_candidate spatial7 full 2e-6 \
  results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt 20260845 &
P3=$!
train_candidate spatial7 flow 4e-6 \
  results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt 20260846 &
P4=$!

status=0
wait "$P1" || status=$?
wait "$P2" || status=$?
wait "$P3" || status=$?
wait "$P4" || status=$?
exit "$status"
