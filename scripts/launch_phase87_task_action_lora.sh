#!/usr/bin/env bash
# Formal train-only task-sparse rank-8 action residual on the frozen Phase82 adapter.
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
PYTHON=/root/miniconda3/envs/libero/bin/python
OUT="${ROOT}/results/phase87_rlbench_task_action_lora_r8"
mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

"${PYTHON}" scripts/train_eiwam_rlbench.py \
  --manifest manifests/rlbench_eiwam_mt15_phase82_full_query_spatial.json \
  --base-checkpoint results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt \
  --initial-adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --output-dir "${OUT}" \
  --steps 5000 --batch-size 64 --workers 8 --cpu-threads 4 \
  --learning-rate 2e-4 --weight-decay 1e-4 \
  --adapter-rank 16 --latent-action-dim 16 \
  --task-action-rank 8 --task-action-only \
  --flow-steps 12 --anchor-weight 1.0 \
  --flow-loss-weight 0.0 --anchor-loss-weight 1.0 \
  --first-step-loss-weight 4.0 --first-gripper-loss-weight 4.0 \
  --eval-every 250 --val-batches 200 \
  --feature-cache-root data/rlbench_mt15_feature_cache \
  --spatial-cache-root data/rlbench_mt15_spatial_cache_g16 \
  --spatial-grid-size 16 --spatial-encoder-kind flat_plus_query \
  --spatial-warmup-steps 0 --sampling-mode task-balanced --seed 20260904
