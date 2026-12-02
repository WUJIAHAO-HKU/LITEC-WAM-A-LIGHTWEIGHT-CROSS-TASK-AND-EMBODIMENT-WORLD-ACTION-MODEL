#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PYTHON=/root/miniconda3/envs/libero/bin/python
DATASET=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RoboChallenge/datasets/Table30v2_ARX5_real
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
STAGING=data/robochallenge_arx5_arrange_visual_cache_staging

env PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
  scripts/stream_cache_arx5_hf_task.py \
  --repo-id RoboChallenge/task_table30v2_arrange_flowers \
  --task arrange_flowers --base-checkpoint "$BASE" \
  --dataset-root "$DATASET" --output-root "$STAGING" \
  --temp-root /root/blockdata1/eiwam_stream_cache_arrange \
  --batch-size 256 --cache-workers 8

touch results/phase71_arrange_preload.complete
