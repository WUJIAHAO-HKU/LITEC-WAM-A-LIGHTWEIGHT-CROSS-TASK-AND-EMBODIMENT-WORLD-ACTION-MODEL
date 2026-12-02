#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
export EIWAM_RLBENCH_TRAIN_PUT_EXPORT_DIR=/root/blockdata1/eiwam_rlbench_results/phase1412c_put_train_rollout_geometry_32seeds/samples

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1412_rlbench_put_train_rollout_geometry.py \
  --adapter /root/blockdata/SparseRoute-WAM-Paper/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out /root/blockdata1/eiwam_rlbench_results/phase1412c_put_train_rollout_geometry_32seeds \
  --parallel 8 \
  --port-base 48000 \
  --display-base 8200
