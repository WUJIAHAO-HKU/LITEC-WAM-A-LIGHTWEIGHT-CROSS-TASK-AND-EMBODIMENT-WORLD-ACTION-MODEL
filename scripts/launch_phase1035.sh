#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
/root/miniconda3/envs/libero/bin/python -u scripts/run_phase1035_rlbench_slide9_rgbd_se2_probe.py \
  --adapter "$adapter" \
  --out results/phase1035_rlbench_slide9_rgbd_se2_probe \
  --parallel 1 \
  --port-base 48001 \
  --display-base 31911
