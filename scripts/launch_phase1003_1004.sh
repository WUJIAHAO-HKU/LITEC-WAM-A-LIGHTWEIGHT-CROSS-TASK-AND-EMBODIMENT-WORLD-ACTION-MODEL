#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1003_rlbench_slide52_rank4_forward_probe.py \
  --adapter "$adapter" --out results/phase1003_rlbench_slide52_rank4_forward_probe \
  --parallel 1 --port-base 45777 --display-base 29687 \
  > results/phase1003_launcher.log 2>&1 &

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1004_rlbench_slide52_rank5_forward_probe.py \
  --adapter "$adapter" --out results/phase1004_rlbench_slide52_rank5_forward_probe \
  --parallel 1 --port-base 45787 --display-base 29697 \
  > results/phase1004_launcher.log 2>&1 &

wait
