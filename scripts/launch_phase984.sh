#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase984_rlbench_slide52_early_window8_probe.py \
  --adapter "$adapter" \
  --out results/phase984_rlbench_slide52_window8_probe \
  --parallel 1 --port-base 45641 --display-base 29551
