#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase982_rlbench_slide52_cursor_recovery.py \
  --adapter "$adapter" \
  --out results/phase982_rlbench_slide52_cursor_recovery \
  --parallel 2 --port-base 45620 --display-base 29540
/root/miniconda3/envs/libero/bin/python \
  scripts/compare_phase982_rlbench_slide52_cursor_recovery.py
