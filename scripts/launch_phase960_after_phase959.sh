#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
gate=results/phase959_rlbench_open_fridge_retrieval_gated_full_ridge_gate
while [[ ! -f "$gate/paired_summary.json" ]]; do
  sleep 15
done
accepted=$(/root/miniconda3/envs/libero/bin/python -c \
  'import json; print(str(json.load(open("results/phase959_rlbench_open_fridge_retrieval_gated_full_ridge_gate/paired_summary.json"))["accepted_for_development_gate"]).lower())')
if [[ "$accepted" != true ]]; then
  echo "Phase959 rejected; Phase960 not launched."
  exit 0
fi
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase960_rlbench_strict_composite_v30_retrieval_gated_fridge.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out results/phase960_rlbench_strict_composite_v30_retrieval_gated_fridge \
  --parallel 2 --port-base 45140 --display-base 29140
/root/miniconda3/envs/libero/bin/python scripts/compare_phase960_strict_composite_v30.py
