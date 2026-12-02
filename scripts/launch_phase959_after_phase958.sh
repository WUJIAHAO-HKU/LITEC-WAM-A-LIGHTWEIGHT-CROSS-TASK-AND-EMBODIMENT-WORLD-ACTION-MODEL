#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
selection=results/phase958_rlbench_open_fridge_retrieval_gated_full_ridge_selection
while [[ ! -f "$selection/summary.json" ]]; do
  sleep 15
done
/root/miniconda3/envs/libero/bin/python scripts/compare_phase958_open_fridge_retrieval_gated_full_ridge.py
accepted=$(/root/miniconda3/envs/libero/bin/python -c \
  'import json; print(str(json.load(open("results/phase958_rlbench_open_fridge_retrieval_gated_full_ridge_selection/paired_summary.json"))["accepted_for_development_gate"]).lower())')
if [[ "$accepted" != true ]]; then
  echo "Phase958 rejected; Phase959 not launched."
  exit 0
fi
/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase959_rlbench_open_fridge_retrieval_gated_full_ridge_gate.py \
  --adapter results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt \
  --out results/phase959_rlbench_open_fridge_retrieval_gated_full_ridge_gate \
  --parallel 1 --port-base 45120 --display-base 29120
/root/miniconda3/envs/libero/bin/python \
  scripts/compare_phase959_open_fridge_retrieval_gated_full_ridge_gate.py
