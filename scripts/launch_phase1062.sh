#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out="results/phase1062_rlbench_champion_plus_openmic_gate"
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1062_rlbench_champion_plus_openmic_gate.py \
  --adapter "$adapter" --out "$out" --parallel 6 \
  --port-base 48490 --display-base 32340 \
  > results/phase1062_rlbench_champion_plus_openmic_gate.log 2>&1
