#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1005_rlbench_slide52_forward_probe.py \
  --adapter "$adapter" --out results/phase1005_rlbench_slide52_forward_probe \
  --parallel 1 --port-base 45797 --display-base 29707 \
  > results/phase1005_launcher.log 2>&1 &

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase1006_rlbench_slide52_forward_step20_probe.py \
  --adapter "$adapter" --out results/phase1006_rlbench_slide52_forward_step20_probe \
  --parallel 1 --port-base 45807 --display-base 29717 \
  > results/phase1006_launcher.log 2>&1 &

wait
