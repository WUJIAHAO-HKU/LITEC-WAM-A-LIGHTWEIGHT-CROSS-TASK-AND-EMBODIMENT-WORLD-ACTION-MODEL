#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
/root/miniconda3/envs/libero/bin/python -u scripts/run_phase1024_rlbench_slide_force30_corrected_probe.py --adapter "$adapter" --out results/phase1024_rlbench_slide_force30_corrected_probe --parallel 1 --port-base 47517 --display-base 31427
