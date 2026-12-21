#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
/root/miniconda3/envs/libero/bin/python -u scripts/run_phase1028_rlbench_slide9_temporal_static_probe.py --adapter "$adapter" --out results/phase1028_rlbench_slide9_temporal_static_probe --parallel 1 --port-base 47917 --display-base 31827
