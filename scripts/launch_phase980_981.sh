#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase980_rlbench_open_fridge_arc10mm_selection.py \
  --adapter "$adapter" \
  --out results/phase980_rlbench_open_fridge_arc10mm_selection \
  --parallel 2 --port-base 45510 --display-base 29510
/root/miniconda3/envs/libero/bin/python \
  scripts/compare_phase980_open_fridge_arc10mm_selection.py

/root/miniconda3/envs/libero/bin/python -c \
  'import json, pathlib, sys; p=pathlib.Path("results/phase980_rlbench_open_fridge_arc10mm_selection/paired_summary.json"); sys.exit(0 if json.loads(p.read_text())["accepted_for_development_gate"] else 2)'

/root/miniconda3/envs/libero/bin/python -u \
  scripts/run_phase981_rlbench_open_fridge_arc10mm_gate.py \
  --adapter "$adapter" \
  --out results/phase981_rlbench_open_fridge_arc10mm_gate \
  --parallel 2 --port-base 45520 --display-base 29520
/root/miniconda3/envs/libero/bin/python \
  scripts/compare_phase981_open_fridge_arc10mm_gate.py
