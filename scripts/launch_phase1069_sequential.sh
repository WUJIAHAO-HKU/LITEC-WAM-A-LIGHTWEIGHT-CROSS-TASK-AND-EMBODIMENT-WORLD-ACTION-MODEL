#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
adapter="results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

for rank in 1 2 3; do
  out="results/phase1069_rlbench_pick_route25_rank${rank}_probe"
  PHASE1069_RANK="$rank" /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase1069_rlbench_pick_route25_rank_probe.py \
    --adapter "$adapter" --out "$out" --parallel 1 \
    --port-base "$((49300 + rank * 10))" --display-base "$((33200 + rank))" \
    > "results/phase1069_rank${rank}.log" 2>&1
  if /root/miniconda3/envs/libero/bin/python - "$out/summary.json" <<'PY'
import json
import sys
raise SystemExit(0 if json.load(open(sys.argv[1]))["successes"] > 0 else 1)
PY
  then
    echo "successful_rank=$rank"
    exit 0
  fi
done
