#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
CAL=results/phase775_rlbench_open_fridge_object_frame_calibration
OUT=results/phase776_rlbench_open_fridge_object_frame_heldout
mkdir -p "$OUT"

variant="$($PY -c "import json; print(json.load(open('$CAL/decision.json'))['selected']['variant'])")"
PHASE775_VARIANT="$variant" "$PY" -u scripts/run_phase776_rlbench_open_fridge_object_frame_heldout.py \
  --adapter "$ADAPTER" --out "$OUT" --parallel 4 \
  --port-base 49000 --display-base 10200 > "$OUT/console.log" 2>&1
mkdir -p results/phase777_rlbench_open_fridge_object_frame_decision
"$PY" scripts/select_phase777_rlbench_open_fridge_object_frame.py \
  > results/phase777_rlbench_open_fridge_object_frame_decision/decision.console.log 2>&1
