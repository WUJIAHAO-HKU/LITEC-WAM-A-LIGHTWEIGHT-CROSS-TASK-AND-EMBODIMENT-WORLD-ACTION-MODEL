#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
ADAPTER="$PAPER/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
BASELINE="$PAPER/results/phase819_rlbench_plug_selection_baseline/summary.json"
MARGIN="$PAPER/results/phase820_rlbench_plug_selection_trainonly_margin2mm/summary.json"
OUT="$PAPER/results/phase827_rlbench_plug_selection_yaw_margin2mm"

mkdir -p "$OUT"
exec 9>"$OUT/runner.lock"
if ! flock -n 9; then
  exit 0
fi

cd "$PAPER"
[[ -f "$BASELINE" && -f "$MARGIN" ]]
if [[ ! -f "$OUT/summary.json" ]]; then
  /root/miniconda3/envs/libero/bin/python -u \
    scripts/run_phase827_rlbench_plug_selection_yaw_margin2mm.py \
    --adapter "$ADAPTER" --out "$OUT" --parallel 1 \
    --port-base 54900 --display-base 15900
fi

/root/miniconda3/envs/libero/bin/python \
  scripts/select_phase827_rlbench_plug_yaw_margin2mm.py
