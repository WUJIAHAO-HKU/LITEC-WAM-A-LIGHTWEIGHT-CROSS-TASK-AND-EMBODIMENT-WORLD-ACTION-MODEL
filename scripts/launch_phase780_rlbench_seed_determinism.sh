#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
source env/activate_rlbench.sh
OUT=/root/blockdata/SparseRoute-WAM-Paper/results/phase780_rlbench_seed_determinism
PROBE=/root/blockdata/SparseRoute-WAM-Paper/scripts/probe_phase780_rlbench_seed_determinism.py
PY=env/conda-prefix/bin/python
mkdir -p "$OUT"
pids=()
for replica in 0 1 2 3; do
  display=$((10400 + replica))
  bash env/start_xorg_headless.sh "$display"
  (
    export DISPLAY=":$display"
    export XDG_RUNTIME_DIR="$PWD/cache/xdg-runtime"
    "$PY" "$PROBE" --seed 730079 --output "$OUT/replica${replica}.json" \
      > "$OUT/replica${replica}.log" 2>&1
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
