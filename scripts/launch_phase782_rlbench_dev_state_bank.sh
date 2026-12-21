#!/usr/bin/env bash
set -euo pipefail
RL=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
PAPER=/root/blockdata/SparseRoute-WAM-Paper
cd "$RL"
source env/activate_rlbench.sh
bash env/start_xorg_headless.sh 10600
export DISPLAY=:10600
export XDG_RUNTIME_DIR="$RL/cache/xdg-runtime"
OUT="$PAPER/results/phase782_rlbench_dev_state_bank"
mkdir -p "$OUT"
env/conda-prefix/bin/python "$PAPER/scripts/build_phase782_rlbench_dev_state_bank.py" \
  --manifest "$PAPER/manifests/rlbench_eiwam_mt15_v1.json" \
  --output "$OUT" --seed-start 730072 --seed-end 730079 \
  > "$OUT/console.log" 2>&1
