#!/usr/bin/env bash
set -euo pipefail
RL=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
PAPER=/root/blockdata/SparseRoute-WAM-Paper
SCRIPT="$PAPER/scripts/phase784_rlbench_open_fridge_state_entry.py"
OUT="$PAPER/results/phase784_rlbench_open_fridge_state_bank"
cd "$RL"
source env/activate_rlbench.sh
mkdir -p "$OUT/build_logs" "$OUT/verify_logs"

pids=()
for index in $(seq 0 7); do
  seed=$((730072 + index)); display=$((11000 + index))
  bash env/start_xorg_headless.sh "$display"
  (export DISPLAY=":$display" XDG_RUNTIME_DIR="$RL/cache/xdg-runtime"; \
   env/conda-prefix/bin/python "$SCRIPT" --mode build --root "$OUT" --seed "$seed" \
   > "$OUT/build_logs/seed${seed}.log" 2>&1) & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

pids=()
for index in $(seq 0 7); do
  seed=$((730072 + index)); display=$((11100 + index))
  bash env/start_xorg_headless.sh "$display"
  (export DISPLAY=":$display" XDG_RUNTIME_DIR="$RL/cache/xdg-runtime"; \
   env/conda-prefix/bin/python "$SCRIPT" --mode verify --root "$OUT" --seed "$seed" \
   > "$OUT/verify_logs/seed${seed}.log" 2>&1) & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
env/conda-prefix/bin/python "$SCRIPT" --mode summarize --root "$OUT" \
  > "$OUT/summary.console.log" 2>&1
