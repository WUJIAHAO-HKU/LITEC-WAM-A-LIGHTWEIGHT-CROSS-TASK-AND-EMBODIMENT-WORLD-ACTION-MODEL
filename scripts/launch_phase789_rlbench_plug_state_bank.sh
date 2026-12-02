#!/usr/bin/env bash
set -euo pipefail

RL=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
PAPER=/root/blockdata/SparseRoute-WAM-Paper
SCRIPT="$PAPER/scripts/phase789_rlbench_plug_state_entry.py"
OUT="$PAPER/results/phase789_rlbench_plug_state_bank"
PARALLEL=2

cd "$RL"
source env/activate_rlbench.sh
mkdir -p "$OUT/build_logs" "$OUT/verify_logs"

run_group() {
  local mode=$1
  local display_base=$2
  local log_dir=$3
  local active=0
  for index in $(seq 0 7); do
    seed=$((730072 + index))
    display=$((display_base + index))
    bash env/start_xorg_headless.sh "$display"
    (
      export DISPLAY=":$display" XDG_RUNTIME_DIR="$RL/cache/xdg-runtime"
      env/conda-prefix/bin/python "$SCRIPT" \
        --mode "$mode" --root "$OUT" --seed "$seed" \
        > "$OUT/$log_dir/seed${seed}.log" 2>&1
    ) &
    active=$((active + 1))
    if (( active >= PARALLEL )); then
      wait
      active=0
    fi
  done
  wait
}

run_group build 11600 build_logs
run_group verify 11700 verify_logs
env/conda-prefix/bin/python "$SCRIPT" --mode summarize --root "$OUT" \
  > "$OUT/summary.console.log" 2>&1
