#!/usr/bin/env bash
set -euo pipefail
RL=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
PAPER=/root/blockdata/SparseRoute-WAM-Paper
SCRIPT="$PAPER/scripts/phase1156_rlbench_put_selection_state_entry.py"
OUT="$PAPER/results/phase1156_rlbench_put_selection_state_bank"
cd "$RL"
source env/activate_rlbench.sh
mkdir -p "$OUT/build_logs" "$OUT/verify_logs" "$RL/cache/xdg-runtime"

for mode in build verify; do
  for start in 0 4; do
    pids=()
    for index in $(seq "$start" $((start + 3))); do
      seed=$((730064 + index))
      if [[ "$mode" == build ]]; then display=$((18900 + index)); else display=$((19000 + index)); fi
      bash env/start_xorg_headless.sh "$display"
      (export DISPLAY=":$display" XDG_RUNTIME_DIR="$RL/cache/xdg-runtime"; \
        env/conda-prefix/bin/python "$SCRIPT" --mode "$mode" --root "$OUT" --seed "$seed" \
        > "$OUT/${mode}_logs/seed${seed}.log" 2>&1) & pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  done
done
env/conda-prefix/bin/python "$SCRIPT" --mode summarize --root "$OUT"
