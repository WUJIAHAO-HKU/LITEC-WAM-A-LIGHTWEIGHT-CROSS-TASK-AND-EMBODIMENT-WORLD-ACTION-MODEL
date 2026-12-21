#!/usr/bin/env bash
set -euo pipefail
RL=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
PAPER=/root/blockdata/SparseRoute-WAM-Paper
BANK="$PAPER/results/phase782_rlbench_dev_state_bank"
while [[ ! -f "$BANK/summary.json" ]]; do sleep 5; done
cd "$RL"
source env/activate_rlbench.sh
bash env/start_xorg_headless.sh 10601
export DISPLAY=:10601
export XDG_RUNTIME_DIR="$RL/cache/xdg-runtime"
env/conda-prefix/bin/python "$PAPER/scripts/verify_phase782_rlbench_dev_state_bank.py" \
  --manifest "$PAPER/manifests/rlbench_eiwam_mt15_v1.json" \
  --state-bank "$BANK" --output "$BANK/verification.json" \
  > "$BANK/verify.console.log" 2>&1
