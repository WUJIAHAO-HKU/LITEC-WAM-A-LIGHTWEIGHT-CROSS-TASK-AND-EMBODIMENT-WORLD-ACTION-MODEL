#!/usr/bin/env bash
set -euo pipefail

RL=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
PAPER=/root/blockdata/SparseRoute-WAM-Paper
SCRIPT="$PAPER/scripts/phase787_rlbench_put_state_entry.py"
OUT="$PAPER/results/phase787_rlbench_put_state_bank"
MAX_REBUILD_ATTEMPTS=5

cd "$RL"
source env/activate_rlbench.sh
mkdir -p "$OUT/build_logs" "$OUT/verify_logs"

# Dynamic objects in PutUmbrella can settle differently when multiple physics
# servers initialize together.  Build and independently verify each entry at
# low contention.  A previously verified entry is immutable and skipped.  A
# retry is based only on the pre-policy observation fingerprint, never on task
# success, so it cannot leak evaluation outcomes into state selection.
for index in $(seq 0 7); do
  seed=$((730072 + index))
  verification="$OUT/verification/seed${seed}.json"
  entry="$OUT/put_umbrella_in_umbrella_stand/variation0/seed${seed}.npz"
  if [[ -f "$verification" && -f "$entry" ]] && env/conda-prefix/bin/python -c \
      'import json,sys,numpy as np; assert json.load(open(sys.argv[1]))["verified"] is True; z=np.load(sys.argv[2],allow_pickle=False); assert str(z["schema"].item())=="eiwam.rlbench-fixed-reset-state.v2"; assert all(k in z for k in ("task_object_names","task_object_poses","front_rgb","front_point_cloud"))' \
      "$verification" "$entry" 2>/dev/null; then
    echo "[state-bank] seed=$seed already verified"
    continue
  fi

  verified=0
  for attempt in $(seq 1 "$MAX_REBUILD_ATTEMPTS"); do
    build_display=$((11600 + index))
    verify_display=$((11700 + index))
    bash env/start_xorg_headless.sh "$build_display"
    export DISPLAY=":$build_display" XDG_RUNTIME_DIR="$RL/cache/xdg-runtime"
    env/conda-prefix/bin/python "$SCRIPT" \
      --mode build --root "$OUT" --seed "$seed" \
      > "$OUT/build_logs/seed${seed}.attempt${attempt}.log" 2>&1

    bash env/start_xorg_headless.sh "$verify_display"
    export DISPLAY=":$verify_display" XDG_RUNTIME_DIR="$RL/cache/xdg-runtime"
    if env/conda-prefix/bin/python "$SCRIPT" \
        --mode verify --root "$OUT" --seed "$seed" \
        > "$OUT/verify_logs/seed${seed}.attempt${attempt}.log" 2>&1; then
      echo "[state-bank] seed=$seed verified on attempt=$attempt"
      verified=1
      break
    fi
    echo "[state-bank] seed=$seed fingerprint mismatch on attempt=$attempt"
  done
  if (( verified == 0 )); then
    echo "[state-bank] seed=$seed failed after $MAX_REBUILD_ATTEMPTS attempts" >&2
    exit 1
  fi
done

env/conda-prefix/bin/python "$SCRIPT" --mode summarize --root "$OUT" \
  > "$OUT/summary.console.log" 2>&1
