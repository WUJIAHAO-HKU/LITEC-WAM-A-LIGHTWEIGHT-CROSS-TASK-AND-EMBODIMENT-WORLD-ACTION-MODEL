#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL="$ROOT/envs/libero/bin/python"
OUT="$ROOT/results/phase18_dagger_smoke_spatial0_state1"
DATA="$ROOT/data/phase18_dagger_smoke"

rm -rf "$OUT" "$DATA"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

"$TRAIN" "$ROOT/scripts/serve_sparse_wam_libero.py" \
  --checkpoint "$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt" \
  --manifest "$ROOT/manifests/libero_four_suite_v1_phase_language.json" \
  --gripper-inference-mode flow --minimum-open-calls 4 \
  --port 14350 --memory-cap-gib 20 --flow-steps 12 \
  --action-commit-steps 1 --action-samples 3 >"$OUT/server.log" 2>&1 &
server_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 120); do
  if grep -q 'ready.*true' "$OUT/server.log"; then
    ready=1
    break
  fi
  kill -0 "$server_pid" 2>/dev/null || break
  sleep 1
done
test "$ready" -eq 1

"$EVAL" "$ROOT/scripts/run_wam_libero_eval.py" \
  --suites libero_spatial --task-ids 0 \
  --num-trials 1 --initial-state-indices 1 --max-steps 300 \
  --img-size 64 --use-wrist --host 127.0.0.1 --port 14350 \
  --policy-request-timeout 30 --video-limit 0 --no-trace \
  --dagger-output "$DATA" --results-json "$OUT/result.json" \
  --run-name phase18-dagger-smoke

"$EVAL" - "$DATA" <<'PY'
import json
import pathlib
import sys
import numpy as np

root = pathlib.Path(sys.argv[1])
episodes = list((root / "episodes").glob("*"))
print(json.dumps({
    "episodes": len(episodes),
    "samples": [int(np.load(path / "actions.npy").shape[0]) for path in episodes],
    "paths": [path.name for path in episodes],
}))
PY
