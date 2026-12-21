#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
RESULT="$ROOT/results/phase3_formal_sparse_closed_loop_task0_n3"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR="/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval"
mkdir -p "$RESULT"

"$PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
  --checkpoint "$ROOT/results/phase3_formal_sparse_100k_windows_seed20260829/model_final.pt" \
  --manifest "$ROOT/manifests/libero_spatial_object_v3_phase_language.json" \
  --port 12732 --flow-steps 8 --memory-cap-gib 50 \
  >"$RESULT/server.log" 2>&1 &
server_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 60); do
  if grep -q '"ready": true' "$RESULT/server.log"; then
    ready=1
    break
  fi
  sleep 1
done
test "$ready" -eq 1

"$ROOT/envs/libero/bin/python" "$ROOT/scripts/run_wam_libero_eval.py" \
  --suites libero_spatial --task-ids 0 --num-trials 3 \
  --initial-state-indices 0 1 2 --max-steps 300 --img-size 64 --no-wrist \
  --host 127.0.0.1 --port 12732 --policy-request-timeout 30 \
  --video-limit 0 --no-trace \
  --results-json "$RESULT/result.json" \
  --run-name phase3-formal-task0-n3 \
  --model-label sparseroute-wam-token-phase-100k

cat "$RESULT/result.json"
