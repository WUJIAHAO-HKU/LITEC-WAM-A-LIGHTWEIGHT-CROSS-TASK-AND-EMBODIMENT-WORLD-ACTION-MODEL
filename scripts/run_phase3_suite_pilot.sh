#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ] || [ "$#" -gt 6 ]; then
  echo "usage: $0 CHECKPOINT RESULT_NAME PORT MODEL_LABEL [SUITE] [USE_WRIST]" >&2
  exit 2
fi
ROOT=/root/blockdata/SparseRoute-WAM-Paper
CHECKPOINT="$1"
RESULT="$ROOT/results/$2"
PORT="$3"
MODEL_LABEL="$4"
SUITE="${5:-libero_spatial}"
USE_WRIST="${6:-false}"
WRIST_FLAG=--no-wrist
if [ "$USE_WRIST" = true ]; then
  WRIST_FLAG=--use-wrist
fi
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR="/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval"
mkdir -p "$RESULT"

"$PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
  --checkpoint "$CHECKPOINT" \
  --manifest "$ROOT/manifests/libero_spatial_object_v3_phase_language.json" \
  --port "$PORT" --flow-steps 8 --memory-cap-gib 50 \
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
  --suites "$SUITE" --num-trials 3 --initial-state-indices 0 1 2 \
  --max-steps 300 --img-size 64 "$WRIST_FLAG" \
  --host 127.0.0.1 --port "$PORT" --policy-request-timeout 30 \
  --video-limit 0 --no-trace --results-json "$RESULT/result.json" \
  --run-name "$2" --model-label "$MODEL_LABEL"

"$ROOT/envs/libero/bin/python" -c "import json; p=json.load(open('$RESULT/result.json')); print(json.dumps({'suite':'$SUITE','overall':p['overall_mean_success_rate'],'tasks':[{'id':x['task_id'],'successes':x['successes'],'trials':x['trials'],'rate':x['success_rate']} for x in p['$SUITE']['tasks']]},sort_keys=True))"
