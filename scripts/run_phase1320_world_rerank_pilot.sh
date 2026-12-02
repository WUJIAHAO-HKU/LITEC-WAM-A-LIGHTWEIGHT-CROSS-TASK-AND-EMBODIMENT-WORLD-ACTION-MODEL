#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_one() {
  local aggregation="$1" seed="$2" port="$3"
  local checkpoint="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed${seed}/model_final.pt"
  local out="$ROOT/results/phase1320_world_rerank_${aggregation}_seed${seed}"
  test -s "$checkpoint"
  mkdir -p "$out"
  "$SERVER_PY" "$ROOT/scripts/serve_sparse_wam_libero_world_rerank.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" --port "$port" \
    --flow-steps 8 --gripper-inference-mode flow --deterministic-inference \
    --action-samples 4 --action-aggregation "$aggregation" --memory-cap-gib 50 \
    >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup EXIT
  local ready=0
  for _ in $(seq 1 120); do
    if grep -q '"ready": true' "$out/server.log"; then ready=1; break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then cat "$out/server.log" >&2; return 1; fi
    sleep 1
  done
  test "$ready" -eq 1
  "$EVAL_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial libero_object --num-trials 1 --initial-state-indices 0 \
    --max-steps 300 --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --policy-request-timeout 120 --policy-seed "$seed" --video-limit 0 --no-trace \
    --results-json "$out/result.json" --run-name "phase1320-${aggregation}-seed${seed}"
  cleanup
  trap - EXIT
}

pids=(); index=0
for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do
  run_one mean "$seed" "$((18500 + index))" & pids+=("$!"); index=$((index + 1))
  run_one world_score "$seed" "$((18500 + index))" & pids+=("$!"); index=$((index + 1))
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"
