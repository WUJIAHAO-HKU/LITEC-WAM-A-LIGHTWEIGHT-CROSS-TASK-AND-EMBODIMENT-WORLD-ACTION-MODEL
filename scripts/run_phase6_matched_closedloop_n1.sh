#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
ENV_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_one() {
  local variant="$1" hidden="$2" seed="$3" port="$4"
  local train="$ROOT/results/phase6_formal_dualview_sparse_${variant}_h${hidden}_100k_windows_seed${seed}"
  local out="$ROOT/results/phase6_dualview_sparse_${variant}_h${hidden}_seed${seed}_closedloop_n1"
  test -s "$train/model_final.pt"
  if test -s "$out/result.json" && grep -q '"status": "completed"' "$out/result.json"; then
    echo "skip completed $variant $seed"
    return 0
  fi
  mkdir -p "$out"
  "$PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$train/model_final.pt" --manifest "$MANIFEST" --port "$port" \
    --flow-steps 8 --memory-cap-gib 50 >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup EXIT
  local ready=0
  for _ in $(seq 1 90); do
    if grep -q '"ready": true' "$out/server.log"; then ready=1; break; fi
    sleep 1
  done
  test "$ready" -eq 1
  "$ENV_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial libero_object --num-trials 1 \
    --initial-state-indices 0 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --policy-request-timeout 30 \
    --video-limit 0 --no-trace --results-json "$out/result.json" \
    --run-name "phase6-${variant}-seed${seed}-n1" \
    --model-label "dualview-sparse-${variant}-seed${seed}"
  cleanup
  trap - EXIT
}

pids=(); index=0
for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do
  run_one total_matched 776 "$seed" "$((12900 + index))" & pids+=("$!"); index=$((index + 1))
  run_one active_matched 952 "$seed" "$((12900 + index))" & pids+=("$!"); index=$((index + 1))
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"
