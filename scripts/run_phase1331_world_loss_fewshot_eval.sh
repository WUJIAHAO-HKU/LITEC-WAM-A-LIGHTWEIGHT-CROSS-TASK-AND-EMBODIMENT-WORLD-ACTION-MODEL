#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language_fewshot5.json"
export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

run_one() {
  local variant="$1" seed="$2" port="$3"
  local checkpoint="$ROOT/results/phase1330_fewshot5_${variant}_h776_seed${seed}/model_final.pt"
  local out="$ROOT/results/phase1331_fewshot5_${variant}_seed${seed}"
  test -s "$checkpoint"
  mkdir -p "$out"
  if "$SERVER_PY" - "$out/result.json" <<'PY'
import json,sys
try:
 d=json.load(open(sys.argv[1])); assert sum(t["trials"] for s in (d["libero_spatial"],d["libero_object"]) for t in s["tasks"])==100
except Exception: raise SystemExit(1)
PY
  then echo "skip $variant $seed"; return; fi
  "$SERVER_PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$checkpoint" --manifest "$MANIFEST" --port "$port" \
    --flow-steps 8 --gripper-inference-mode flow --deterministic-inference --memory-cap-gib 50 \
    >"$out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
  trap cleanup EXIT
  for _ in $(seq 1 180); do
    grep -q '"ready": true' "$out/server.log" && break
    if ! kill -0 "$server_pid" 2>/dev/null; then cat "$out/server.log" >&2; return 1; fi
    sleep 1
  done
  grep -q '"ready": true' "$out/server.log"
  "$EVAL_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial libero_object --num-trials 5 --initial-state-indices 0 1 2 3 4 \
    --max-steps 300 --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --policy-request-timeout 60 --policy-seed "$seed" --video-limit 0 --no-trace \
    --results-json "$out/result.json" --run-name "phase1331-${variant}-seed${seed}"
  cleanup; trap - EXIT
}

pids=(); index=0
for seed in 20260829 20260830 20260831 20260832 20260833 20260834; do
  run_one world_joint "$seed" "$((18800 + index))" & pids+=("$!"); index=$((index + 1))
  run_one action_only "$seed" "$((18800 + index))" & pids+=("$!"); index=$((index + 1))
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"
