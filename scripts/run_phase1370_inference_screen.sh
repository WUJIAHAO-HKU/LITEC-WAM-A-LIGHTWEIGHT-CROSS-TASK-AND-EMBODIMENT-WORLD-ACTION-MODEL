#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
MAN="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
BASE="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260830/model_final.pt"
CTX="$ROOT/results/phase1362_context_zero_seed20260830/adapter_final.pt"
WORLD="$ROOT/results/phase1362_world_latent_seed20260830/adapter_final.pt"
BUNDLE="$ROOT/results/phase1369_seed30_task_router_bundle.pt"
export PYTHONPATH="$ROOT/src:$ROOT/scripts" LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval
run_one() {
  local name="$1" flow_steps="$2" samples="$3" port="$4"
  local out="$ROOT/results/phase1370_${name}_dev"
  mkdir -p "$out"
  "$SPY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
    --checkpoint "$BASE" --manifest "$MAN" --port "$port" \
    --flow-steps "$flow_steps" --action-samples "$samples" --action-aggregation mean \
    --gripper-inference-mode flow --deterministic-inference --memory-cap-gib 18 \
    --latent-feedback-checkpoint "$CTX" --latent-feedback-mode zero \
    --world-innovation-checkpoint "$WORLD" --world-innovation-mode latent \
    --task-adapter-bundle "$BUNDLE" >"$out/server.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 120); do
    grep -q '"ready": true' "$out/server.log" && break
    kill -0 "$pid" 2>/dev/null || { cat "$out/server.log"; return 1; }
    sleep 1
  done
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial libero_object --num-trials 4 \
    --initial-state-indices 20 21 22 23 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --policy-request-timeout 120 \
    --policy-seed 20260830 --video-limit 0 --no-trace \
    --results-json "$out/result.json" --run-name "phase1370-${name}-dev" \
    --model-label "$name" >"$out/eval.log" 2>&1
  kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
  python3 - "$name" "$out/result.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[2])); ok=total=0
for suite in ("libero_spatial","libero_object"):
    for task in d[suite]["tasks"]: ok+=task["successes"];total+=task["trials"]
print("RESULT",sys.argv[1],ok,total,100.0*ok/total,flush=True)
PY
}
pids=()
run_one f12s1 12 1 18880 & pids+=("$!")
run_one f12s3 12 3 18881 & pids+=("$!")
run_one f8s3 8 3 18882 & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
exit "$failed"
