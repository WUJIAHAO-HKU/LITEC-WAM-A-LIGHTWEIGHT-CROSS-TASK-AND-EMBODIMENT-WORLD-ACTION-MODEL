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
OUT="$ROOT/results/phase1369_seed30_task_router_final"
PORT=18871
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts" LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval
"$SPY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
  --checkpoint "$BASE" --manifest "$MAN" --port "$PORT" --flow-steps 8 \
  --gripper-inference-mode flow --deterministic-inference --memory-cap-gib 16 \
  --latent-feedback-checkpoint "$CTX" --latent-feedback-mode zero \
  --world-innovation-checkpoint "$WORLD" --world-innovation-mode latent \
  --task-adapter-bundle "$BUNDLE" >"$OUT/server.log" 2>&1 &
pid=$!
cleanup() { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 120); do
  grep -q '"ready": true' "$OUT/server.log" && break
  kill -0 "$pid" 2>/dev/null || { cat "$OUT/server.log"; exit 1; }
  sleep 1
done
"$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
  --suites libero_spatial libero_object --num-trials 4 \
  --initial-state-indices 40 41 42 43 --max-steps 300 --img-size 64 --use-wrist \
  --host 127.0.0.1 --port "$PORT" --policy-request-timeout 60 \
  --policy-seed 20260830 --video-limit 0 --no-trace \
  --results-json "$OUT/result.json" --run-name phase1369-task-router-final \
  --model-label ei-wam-local-repair >"$OUT/eval.log" 2>&1
cleanup
trap - EXIT
python3 - "$OUT/result.json" <<'PY'
import json, sys
d=json.load(open(sys.argv[1])); ok=total=0
for suite in ("libero_spatial","libero_object"):
    for task in d[suite]["tasks"]:
        ok += task["successes"]; total += task["trials"]
print("FINAL",ok,total,100.0*ok/total)
PY
