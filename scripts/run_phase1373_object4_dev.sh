#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
PORT=18914
OUT="$ROOT/results/phase1373_seed30_object4_flow_lr3e6_dev"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts" LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval
"$SPY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
  --checkpoint "$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260830/model_final.pt" \
  --manifest "$ROOT/manifests/libero_spatial_object_v3_phase_language.json" \
  --port "$PORT" --flow-steps 12 --gripper-inference-mode flow \
  --deterministic-inference --memory-cap-gib 18 \
  --latent-feedback-checkpoint "$ROOT/results/phase1362_context_zero_seed20260830/adapter_final.pt" \
  --latent-feedback-mode zero \
  --world-innovation-checkpoint "$ROOT/results/phase1362_world_latent_seed20260830/adapter_final.pt" \
  --world-innovation-mode latent \
  --task-adapter-checkpoint "$ROOT/results/phase1373_seed30_object4_flow_lr3e6/model_final.pt" \
  --task-adapter-instructions "$ROOT/configs/phase1373_seed30_object4_instruction.json" \
  --task-adapter-mode checkpoint_diff >"$OUT/server.log" 2>&1 &
pid=$!
cleanup() { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 120); do
  grep -q '"ready": true' "$OUT/server.log" && break
  kill -0 "$pid" 2>/dev/null || { cat "$OUT/server.log"; exit 1; }
  sleep 1
done
"$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
  --suites libero_object --task-ids 4 --num-trials 4 \
  --initial-state-indices 32 33 34 35 --max-steps 300 --img-size 64 --use-wrist \
  --host 127.0.0.1 --port "$PORT" --policy-request-timeout 60 \
  --policy-seed 20260830 --video-limit 0 --no-trace \
  --results-json "$OUT/result.json" --run-name phase1373-object4-dev \
  --model-label object4-flow >"$OUT/eval.log" 2>&1
cleanup
trap - EXIT
python3 - "$OUT/result.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))["libero_object"]["tasks"][0]
print("RESULT",x["successes"],x["trials"],x["success_rate"]*100)
PY
