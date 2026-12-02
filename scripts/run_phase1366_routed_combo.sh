#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
SPY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EPY="$ROOT/envs/libero/bin/python"
MAN="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
BASE="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260830/model_final.pt"
CTX="$ROOT/results/phase1362_context_zero_seed20260830/adapter_final.pt"
WORLD="$ROOT/results/phase1362_world_latent_seed20260830/adapter_final.pt"
PRIMARY="$ROOT/results/phase1365_seed30_five_task_lr1e3/model_final.pt"
SECONDARY="$ROOT/results/phase1366_seed30_spatial4_lr1e5/model_final.pt"
PRIMARY_INST="$ROOT/configs/phase1365_seed30_primary_instructions.json"
SECONDARY_INST="$ROOT/configs/phase1365_seed30_secondary_drawer_instruction.json"
OUT="${OUT:-$ROOT/results/phase1366_seed30_routed_combo_dev}"
PORT="${PORT:-18830}"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

"$SPY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
  --checkpoint "$BASE" --manifest "$MAN" --port "$PORT" --flow-steps 8 \
  --gripper-inference-mode flow --deterministic-inference --memory-cap-gib 16 \
  --latent-feedback-checkpoint "$CTX" --latent-feedback-mode zero \
  --world-innovation-checkpoint "$WORLD" --world-innovation-mode latent \
  --task-adapter-checkpoint "$PRIMARY" --task-adapter-instructions "$PRIMARY_INST" \
  --task-adapter-mode checkpoint_diff \
  --secondary-task-adapter-checkpoint "$SECONDARY" \
  --secondary-task-adapter-instructions "$SECONDARY_INST" \
  --secondary-task-adapter-mode checkpoint_diff >"$OUT/server.log" 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 1 120); do
  grep -q '"ready": true' "$OUT/server.log" && break
  kill -0 "$server_pid" 2>/dev/null || { cat "$OUT/server.log"; exit 1; }
  sleep 1
done
if [[ "${FULL_TEST:-0}" == 1 ]]; then
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial libero_object \
    --num-trials 4 --initial-state-indices 8 9 10 11 --max-steps 300 \
    --img-size 64 --use-wrist --host 127.0.0.1 --port "$PORT" \
    --policy-request-timeout 60 --policy-seed 20260830 --video-limit 0 --no-trace \
    --results-json "$OUT/full.json" --run-name phase1366-routed-combo-heldout \
    --model-label routed-combo >"$OUT/full.log" 2>&1
else
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_spatial --task-ids 1 4 5 7 \
    --num-trials 4 --initial-state-indices 4 5 6 7 --max-steps 300 \
    --img-size 64 --use-wrist --host 127.0.0.1 --port "$PORT" \
    --policy-request-timeout 60 --policy-seed 20260830 --video-limit 0 --no-trace \
    --results-json "$OUT/spatial.json" --run-name phase1366-routed-combo-dev-spatial \
    --model-label routed-combo >"$OUT/spatial.log" 2>&1
  "$EPY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites libero_object --task-ids 4 \
    --num-trials 4 --initial-state-indices 4 5 6 7 --max-steps 300 \
    --img-size 64 --use-wrist --host 127.0.0.1 --port "$PORT" \
    --policy-request-timeout 60 --policy-seed 20260830 --video-limit 0 --no-trace \
    --results-json "$OUT/object.json" --run-name phase1366-routed-combo-dev-object \
    --model-label routed-combo >"$OUT/object.log" 2>&1
fi
cleanup
trap - EXIT
if [[ "${FULL_TEST:-0}" == 1 ]]; then paths=("$OUT/full.json"); else paths=("$OUT/spatial.json" "$OUT/object.json"); fi
python3 - "${paths[@]}" <<'PY'
import json, sys
ok = total = 0
for path in sys.argv[1:]:
    payload = json.load(open(path))
    for suite in ("libero_spatial", "libero_object"):
        for task in payload.get(suite, {}).get("tasks", []):
            ok += task["successes"]
            total += task["trials"]
print("RESULT routed-combo", ok, total, 100.0 * ok / total)
PY
