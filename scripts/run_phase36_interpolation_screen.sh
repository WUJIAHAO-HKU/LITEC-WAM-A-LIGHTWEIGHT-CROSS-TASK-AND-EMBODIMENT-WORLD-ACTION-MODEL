#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY=envs/libero/bin/python
OUT=results/phase36_interpolation_screen_states27_31
STATES=(27 28 29 30 31)
mkdir -p "$OUT"

declare -a SERVER_PIDS=()
start_server() {
  local label=$1 port=$2 checkpoint=$3 instructions=$4
  mkdir -p "$OUT/$label"
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$SERVER_PY" scripts/serve_sparse_wam_libero.py \
    --checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt \
    --manifest manifests/libero_four_suite_v1_phase_language.json \
    --task-adapter-checkpoint "$checkpoint" --task-adapter-instructions "$instructions" \
    --task-adapter-mode isolated_model \
    --action-samples-overrides manifests/phase18_action_samples_overrides.json \
    --gripper-inference-mode flow --minimum-open-calls 4 --port "$port" \
    --memory-cap-gib 12 --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
    > "$OUT/$label/server.log" 2>&1 &
  SERVER_PIDS+=("$!")
}
cleanup() { kill "${SERVER_PIDS[@]}" 2>/dev/null || true; wait "${SERVER_PIDS[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

start_server spatial4_current 14461 results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt manifests/phase36_spatial4_instruction.json
start_server spatial4_alpha25 14462 results/phase36_interpolation/spatial4_alpha25/model_final.pt manifests/phase36_spatial4_instruction.json
start_server spatial4_alpha50 14463 results/phase36_interpolation/spatial4_alpha50/model_final.pt manifests/phase36_spatial4_instruction.json
start_server spatial4_alpha75 14464 results/phase36_interpolation/spatial4_alpha75/model_final.pt manifests/phase36_spatial4_instruction.json
start_server spatial7_current 14465 results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt manifests/phase36_spatial7_instruction.json
start_server spatial7_alpha25 14466 results/phase36_interpolation/spatial7_alpha25/model_final.pt manifests/phase36_spatial7_instruction.json
start_server spatial7_alpha50 14467 results/phase36_interpolation/spatial7_alpha50/model_final.pt manifests/phase36_spatial7_instruction.json
start_server spatial7_alpha75 14468 results/phase36_interpolation/spatial7_alpha75/model_final.pt manifests/phase36_spatial7_instruction.json

labels=(spatial4_current spatial4_alpha25 spatial4_alpha50 spatial4_alpha75 spatial7_current spatial7_alpha25 spatial7_alpha50 spatial7_alpha75)
ports=(14461 14462 14463 14464 14465 14466 14467 14468)
for i in "${!labels[@]}"; do
  label=${labels[$i]}; pid=${SERVER_PIDS[$i]}
  for _ in $(seq 1 240); do
    grep -q '"ready": true' "$OUT/$label/server.log" && break
    kill -0 "$pid" 2>/dev/null || { tail -100 "$OUT/$label/server.log" >&2; exit 1; }
    sleep .25
  done
  grep -q '"ready": true' "$OUT/$label/server.log"
done

export PYTHONPATH="src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl
evaluate() {
  local label=$1 port=$2 task_id=$3
  "$EVAL_PY" scripts/run_wam_libero_eval.py \
    --suites libero_spatial --task-ids "$task_id" \
    --num-trials 5 --initial-state-indices "${STATES[@]}" \
    --max-steps 300 --img-size 64 --use-wrist --host 127.0.0.1 --port "$port" \
    --video-limit 0 --no-trace --results-json "$OUT/$label/result.json" \
    --run-name "phase36-interpolation-$label"
}

declare -a PIDS=()
for i in 0 1 2 3; do evaluate "${labels[$i]}" "${ports[$i]}" 4 > "$OUT/${labels[$i]}/eval.log" 2>&1 & PIDS+=("$!"); done
for i in 4 5 6 7; do evaluate "${labels[$i]}" "${ports[$i]}" 7 > "$OUT/${labels[$i]}/eval.log" 2>&1 & PIDS+=("$!"); done
status=0
for pid in "${PIDS[@]}"; do wait "$pid" || status=$?; done
exit "$status"
