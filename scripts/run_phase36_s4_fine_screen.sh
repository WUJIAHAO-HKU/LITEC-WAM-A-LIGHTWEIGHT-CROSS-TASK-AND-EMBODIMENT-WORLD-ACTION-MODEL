#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY=envs/libero/bin/python
OUT=results/phase36_s4_fine_screen_states27_31
STATES=(27 28 29 30 31)
mkdir -p "$OUT"
declare -a SERVER_PIDS=()
start_server() {
  local label=$1 port=$2 checkpoint=$3
  mkdir -p "$OUT/$label"
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$SERVER_PY" scripts/serve_sparse_wam_libero.py \
    --checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt \
    --manifest manifests/libero_four_suite_v1_phase_language.json \
    --task-adapter-checkpoint "$checkpoint" --task-adapter-instructions manifests/phase36_spatial4_instruction.json \
    --task-adapter-mode isolated_model --action-samples-overrides manifests/phase18_action_samples_overrides.json \
    --gripper-inference-mode flow --minimum-open-calls 4 --port "$port" --memory-cap-gib 12 \
    --flow-steps 12 --action-commit-steps 1 --action-samples 3 > "$OUT/$label/server.log" 2>&1 &
  SERVER_PIDS+=("$!")
}
cleanup() { kill "${SERVER_PIDS[@]}" 2>/dev/null || true; wait "${SERVER_PIDS[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
start_server spatial4_current 14471 results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt
start_server spatial4_alpha05 14472 results/phase36_interpolation/spatial4_alpha05/model_final.pt
start_server spatial4_alpha10 14473 results/phase36_interpolation/spatial4_alpha10/model_final.pt
start_server spatial4_alpha15 14474 results/phase36_interpolation/spatial4_alpha15/model_final.pt
start_server spatial4_alpha20 14475 results/phase36_interpolation/spatial4_alpha20/model_final.pt
labels=(spatial4_current spatial4_alpha05 spatial4_alpha10 spatial4_alpha15 spatial4_alpha20)
ports=(14471 14472 14473 14474 14475)
for i in "${!labels[@]}"; do
  label=${labels[$i]}; pid=${SERVER_PIDS[$i]}
  for _ in $(seq 1 220); do
    grep -q '"ready": true' "$OUT/$label/server.log" && break
    kill -0 "$pid" 2>/dev/null || { tail -100 "$OUT/$label/server.log" >&2; exit 1; }
    sleep .25
  done
  grep -q '"ready": true' "$OUT/$label/server.log"
done
export PYTHONPATH="src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl
evaluate() {
  local label=$1 port=$2
  "$EVAL_PY" scripts/run_wam_libero_eval.py --suites libero_spatial --task-ids 4 \
    --num-trials 5 --initial-state-indices "${STATES[@]}" --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
    --results-json "$OUT/$label/result.json" --run-name "phase36-s4-fine-$label"
}
declare -a PIDS=()
for i in "${!labels[@]}"; do evaluate "${labels[$i]}" "${ports[$i]}" > "$OUT/${labels[$i]}/eval.log" 2>&1 & PIDS+=("$!"); done
status=0
for pid in "${PIDS[@]}"; do wait "$pid" || status=$?; done
exit "$status"
