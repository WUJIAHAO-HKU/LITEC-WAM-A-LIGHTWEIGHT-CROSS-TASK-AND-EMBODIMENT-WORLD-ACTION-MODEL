#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY=envs/libero/bin/python
SCREEN=${SCREEN:-results/phase36_screen_states27_31/selection.json}
OUT=${OUT:-results/phase36_paired_states0_1_32_49}
# LIBERO exposes exactly 50 fixed states (0..49). Keep the 18 valid requested
# states 32..49 and substitute two previously unused legal states 0 and 1 for
# the nonexistent 50 and 51.
STATES=(0 1 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49)

test -f "$SCREEN"
mkdir -p "$OUT"

readarray -t SELECTED < <(python3 - "$SCREEN" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
for task in ('spatial4','spatial7'):
    print(d['tasks'][task]['selected_checkpoint'])
PY
)
S4_NEW=${SELECTED[0]}
S7_NEW=${SELECTED[1]}
S4_CURRENT=results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt
S7_CURRENT=results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt

declare -a SERVER_PIDS=()
start_server() {
  local label=$1 port=$2 checkpoint=$3 instructions=$4
  mkdir -p "$OUT/$label"
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$SERVER_PY" scripts/serve_sparse_wam_libero.py \
    --checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt \
    --manifest manifests/libero_four_suite_v1_phase_language.json \
    --task-adapter-checkpoint "$checkpoint" \
    --task-adapter-instructions "$instructions" \
    --task-adapter-mode isolated_model \
    --action-samples-overrides manifests/phase18_action_samples_overrides.json \
    --gripper-inference-mode flow --minimum-open-calls 4 --port "$port" \
    --memory-cap-gib 12 --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
    > "$OUT/$label/server.log" 2>&1 &
  SERVER_PIDS+=("$!")
}

cleanup() {
  kill "${SERVER_PIDS[@]}" 2>/dev/null || true
  wait "${SERVER_PIDS[@]}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

start_server spatial4_current 14451 "$S4_CURRENT" manifests/phase36_spatial4_instruction.json
start_server spatial4_candidate 14452 "$S4_NEW" manifests/phase36_spatial4_instruction.json
start_server spatial7_current 14453 "$S7_CURRENT" manifests/phase36_spatial7_instruction.json
start_server spatial7_candidate 14454 "$S7_NEW" manifests/phase36_spatial7_instruction.json

labels=(spatial4_current spatial4_candidate spatial7_current spatial7_candidate)
ports=(14451 14452 14453 14454)
for i in "${!labels[@]}"; do
  label=${labels[$i]}; pid=${SERVER_PIDS[$i]}
  for _ in $(seq 1 200); do
    grep -q '"ready": true' "$OUT/$label/server.log" && break
    kill -0 "$pid" 2>/dev/null || { tail -100 "$OUT/$label/server.log" >&2; exit 1; }
    sleep 0.25
  done
  grep -q '"ready": true' "$OUT/$label/server.log"
done

export PYTHONPATH="src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl

evaluate() {
  local label=$1 port=$2 task_id=$3
  "$EVAL_PY" scripts/run_wam_libero_eval.py \
    --suites libero_spatial --task-ids "$task_id" \
    --num-trials 20 --initial-state-indices "${STATES[@]}" \
    --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
    --results-json "$OUT/$label/result.json" --run-name "phase36-paired-$label"
}

evaluate spatial4_current 14451 4 > "$OUT/spatial4_current/eval.log" 2>&1 & P1=$!
evaluate spatial4_candidate 14452 4 > "$OUT/spatial4_candidate/eval.log" 2>&1 & P2=$!
evaluate spatial7_current 14453 7 > "$OUT/spatial7_current/eval.log" 2>&1 & P3=$!
evaluate spatial7_candidate 14454 7 > "$OUT/spatial7_candidate/eval.log" 2>&1 & P4=$!
status=0
for pid in "$P1" "$P2" "$P3" "$P4"; do wait "$pid" || status=$?; done
exit "$status"
