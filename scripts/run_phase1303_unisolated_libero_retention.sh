#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PORT=${1:-17660}
BASE="$ROOT/results/phase1302_isolation_ablation_shared_temporal/mutated_backbone_checkpoint.pt"
OUT="$ROOT/results/phase1303_unisolated_libero_retention"
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY="$ROOT/envs/libero/bin/python"
export PYTHONPATH="$ROOT/src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$OUT"

service_pid=""
cleanup() {
  if [[ -n "$service_pid" ]] && kill -0 "$service_pid" 2>/dev/null; then
    kill "$service_pid" 2>/dev/null || true
    wait "$service_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

"$SERVER_PY" "$ROOT/scripts/serve_sparse_wam_libero_phase37.py" \
  --checkpoint "$BASE" \
  --manifest "$ROOT/manifests/libero_four_suite_v1_phase_language.json" \
  --phase-plan-map "$ROOT/manifests/phase39_book_phase_plan.json" \
  --action-samples-overrides "$ROOT/manifests/phase43_action_samples_overrides.json" \
  --gripper-inference-mode flow --minimum-open-calls 4 \
  --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
  --memory-cap-gib 4 --host 127.0.0.1 --port "$PORT" \
  >"$OUT/service.log" 2>&1 &
service_pid=$!

for _ in $(seq 1 120); do
  if grep -q '"ready": true' "$OUT/service.log" 2>/dev/null; then break; fi
  if ! kill -0 "$service_pid" 2>/dev/null; then cat "$OUT/service.log" >&2; exit 1; fi
  sleep 1
done
grep -q '"ready": true' "$OUT/service.log"

evaluate() {
  local suite=$1 task=$2 trials=$3 name=$4; shift 4
  "$EVAL_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
    --suites "$suite" --task-ids "$task" --num-trials "$trials" \
    --initial-state-indices "$@" --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$PORT" --video-limit 0 --no-trace \
    --policy-seed 0 --policy-request-timeout 180 \
    --results-json "$OUT/${name}.json" --run-name "phase1303-${name}"
}

states50=($(seq 0 49)); states10=($(seq 0 9))
evaluate libero_spatial 0 50 spatial0 "${states50[@]}"
evaluate libero_spatial 3 10 spatial3 "${states10[@]}"
evaluate libero_object 1 10 object1 "${states10[@]}"
evaluate libero_object 9 10 object9 "${states10[@]}"
evaluate libero_10 5 10 libero10_task5 "${states10[@]}"

"$SERVER_PY" "$ROOT/scripts/aggregate_phase1303_isolation_ablation.py"

