#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY=envs/libero/bin/python
OUT=results/phase33_blind_compare
mkdir -p "$OUT/full" "$OUT/flow" "$OUT/baseline"

start_server() {
  local port=$1 checkpoint=$2 label=$3
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$SERVER_PY" scripts/serve_sparse_wam_libero.py \
    --checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt \
    --manifest manifests/libero_four_suite_v1_phase_language.json \
    --task-adapter-checkpoint "$checkpoint" \
    --task-adapter-instructions manifests/phase33_residual_contact_instructions.json \
    --task-adapter-mode isolated_model --gripper-inference-mode flow \
    --minimum-open-calls 4 --port "$port" --memory-cap-gib 12 --flow-steps 12 \
    --action-commit-steps 1 --action-samples 3 > "$OUT/$label/server.log" 2>&1 &
  echo $!
}

FULL_PID=$(start_server 14437 results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt full)
FLOW_PID=$(start_server 14438 results/phase33_residual_contact/flow_s1600_lr1e5/model_final.pt flow)
cleanup() {
  kill "$FULL_PID" "$FLOW_PID" 2>/dev/null || true
  wait "$FULL_PID" "$FLOW_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
for label_port in full:14437 flow:14438; do
  label=${label_port%%:*}
  for _ in $(seq 1 120); do
    grep -q '"ready": true' "$OUT/$label/server.log" && break
    sleep 0.25
  done
  grep -q '"ready": true' "$OUT/$label/server.log"
done
export PYTHONPATH="src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl
evaluate() {
  local label=$1 port=$2
  "$EVAL_PY" scripts/run_wam_libero_eval.py --suites libero_spatial --task-ids 4 \
    --num-trials 3 --initial-state-indices 4 5 6 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
    --results-json "$OUT/$label/spatial.json" --run-name "phase33-blind-$label"
  "$EVAL_PY" scripts/run_wam_libero_eval.py --suites libero_goal --task-ids 5 9 \
    --num-trials 3 --initial-state-indices 4 5 6 --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$port" --video-limit 0 --no-trace \
    --results-json "$OUT/$label/goal.json" --run-name "phase33-blind-$label"
}
evaluate full 14437 > "$OUT/full/eval.log" 2>&1 & P1=$!
evaluate flow 14438 > "$OUT/flow/eval.log" 2>&1 & P2=$!
evaluate baseline 14423 > "$OUT/baseline/eval.log" 2>&1 & P3=$!
status=0
wait "$P1" || status=$?
wait "$P2" || status=$?
wait "$P3" || status=$?
exit "$status"
