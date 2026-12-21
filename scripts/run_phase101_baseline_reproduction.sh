#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

PORT=${1:-14486}
OUT=results/phase101_libero_closed_loop_retention/baseline_reproduction
REFERENCE=results/phase52_hard15_finetune
EVAL_PY=envs/libero/bin/python
export PYTHONPATH="src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl
mkdir -p "$OUT"

if [[ -s "$OUT/official_summary.json" ]]; then
  echo "Phase101 baseline reproduction already complete"
  exit 0
fi

base_process_count="$(
  ps -eo args | grep 'scripts/serve_sparse_wam_libero_phase37.py' \
    | grep 'results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt' \
    | grep -- '--flow-steps 12' | grep -- '--action-samples 3' \
    | grep -- '--minimum-open-calls 4' | grep -- "--port $PORT" \
    | grep -v grep | wc -l
)"
if [[ "$base_process_count" -ne 1 ]]; then
  echo "expected one exact Phase52 service on port $PORT, found $base_process_count" >&2
  exit 1
fi

evaluate() {
  local suite=$1
  local task_id=$2
  local trials=$3
  local name=$4
  shift 4
  "$EVAL_PY" scripts/run_wam_libero_eval.py \
    --suites "$suite" --task-ids "$task_id" \
    --num-trials "$trials" --initial-state-indices "$@" \
    --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$PORT" --video-limit 0 --no-trace \
    --policy-seed 0 --policy-request-timeout 180 \
    --results-json "$OUT/${name}.json" \
    --run-name "phase101-baseline-reproduction-${name}"
}

states50=($(seq 0 49))
states10=($(seq 0 9))
evaluate libero_spatial 0 50 spatial0 "${states50[@]}"
evaluate libero_spatial 3 10 spatial3 "${states10[@]}"
evaluate libero_object 1 10 object1 "${states10[@]}"
evaluate libero_object 9 10 object9 "${states10[@]}"
evaluate libero_10 5 10 libero10_task5 "${states10[@]}"

/root/miniconda3/bin/python scripts/compare_phase101_libero_retention.py \
  --reference-root "$REFERENCE" --candidate-root "$OUT" \
  --adapter-kind baseline --output "$OUT/official_summary.json"
