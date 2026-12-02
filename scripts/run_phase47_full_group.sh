#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper

GROUP=${1:?group required}
PORT=${2:?port required}
OUT=results/phase47_joint_five_task/f010_s800_lr1e6_full10
EVAL_PY=envs/libero/bin/python
export PYTHONPATH="src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl
mkdir -p "$OUT"

evaluate() {
  local suite=$1
  local task_id=$2
  local name=$3
  "$EVAL_PY" scripts/run_wam_libero_eval.py \
    --suites "$suite" --task-ids "$task_id" \
    --num-trials 10 --initial-state-indices 0 1 2 3 4 5 6 7 8 9 \
    --max-steps 300 --img-size 64 --use-wrist \
    --host 127.0.0.1 --port "$PORT" --video-limit 0 --no-trace \
    --results-json "$OUT/${name}.json" --run-name "phase47-full10-${name}"
}

case "$GROUP" in
  spatial)
    evaluate libero_spatial 0 spatial0
    evaluate libero_spatial 3 spatial3
    ;;
  object)
    evaluate libero_object 1 object1
    evaluate libero_object 9 object9
    ;;
  book)
    evaluate libero_10 5 libero10_task5
    ;;
  *)
    echo "unknown group: $GROUP" >&2
    exit 2
    ;;
esac

