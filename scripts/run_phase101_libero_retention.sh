#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper

KIND=${1:?retention adapter kind is required: rlbench or arx5}
PORT=${2:-14486}
BASE=results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt
REFERENCE=results/phase52_hard15_finetune
SERVER_PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL_PY=envs/libero/bin/python
export PYTHONPATH="src:/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO"
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=0

case "$KIND" in
  rlbench)
    ADAPTER=results/phase94_rlbench_multitask_correction_r8/adapter_best.pt
    EXPECTED_ADAPTER_SHA=85706214b98b0c3dfb39ef847f7d53d908769ab89caa140dc86dc24c674b17ef
    ;;
  arx5)
    ADAPTER=results/phase72_eiwam_full_arx5_selection/adapters/arrange_flowers.pt
    EXPECTED_ADAPTER_SHA=ba7e5499b1d4591d47c7fb2268dd7b7dd43792f14c371b6340cc7eed85afd844
    ;;
  *)
    echo "unsupported retention adapter kind: $KIND" >&2
    exit 2
    ;;
esac

EXPECTED_BASE_SHA=f81b4499e03210d61781ae730fa425343b66fd8fff3d6b792177b9bfa4363036
actual_base_sha="$(sha256sum "$BASE" | awk '{print $1}')"
actual_adapter_sha="$(sha256sum "$ADAPTER" | awk '{print $1}')"
[[ "$actual_base_sha" == "$EXPECTED_BASE_SHA" ]]
[[ "$actual_adapter_sha" == "$EXPECTED_ADAPTER_SHA" ]]

OUT="results/phase101_libero_closed_loop_retention/$KIND"
mkdir -p "$OUT"
if [[ -s "$OUT/official_summary.json" ]]; then
  echo "Phase101 $KIND already complete"
  exit 0
fi

service_pid=""
cleanup() {
  if [[ -n "$service_pid" ]] && kill -0 "$service_pid" 2>/dev/null; then
    kill "$service_pid" 2>/dev/null || true
    wait "$service_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

"$SERVER_PY" scripts/serve_sparse_wam_libero_phase37.py \
  --checkpoint "$BASE" \
  --manifest manifests/libero_four_suite_v1_phase_language.json \
  --phase-plan-map manifests/phase39_book_phase_plan.json \
  --action-samples-overrides manifests/phase43_action_samples_overrides.json \
  --gripper-inference-mode flow --minimum-open-calls 4 \
  --flow-steps 12 --action-commit-steps 1 --action-samples 3 \
  --retention-adapter-kind "$KIND" --retention-adapter-checkpoint "$ADAPTER" \
  --memory-cap-gib 1 --host 127.0.0.1 --port "$PORT" \
  > "$OUT/service.log" 2>&1 &
service_pid=$!

for _ in $(seq 1 120); do
  if grep -q '"ready": true' "$OUT/service.log" 2>/dev/null; then break; fi
  if ! kill -0 "$service_pid" 2>/dev/null; then
    cat "$OUT/service.log" >&2
    exit 1
  fi
  sleep 1
done
grep -q "\"retention_adapter_kind\": \"$KIND\"" "$OUT/service.log"
grep -q "\"retention_adapter_checkpoint_sha256\": \"$EXPECTED_ADAPTER_SHA\"" "$OUT/service.log"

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
    --run-name "phase101-${KIND}-${name}"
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
  --adapter-kind "$KIND" --output "$OUT/official_summary.json"
