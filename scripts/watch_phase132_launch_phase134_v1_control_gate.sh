#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
READY="${ROOT}/results/phase132_rlbench_point_route_v2_pilot20/point_r256/summary.json"
CHECKPOINT="${ROOT}/results/phase126_rlbench_point_route_sweep/point_r256/route_best.pt"
OUT="${ROOT}/results/phase134_rlbench_point_route_v1_paired_control/point_r256"
PORT_BASE="${PORT_BASE:-13230}"
DISPLAY_BASE="${DISPLAY_BASE:-630}"

while [[ ! -s "${READY}" ]]; do sleep 20; done
mkdir -p "${OUT}/policy_logs" "${OUT}/trainheldout" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

tasks=(open_box pick_and_lift plug_charger_in_power_supply)
policy_pids=()
eval_pids=()

cleanup() {
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    if [[ "${cmd}" == *run_eiwam_rlbench.py* && "${cmd}" == *"${CHECKPOINT}"* ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
for index in $(seq 0 5); do
  port=$((PORT_BASE + index)); log="${OUT}/policy_logs/port_${port}.log"
  nohup /root/miniconda3/envs/libero/bin/python -u scripts/run_eiwam_rlbench.py \
    --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
    --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${port}" \
    --anchor-weight 1.0 --chunk-exec-steps 4 \
    --position-only-tasks reach_target \
    --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
    --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
    --keypose-route-checkpoint "${CHECKPOINT}" \
    --keypose-route-tasks "${tasks[@]}" \
    --keypose-route-window 2 --keypose-route-threshold 1.0 \
    --keypose-route-min-step 2 --keypose-route-horizon 4 \
    --keypose-route-cooldown 0 --keypose-route-max-triggers 100 \
    --keypose-route-limit-scale 1.0 >"${log}" 2>&1 </dev/null &
  policy_pids+=("$!"); echo "$!" >"${OUT}/policy_logs/port_${port}.pid"
done

for _ in $(seq 1 360); do
  ready=0
  for index in $(seq 0 5); do
    port=$((PORT_BASE + index)); pid="${policy_pids[$index]}"
    if grep -q 'serving official 8-D actions' "${OUT}/policy_logs/port_${port}.log"; then
      ready=$((ready + 1))
    elif ! kill -0 "${pid}" 2>/dev/null; then
      cat "${OUT}/policy_logs/port_${port}.log" >&2; exit 3
    fi
  done
  [[ "${ready}" -eq 6 ]] && break
  sleep 1
done
for index in $(seq 0 5); do port=$((PORT_BASE + index)); grep -q 'serving official 8-D actions' "${OUT}/policy_logs/port_${port}.log" || exit 4; done

for index in $(seq 0 5); do
  task="${tasks[$((index / 2))]}"; trial=$((index % 2))
  seed=$((731000 + (index / 2) * 10 + trial)); port=$((PORT_BASE + index)); display=$((DISPLAY_BASE + index))
  shard="${OUT}/trainheldout/${task}_seed${seed}"; mkdir -p "${shard}/videos"
  (
    cd "${RL_ROOT}"; source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${display}"
    export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks "${task}" --variations 0 --episodes-per-variation 1 \
      --seed-base "${seed}" --max-steps 400 --image-size 64 --use-point-cloud \
      --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 --port "${port}" \
      --video-dir "${shard}/videos" --results-json "${shard}/${task}.json"
  ) >"${shard}/evaluator.log" 2>&1 &
  eval_pids+=("$!")
done
runner_rc=0; for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done

/root/miniconda3/envs/libero/bin/python - "${OUT}" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1]); per={}
for path in sorted((root/'trainheldout').glob('*_seed*/*.json')):
    for rollout in json.loads(path.read_text()).get('rollouts',[]):
        row=per.setdefault(rollout['task'],{'successes':0,'trials':0,'errors':0})
        row['successes']+=int(bool(rollout.get('success'))); row['trials']+=1; row['errors']+=int(bool(rollout.get('error')))
for row in per.values(): row['success_rate']=row['successes']/row['trials']
macro=sum(row['success_rate'] for row in per.values())/len(per) if per else 0.0
payload={'schema':'sparseroute-wam.rlbench-phase134-point-v1-paired-control.v1','selection_split':'trainheldout','validation_used':False,'sealed_test_used':False,'per_task':per,'macro_task_success_rate':macro,'successes':sum(r['successes'] for r in per.values()),'trials':sum(r['trials'] for r in per.values()),'errors':sum(r['errors'] for r in per.values())}
temporary=root/'trainheldout_summary.json.tmp'; temporary.write_text(json.dumps(payload,indent=2)+'\n'); temporary.replace(root/'trainheldout_summary.json'); print(json.dumps(payload,indent=2))
PY
exit "${runner_rc}"
