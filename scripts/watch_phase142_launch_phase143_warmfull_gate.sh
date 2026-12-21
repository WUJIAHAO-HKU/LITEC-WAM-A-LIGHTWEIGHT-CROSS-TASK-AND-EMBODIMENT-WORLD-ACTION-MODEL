#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P130="${ROOT}/results/phase130_rlbench_point_route_full90_sweep"
P142="${ROOT}/results/phase142_rlbench_point_route_scale_gate_isolated_after_full90"
P131="${ROOT}/results/phase131_rlbench_point_route_full90_gate"
P149="${ROOT}/results/phase149_rlbench_point_route_temporal_sparse_gate"
P150="${ROOT}/results/phase150_rlbench_point_route_action_scale_gate"
P151="${ROOT}/results/phase151_rlbench_point_route_forced_schedule_gate"
OUT="${ROOT}/results/phase143_rlbench_point_route_v2_warmfull_gate/point_r256"
CMP="${ROOT}/results/phase144_rlbench_point_route_warm_ablation"
CHECKPOINT="${P130}/point_r256_warmfull/route_best.pt"
PORT_BASE="${PORT_BASE:-13270}"
DISPLAY_BASE="${DISPLAY_BASE:-670}"

while [[ ! -s "${P130}/point_r256/summary.json" || ! -s "${P130}/point_r256_warmfull/summary.json" || ! -s "${P142}/summary.json" ]]; do sleep 20; done
# Phase131 exercises the selected full90 checkpoint first.  This keeps the
# warm-ablation simulator jobs from contaminating its fixed closed-loop gate.
while [[ ! -s "${P131}/point_r256/trainheldout_summary.json" ]]; do sleep 20; done
route_scale="$(tr -d '[:space:]' <"${P142}/selected_scale.txt")"
case "${route_scale}" in 1.0|0.5|0.25) ;; *) echo "invalid Phase142 route scale: ${route_scale}" >&2; exit 6 ;; esac
while [[ ! -s "${P151}/summary.json" || ! -s "${P151}/selected_schedule.txt" ]]; do sleep 20; done
route_schedule="$(tr -d '[:space:]' <"${P151}/selected_schedule.txt")"
action_scale="$(tr -d '[:space:]' <"${P151}/selected_action_scale.txt")"
case "${action_scale}" in 1.0|0.5|0.25) ;; *) echo "invalid Phase150 action scale: ${action_scale}" >&2; exit 8 ;; esac
route_window="$(tr -d '[:space:]' <"${P151}/selected_window.txt")"
route_threshold="$(tr -d '[:space:]' <"${P151}/selected_threshold.txt")"
route_min_step="$(tr -d '[:space:]' <"${P151}/selected_min_step.txt")"
route_cooldown="$(tr -d '[:space:]' <"${P151}/selected_cooldown.txt")"
route_max_triggers="$(tr -d '[:space:]' <"${P151}/selected_max_triggers.txt")"
mkdir -p "${OUT}/policy_logs" "${OUT}/trainheldout" "${CMP}" "${RL_ROOT}/cache/xdg-runtime"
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
    --anchor-weight 1.0 --chunk-exec-steps 4 --position-only-tasks reach_target \
    --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
    --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
    --keypose-route-checkpoint "${CHECKPOINT}" --keypose-route-tasks "${tasks[@]}" \
    --keypose-route-window "${route_window}" --keypose-route-threshold "${route_threshold}" \
    --keypose-route-min-step "${route_min_step}" --keypose-route-horizon 4 \
    --keypose-route-cooldown "${route_cooldown}" --keypose-route-max-triggers "${route_max_triggers}" \
    --keypose-route-limit-scale "${route_scale}" \
    --keypose-route-action-scale "${action_scale}" >"${log}" 2>&1 </dev/null &
  policy_pids+=("$!"); echo "$!" >"${OUT}/policy_logs/port_${port}.pid"
done

for _ in $(seq 1 360); do
  ready=0
  for index in $(seq 0 5); do
    port=$((PORT_BASE + index)); pid="${policy_pids[$index]}"; log="${OUT}/policy_logs/port_${port}.log"
    if grep -q 'serving official 8-D actions' "${log}"; then ready=$((ready + 1))
    elif ! kill -0 "${pid}" 2>/dev/null; then cat "${log}" >&2; exit 3; fi
  done
  [[ "${ready}" -eq 6 ]] && break
  sleep 1
done
[[ "${ready:-0}" -eq 6 ]] || exit 4

for index in $(seq 0 5); do
  task_index=$((index / 2)); trial=$((index % 2)); task="${tasks[$task_index]}"
  seed=$((730080 + trial)); port=$((PORT_BASE + index)); display=$((DISPLAY_BASE + index))
  shard="${OUT}/trainheldout/${task}_seed${seed}"; mkdir -p "${shard}/videos"
  (
    cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"
    export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks "${task}" --variations 0 --episodes-per-variation 1 \
      --seed-base "${seed}" --max-steps 400 --image-size 64 --use-point-cloud \
      --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 --port "${port}" \
      --video-dir "${shard}/videos" --results-json "${shard}/${task}.json"
  ) >"${shard}/evaluator.log" 2>&1 &
  eval_pids+=("$!")
done

runner_rc=0
for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done

/root/miniconda3/envs/libero/bin/python - "${OUT}" "${CMP}" "${P130}" "${P151}" "${route_scale}" "${action_scale}" "${route_schedule}" <<'PY'
import json, pathlib, sys
out, cmp_dir, p130, p151 = map(pathlib.Path, sys.argv[1:5]); scale=float(sys.argv[5])
action_scale=float(sys.argv[6]); schedule=sys.argv[7]
def aggregate(source):
    rows=[]
    for path in sorted(source.glob("*_seed*/*.json")):
        rows.extend(json.loads(path.read_text()).get("rollouts", []))
    per={}
    for rollout in rows:
        row=per.setdefault(rollout["task"],{"successes":0,"trials":0,"errors":0,"recoveries":0,"steps":0})
        row["successes"]+=int(bool(rollout.get("success"))); row["trials"]+=1
        row["errors"]+=int(bool(rollout.get("error"))); row["recoveries"]+=int(rollout.get("recovery_count",0)); row["steps"]+=int(rollout.get("steps",0))
    for row in per.values(): row["success_rate"]=row["successes"]/row["trials"]
    return {"per_task":per,"successes":sum(x["successes"] for x in per.values()),"trials":sum(x["trials"] for x in per.values()),"errors":sum(x["errors"] for x in per.values()),"recoveries":sum(x["recoveries"] for x in per.values()),"steps":sum(x["steps"] for x in per.values())}
warm=aggregate(out/"trainheldout")
if warm["trials"] != 6: raise RuntimeError(f"incomplete warm-full gate: {warm}")
summary={"schema":"sparseroute-wam.rlbench-phase143-full90-warmfull-trainheldout.v2","selection_split":"trainheldout","validation_used":False,"sealed_test_used":False,"route_scale":scale,"action_scale":action_scale,"route_schedule":schedule,**warm}
tmp=out/"trainheldout_summary.json.tmp"; tmp.write_text(json.dumps(summary,indent=2)+"\n"); tmp.replace(out/"trainheldout_summary.json")
prior=json.loads((p151/"summary.json").read_text())
baseline=prior["configs"][prior["selected"]]
if baseline["trials"] != 6: raise RuntimeError(f"incomplete paired full90 baseline: {baseline}")
configs={"baseline_full90":baseline,"warmfull_full90":warm}
selected=min(configs,key=lambda n:(-configs[n]["successes"],configs[n]["errors"],configs[n]["recoveries"],configs[n]["steps"],0 if n=="baseline_full90" else 1))
payload={"schema":"sparseroute-wam.rlbench-phase144-full90-warm-ablation.v3","selection_split":"trainheldout","train_seed_range":[730000,730099],"training_demo_seeds":[730000,730079],"paired_rollout_seeds":prior["paired_rollout_seeds"],"validation_used":False,"sealed_test_used":False,"route_scale":scale,"action_scale":action_scale,"route_schedule":schedule,"offline_scores":{"baseline_full90":json.loads((p130/"point_r256"/"summary.json").read_text())["best_selection_score"],"warmfull_full90":json.loads((p130/"point_r256_warmfull"/"summary.json").read_text())["best_selection_score"]},"configs":configs,"selected":selected}
tmp=cmp_dir/"summary.json.tmp"; tmp.write_text(json.dumps(payload,indent=2)+"\n"); tmp.replace(cmp_dir/"summary.json"); (cmp_dir/"selected.txt").write_text(selected+"\n")
print(json.dumps(payload,indent=2))
PY

exit "${runner_rc}"
