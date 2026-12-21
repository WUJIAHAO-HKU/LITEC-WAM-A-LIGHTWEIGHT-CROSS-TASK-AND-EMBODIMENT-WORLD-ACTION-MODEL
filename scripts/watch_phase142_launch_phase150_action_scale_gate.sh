#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P130="${ROOT}/results/phase130_rlbench_point_route_full90_sweep"
P142="${ROOT}/results/phase142_rlbench_point_route_scale_gate_isolated_after_full90"
OUT="${ROOT}/results/phase150_rlbench_point_route_action_scale_gate"
PORT_BASE="${PORT_BASE:-13350}"
DISPLAY_BASE="${DISPLAY_BASE:-720}"

while [[ ! -s "${P142}/summary.json" || ! -s "${P142}/selected_scale.txt" ]]; do sleep 20; done
offline_selected="$(tr -d '[:space:]' <"${P142}/offline_selected.txt")"
limit_scale="$(tr -d '[:space:]' <"${P142}/selected_scale.txt")"
checkpoint="${P130}/${offline_selected}/route_best.pt"
[[ -s "${checkpoint}" ]] || { echo "missing Phase130 checkpoint: ${checkpoint}" >&2; exit 8; }
case "${limit_scale}" in 1.0|0.5|0.25) ;; *) echo "invalid limit scale: ${limit_scale}" >&2; exit 9 ;; esac

mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
printf '%s\n' "${offline_selected}" >"${OUT}/offline_selected.txt"
printf '%s\n' "${limit_scale}" >"${OUT}/limit_scale.txt"
tasks=(open_box pick_and_lift plug_charger_in_power_supply)
names=(action050 action025)
action_scales=(0.5 0.25)
policy_pids=()
runner_rc=0

cleanup() {
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    if [[ "${cmd}" == *run_eiwam_rlbench.py* && "${cmd}" == *"${checkpoint}"* ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
for config_index in 0 1; do
  name="${names[$config_index]}"; action_scale="${action_scales[$config_index]}"
  config_start=$((config_index * 6))
  mkdir -p "${OUT}/${name}/policy_logs" "${OUT}/${name}/trainheldout"
  for local_index in $(seq 0 5); do
    policy_index=$((config_start + local_index)); port=$((PORT_BASE + policy_index))
    log="${OUT}/${name}/policy_logs/port_${port}.log"
    nohup /root/miniconda3/envs/libero/bin/python -u scripts/run_eiwam_rlbench.py \
      --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
      --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${port}" \
      --anchor-weight 1.0 --chunk-exec-steps 4 --position-only-tasks reach_target \
      --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
      --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
      --keypose-route-checkpoint "${checkpoint}" --keypose-route-tasks "${tasks[@]}" \
      --keypose-route-window 2 --keypose-route-threshold 1.0 \
      --keypose-route-min-step 2 --keypose-route-horizon 4 \
      --keypose-route-cooldown 0 --keypose-route-max-triggers 100 \
      --keypose-route-limit-scale "${limit_scale}" \
      --keypose-route-action-scale "${action_scale}" >"${log}" 2>&1 </dev/null &
    policy_pids+=("$!"); echo "$!" >"${OUT}/${name}/policy_logs/port_${port}.pid"
  done
  for _ in $(seq 1 360); do
    ready=0
    for policy_index in $(seq "${config_start}" $((config_start + 5))); do
      port=$((PORT_BASE + policy_index)); pid="${policy_pids[$policy_index]}"
      log="${OUT}/${name}/policy_logs/port_${port}.log"
      if grep -q 'serving official 8-D actions' "${log}"; then ready=$((ready + 1))
      elif ! kill -0 "${pid}" 2>/dev/null; then cat "${log}" >&2; exit 3; fi
    done
    [[ "${ready}" -eq 6 ]] && break
    sleep 1
  done
  [[ "${ready:-0}" -eq 6 ]] || exit 4
  eval_pids=()
  for task_index in 0 1 2; do
    task="${tasks[$task_index]}"
    for trial in 0 1; do
      local_index=$((task_index * 2 + trial)); policy_index=$((config_start + local_index))
      seed=$((731000 + task_index * 10 + trial)); port=$((PORT_BASE + policy_index)); display=$((DISPLAY_BASE + local_index))
      shard="${OUT}/${name}/trainheldout/${task}_seed${seed}"; mkdir -p "${shard}/videos"
      (
        cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"
        export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
        "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
          --tasks "${task}" --variations 0 --episodes-per-variation 1 \
          --seed-base "${seed}" --max-steps 400 --image-size 64 --use-point-cloud \
          --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 \
          --port "${port}" --video-dir "${shard}/videos" --results-json "${shard}/${task}.json"
      ) >"${shard}/evaluator.log" 2>&1 &
      eval_pids+=("$!")
    done
  done
  for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done
  for policy_index in $(seq "${config_start}" $((config_start + 5))); do kill "${policy_pids[$policy_index]}" 2>/dev/null || true; done
done

/root/miniconda3/envs/libero/bin/python - "${P142}" "${OUT}" <<'PY'
import json,pathlib,sys
p142,root=map(pathlib.Path,sys.argv[1:]); clip=json.loads((p142/"summary.json").read_text())
sources={"action100":p142/clip["selected"]/"trainheldout","action050":root/"action050"/"trainheldout","action025":root/"action025"/"trainheldout"}
scales={"action100":1.0,"action050":0.5,"action025":0.25}; configs={}
for name,source in sources.items():
 rows=[]
 for path in sorted(source.glob("*_seed*/*.json")): rows.extend(json.loads(path.read_text()).get("rollouts",[]))
 per={}
 for rollout in rows:
  row=per.setdefault(rollout["task"],{"successes":0,"trials":0,"errors":0,"recoveries":0,"steps":0})
  row["successes"]+=int(bool(rollout.get("success"))); row["trials"]+=1; row["errors"]+=int(bool(rollout.get("error"))); row["recoveries"]+=int(rollout.get("recovery_count",0)); row["steps"]+=int(rollout.get("steps",0))
 for row in per.values(): row["success_rate"]=row["successes"]/row["trials"]
 configs[name]={"action_scale":scales[name],"per_task":per,"successes":sum(x["successes"] for x in per.values()),"trials":sum(x["trials"] for x in per.values()),"errors":sum(x["errors"] for x in per.values()),"recoveries":sum(x["recoveries"] for x in per.values()),"steps":sum(x["steps"] for x in per.values())}
if any(row["trials"]!=6 for row in configs.values()): raise RuntimeError(f"incomplete action-scale gate: {configs}")
selected=min(configs,key=lambda name:(-configs[name]["successes"],configs[name]["errors"],configs[name]["recoveries"],configs[name]["steps"],-configs[name]["action_scale"]))
payload={"schema":"sparseroute-wam.rlbench-phase150-action-scale-gate.v1","selection_split":"trainheldout","validation_used":False,"sealed_test_used":False,"offline_selected":(root/"offline_selected.txt").read_text().strip(),"limit_scale":float((root/"limit_scale.txt").read_text()),"paired_seeds":[731000,731001,731010,731011,731020,731021],"configs":configs,"selected":selected,"selected_action_scale":configs[selected]["action_scale"]}
(root/"selected_action_scale.txt").write_text(f'{configs[selected]["action_scale"]}\n')
tmp=root/"summary.json.tmp"; tmp.write_text(json.dumps(payload,indent=2)+"\n"); tmp.replace(root/"summary.json"); print(json.dumps(payload,indent=2))
PY
exit "${runner_rc}"
