#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P130="${ROOT}/results/phase130_rlbench_point_route_full90_sweep"
P149="${ROOT}/results/phase149_rlbench_point_route_temporal_sparse_gate"
OUT="${ROOT}/results/phase151_rlbench_point_route_forced_schedule_gate"
PORT_BASE="${PORT_BASE:-13400}"
DISPLAY_BASE="${DISPLAY_BASE:-740}"

while [[ ! -s "${P149}/summary.json" || ! -s "${P149}/selected_config.txt" ]]; do
  sleep 20
done
offline_selected="$(tr -d '[:space:]' <"${P149}/offline_selected.txt")"
route_scale="$(tr -d '[:space:]' <"${P149}/route_scale.txt")"
checkpoint="${P130}/${offline_selected}/route_best.pt"
[[ -s "${checkpoint}" ]] || { echo "missing checkpoint: ${checkpoint}" >&2; exit 8; }

mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
printf '%s\n' "${offline_selected}" >"${OUT}/offline_selected.txt"
printf '%s\n' "${route_scale}" >"${OUT}/route_scale.txt"

tasks=(open_box pick_and_lift plug_charger_in_power_supply)
names=(reference_sparse40_a050 forced_once40_a100 forced_once80_a100 forced_sparse40_a100 forced_once40_a050)
windows=(12 12 12 12 12)
thresholds=(0.008 1.0 1.0 1.0 1.0)
min_steps=(40 40 80 40 40)
cooldowns=(20 20 20 20 20)
max_triggers=(12 1 1 12 1)
action_scales=(0.5 1.0 1.0 1.0 0.5)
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
for config_index in "${!names[@]}"; do
  name="${names[$config_index]}"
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
      --keypose-route-window "${windows[$config_index]}" \
      --keypose-route-threshold "${thresholds[$config_index]}" \
      --keypose-route-min-step "${min_steps[$config_index]}" \
      --keypose-route-horizon 4 --keypose-route-cooldown "${cooldowns[$config_index]}" \
      --keypose-route-max-triggers "${max_triggers[$config_index]}" \
      --keypose-route-limit-scale "${route_scale}" \
      --keypose-route-action-scale "${action_scales[$config_index]}" >"${log}" 2>&1 </dev/null &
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
      seed=$((730080 + trial)); port=$((PORT_BASE + policy_index))
      display=$((DISPLAY_BASE + local_index)); shard="${OUT}/${name}/trainheldout/${task}_seed${seed}"
      mkdir -p "${shard}/videos"
      (
        cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"
        export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
        "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
          --tasks "${task}" --variations 0 --episodes-per-variation 1 \
          --seed-base "${seed}" --max-steps 400 --image-size 64 --use-point-cloud \
          --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 \
          --port "${port}" --video-dir "${shard}/videos" \
          --results-json "${shard}/${task}.json"
      ) >"${shard}/evaluator.log" 2>&1 &
      eval_pids+=("$!")
    done
  done
  for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done
  for policy_index in $(seq "${config_start}" $((config_start + 5))); do
    kill "${policy_pids[$policy_index]}" 2>/dev/null || true
  done
done

/root/miniconda3/envs/libero/bin/python - "${P149}" "${OUT}" <<'PY'
import json, pathlib, sys
p149, root = map(pathlib.Path, sys.argv[1:])
configs={}
settings={
 "reference_sparse40_a050":{"schedule":"sparse40","action_scale":0.5,"window":12,"threshold":0.008,"min_step":40,"cooldown":20,"max_triggers":12},
 "forced_once40_a100":{"schedule":"forced_once40","action_scale":1.0,"window":12,"threshold":1.0,"min_step":40,"cooldown":20,"max_triggers":1},
 "forced_once80_a100":{"schedule":"forced_once80","action_scale":1.0,"window":12,"threshold":1.0,"min_step":80,"cooldown":20,"max_triggers":1},
 "forced_sparse40_a100":{"schedule":"forced_sparse40","action_scale":1.0,"window":12,"threshold":1.0,"min_step":40,"cooldown":20,"max_triggers":12},
 "forced_once40_a050":{"schedule":"forced_once40","action_scale":0.5,"window":12,"threshold":1.0,"min_step":40,"cooldown":20,"max_triggers":1},
}
for name,cfg in settings.items():
 rows=[]
 for path in sorted((root/name/"trainheldout").glob("*_seed*/*.json")):
  rows.extend(json.loads(path.read_text()).get("rollouts",[]))
 per={}
 for rollout in rows:
  row=per.setdefault(rollout["task"],{"successes":0,"trials":0,"errors":0,"recoveries":0,"steps":0})
  row["successes"]+=int(bool(rollout.get("success"))); row["trials"]+=1
  row["errors"]+=int(bool(rollout.get("error"))); row["recoveries"]+=int(rollout.get("recovery_count",0)); row["steps"]+=int(rollout.get("steps",0))
 for row in per.values(): row["success_rate"]=row["successes"]/row["trials"]
 configs[name]={"settings":cfg,"per_task":per,"successes":sum(x["successes"] for x in per.values()),"trials":sum(x["trials"] for x in per.values()),"errors":sum(x["errors"] for x in per.values()),"recoveries":sum(x["recoveries"] for x in per.values()),"steps":sum(x["steps"] for x in per.values())}
if any(row["trials"] != 6 for row in configs.values()): raise RuntimeError(f"incomplete forced gate: {configs}")
selected=min(configs,key=lambda n:(-configs[n]["successes"],configs[n]["errors"],configs[n]["recoveries"],configs[n]["steps"],0 if "once" in configs[n]["settings"]["schedule"] else 1))
chosen=configs[selected]["settings"]
payload={"schema":"sparseroute-wam.rlbench-phase151-forced-schedule-gate.v2","selection_split":"trainheldout","train_seed_range":[730000,730099],"training_demo_seeds":[730000,730079],"paired_rollout_seeds":[730080,730081],"validation_used":False,"sealed_test_used":False,"offline_selected":(root/"offline_selected.txt").read_text().strip(),"route_scale":float((root/"route_scale.txt").read_text()),"configs":configs,"selected":selected,"selected_settings":chosen}
for key in ("schedule","action_scale","window","threshold","min_step","cooldown","max_triggers"):
 (root/f"selected_{key}.txt").write_text(f"{chosen[key]}\n")
tmp=root/"summary.json.tmp"; tmp.write_text(json.dumps(payload,indent=2)+"\n"); tmp.replace(root/"summary.json")
print(json.dumps(payload,indent=2))
PY

exit "${runner_rc}"
