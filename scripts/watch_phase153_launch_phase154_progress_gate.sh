#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P151="${ROOT}/results/phase151_rlbench_point_route_forced_schedule_gate"
P153="${ROOT}/results/phase153_rlbench_progress_point_route_full90"
P158="${ROOT}/results/phase158_rlbench_progress_motion_balanced_full90"
P144="${ROOT}/results/phase144_rlbench_point_route_warm_ablation"
OUT="${ROOT}/results/phase154_rlbench_progress_point_route_gate"
PORT_BASE="${PORT_BASE:-13500}"
DISPLAY_BASE="${DISPLAY_BASE:-760}"

for config in progress_h4_r256 progress_h8_r256; do
  while [[ ! -s "${P153}/${config}/summary.json" || ! -s "${P153}/${config}/route_best.pt" ]]; do sleep 30; done
done
for config in motion_h4_r256 motion_h8_r256; do
  while [[ ! -s "${P158}/${config}/summary.json" || ! -s "${P158}/${config}/route_best.pt" ]]; do sleep 30; done
done
while [[ ! -s "${P151}/summary.json" || ! -s "${P151}/selected_schedule.txt" ]]; do sleep 20; done
while [[ ! -s "${P144}/summary.json" ]]; do sleep 30; done
route_scale="$(tr -d '[:space:]' <"${P151}/route_scale.txt")"
action_scale="$(tr -d '[:space:]' <"${P151}/selected_action_scale.txt")"
route_window="$(tr -d '[:space:]' <"${P151}/selected_window.txt")"
route_threshold="$(tr -d '[:space:]' <"${P151}/selected_threshold.txt")"
route_min_step="$(tr -d '[:space:]' <"${P151}/selected_min_step.txt")"
route_cooldown="$(tr -d '[:space:]' <"${P151}/selected_cooldown.txt")"
route_max_triggers="$(tr -d '[:space:]' <"${P151}/selected_max_triggers.txt")"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"; chmod 700 "${RL_ROOT}/cache/xdg-runtime"

tasks=(open_box pick_and_lift plug_charger_in_power_supply)
names=(progress_h4_cont_l025 progress_h4_cont_l100 progress_h8_cont_l025 progress_h8_cont_l100 motion_h4_cont_l025 motion_h4_cont_l100 motion_h8_cont_l025 motion_h8_cont_l100)
checkpoint_roots=("${P153}" "${P153}" "${P153}" "${P153}" "${P158}" "${P158}" "${P158}" "${P158}")
checkpoints=(progress_h4_r256 progress_h4_r256 progress_h8_r256 progress_h8_r256 motion_h4_r256 motion_h4_r256 motion_h8_r256 motion_h8_r256)
horizons=(4 4 8 8 4 4 8 8)
limit_scales=(0.25 1.0 0.25 1.0 0.25 1.0 0.25 1.0)
policy_pids=(); runner_rc=0
cleanup(){
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    [[ "${cmd}" == *run_eiwam_rlbench.py* && ( "${cmd}" == *phase153_rlbench_progress_point_route_full90* || "${cmd}" == *phase158_rlbench_progress_motion_balanced_full90* ) ]] && kill "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT
cd "${ROOT}"; export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
for config_index in "${!names[@]}"; do
  name="${names[$config_index]}"; checkpoint_name="${checkpoints[$config_index]}"
  horizon="${horizons[$config_index]}"; limit_scale="${limit_scales[$config_index]}"
  checkpoint="${checkpoint_roots[$config_index]}/${checkpoint_name}/route_best.pt"
  config_start=$((config_index * 6)); mkdir -p "${OUT}/${name}/policy_logs" "${OUT}/${name}/trainheldout"
  for local_index in $(seq 0 5); do
    policy_index=$((config_start + local_index)); port=$((PORT_BASE + policy_index)); log="${OUT}/${name}/policy_logs/port_${port}.log"
    nohup /root/miniconda3/envs/libero/bin/python -u scripts/run_eiwam_rlbench.py \
      --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
      --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${port}" \
      --anchor-weight 1.0 --chunk-exec-steps 4 --position-only-tasks reach_target \
      --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
      --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
      --keypose-route-checkpoint "${checkpoint}" --keypose-route-tasks "${tasks[@]}" \
      --keypose-route-window 2 --keypose-route-threshold 1.0 \
      --keypose-route-min-step 2 --keypose-route-horizon "${horizon}" \
      --keypose-route-cooldown 0 --keypose-route-max-triggers 0 \
      --keypose-route-limit-scale "${limit_scale}" --keypose-route-action-scale 1.0 >"${log}" 2>&1 </dev/null &
    policy_pids+=("$!"); echo "$!" >"${OUT}/${name}/policy_logs/port_${port}.pid"
  done
  for _ in $(seq 1 360); do
    ready=0
    for policy_index in $(seq "${config_start}" $((config_start + 5))); do
      port=$((PORT_BASE + policy_index)); pid="${policy_pids[$policy_index]}"; log="${OUT}/${name}/policy_logs/port_${port}.log"
      if grep -q 'serving official 8-D actions' "${log}"; then ready=$((ready + 1))
      elif ! kill -0 "${pid}" 2>/dev/null; then cat "${log}" >&2; exit 3; fi
    done
    [[ "${ready}" -eq 6 ]] && break; sleep 1
  done
  [[ "${ready:-0}" -eq 6 ]] || exit 4
  eval_pids=()
  for task_index in 0 1 2; do
    task="${tasks[$task_index]}"
    for trial in 0 1; do
      local_index=$((task_index * 2 + trial)); policy_index=$((config_start + local_index)); seed=$((730080 + trial))
      port=$((PORT_BASE + policy_index)); display=$((DISPLAY_BASE + local_index)); shard="${OUT}/${name}/trainheldout/${task}_seed${seed}"; mkdir -p "${shard}/videos"
      (cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"; export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"; "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py --tasks "${task}" --variations 0 --episodes-per-variation 1 --seed-base "${seed}" --max-steps 400 --image-size 64 --use-point-cloud --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 --port "${port}" --video-dir "${shard}/videos" --results-json "${shard}/${task}.json") >"${shard}/evaluator.log" 2>&1 &
      eval_pids+=("$!")
    done
  done
  for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done
  for policy_index in $(seq "${config_start}" $((config_start + 5))); do kill "${policy_pids[$policy_index]}" 2>/dev/null || true; done
done

/root/miniconda3/envs/libero/bin/python - "${P151}" "${P153}" "${P158}" "${OUT}" <<'PY'
import json,pathlib,sys
p151,p153,p158,root=map(pathlib.Path,sys.argv[1:]); prior=json.loads((p151/"summary.json").read_text()); configs={"phase151_selected":prior["configs"][prior["selected"]]}
specs={
 "progress_h4_cont_l025":(p153,"progress_h4_r256",4,0.25),
 "progress_h4_cont_l100":(p153,"progress_h4_r256",4,1.0),
 "progress_h8_cont_l025":(p153,"progress_h8_r256",8,0.25),
 "progress_h8_cont_l100":(p153,"progress_h8_r256",8,1.0),
 "motion_h4_cont_l025":(p158,"motion_h4_r256",4,0.25),
 "motion_h4_cont_l100":(p158,"motion_h4_r256",4,1.0),
 "motion_h8_cont_l025":(p158,"motion_h8_r256",8,0.25),
 "motion_h8_cont_l100":(p158,"motion_h8_r256",8,1.0),
}
for name,(checkpoint_root,checkpoint_name,horizon,limit_scale) in specs.items():
 rows=[]
 for path in sorted((root/name/"trainheldout").glob("*_seed*/*.json")): rows.extend(json.loads(path.read_text()).get("rollouts",[]))
 per={}
 for x in rows:
  r=per.setdefault(x["task"],{"successes":0,"trials":0,"errors":0,"recoveries":0,"steps":0}); r["successes"]+=int(bool(x.get("success"))); r["trials"]+=1; r["errors"]+=int(bool(x.get("error"))); r["recoveries"]+=int(x.get("recovery_count",0)); r["steps"]+=int(x.get("steps",0))
 for r in per.values(): r["success_rate"]=r["successes"]/r["trials"]
 configs[name]={"settings":{"schedule":"continuous","window":2,"threshold":1.0,"min_step":2,"cooldown":0,"max_triggers":0,"action_scale":1.0,"limit_scale":limit_scale},"horizon":horizon,"checkpoint":checkpoint_name,"offline_selection_score":json.loads((checkpoint_root/checkpoint_name/"summary.json").read_text())["best_selection_score"],"per_task":per,"successes":sum(r["successes"] for r in per.values()),"trials":sum(r["trials"] for r in per.values()),"errors":sum(r["errors"] for r in per.values()),"recoveries":sum(r["recoveries"] for r in per.values()),"steps":sum(r["steps"] for r in per.values())}
if any(x["trials"]!=6 for x in configs.values()): raise RuntimeError(f"incomplete progress gate: {configs}")
selected=min(configs,key=lambda n:(-configs[n]["successes"],configs[n]["errors"],configs[n]["recoveries"],configs[n]["steps"],0 if n.startswith("progress") else 1))
progress_names=[n for n in configs if n!="phase151_selected"]
selected_progress=min(progress_names,key=lambda n:(-configs[n]["successes"],configs[n]["errors"],configs[n]["recoveries"],configs[n]["steps"],configs[n]["offline_selection_score"]))
payload={"schema":"sparseroute-wam.rlbench-phase154-progress-route-gate.v3","selection_split":"trainheldout","train_seed_range":[730000,730099],"training_demo_seeds":[730000,730079],"paired_rollout_seeds":[730080,730081],"validation_used":False,"sealed_test_used":False,"configs":configs,"selected":selected,"selected_progress":selected_progress}
(root/"selected.txt").write_text(selected+"\n"); (root/"selected_progress.txt").write_text(selected_progress+"\n"); tmp=root/"summary.json.tmp"; tmp.write_text(json.dumps(payload,indent=2)+"\n"); tmp.replace(root/"summary.json"); print(json.dumps(payload,indent=2))
PY
exit "${runner_rc}"
