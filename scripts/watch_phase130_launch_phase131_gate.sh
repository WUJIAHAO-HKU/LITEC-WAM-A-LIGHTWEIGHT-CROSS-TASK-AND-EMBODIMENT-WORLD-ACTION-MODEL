#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"; RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P130="${ROOT}/results/phase130_rlbench_point_route_full90_sweep"; P142="${ROOT}/results/phase142_rlbench_point_route_scale_gate_isolated_after_full90"; P151="${ROOT}/results/phase151_rlbench_point_route_forced_schedule_gate"; OUT="${ROOT}/results/phase131_rlbench_point_route_full90_gate"; PORT_BASE="${PORT_BASE:-13000}"; DISPLAY_BASE="${DISPLAY_BASE:-500}"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"; chmod 700 "${RL_ROOT}/cache/xdg-runtime"
for config in point_r128 point_r256 point_r256_posefrozen point_r256_warmfull; do while [[ ! -f "${P130}/${config}/summary.json" ]]; do sleep 30; done; done
while [[ ! -s "${P142}/summary.json" || ! -s "${P142}/selected_scale.txt" ]]; do sleep 30; done
while [[ ! -s "${P151}/summary.json" || ! -s "${P151}/selected_schedule.txt" ]]; do sleep 30; done
selected="$(/root/miniconda3/envs/libero/bin/python - "${P130}" <<'PY'
import json,pathlib,sys
r=pathlib.Path(sys.argv[1]); names=('point_r128','point_r256','point_r256_posefrozen','point_r256_warmfull'); print(min(names,key=lambda n:json.loads((r/n/'summary.json').read_text())['best_selection_score']))
PY
)"; echo "${selected}" >"${OUT}/offline_selected.txt"; checkpoint="${P130}/${selected}/route_best.pt"
route_scale="$(tr -d '[:space:]' <"${P142}/selected_scale.txt")"
action_scale="$(tr -d '[:space:]' <"${P151}/selected_action_scale.txt")"
case "${route_scale}" in 1.0|0.5|0.25) ;; *) echo "invalid Phase142 route scale: ${route_scale}" >&2; exit 6 ;; esac
case "${action_scale}" in 1.0|0.5|0.25) ;; *) echo "invalid Phase150 action scale: ${action_scale}" >&2; exit 8 ;; esac
echo "${route_scale}" >"${OUT}/route_scale_selected.txt"
echo "${action_scale}" >"${OUT}/action_scale_selected.txt"
route_schedule="$(tr -d '[:space:]' <"${P151}/selected_schedule.txt")"
route_window="$(tr -d '[:space:]' <"${P151}/selected_window.txt")"
route_threshold="$(tr -d '[:space:]' <"${P151}/selected_threshold.txt")"
route_min_step="$(tr -d '[:space:]' <"${P151}/selected_min_step.txt")"
route_cooldown="$(tr -d '[:space:]' <"${P151}/selected_cooldown.txt")"
route_max_triggers="$(tr -d '[:space:]' <"${P151}/selected_max_triggers.txt")"
echo "${route_schedule}" >"${OUT}/route_schedule_selected.txt"
tasks=(open_box open_microwave open_fridge pick_and_lift plug_charger_in_power_supply toilet_seat_up); policy_pids=(); eval_pids=()
cleanup(){ for pid in "${policy_pids[@]:-}"; do cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"; if [[ "${cmd}" == *'run_eiwam_rlbench.py'* && "${cmd}" == *"${checkpoint}"* ]]; then kill "${pid}" 2>/dev/null || true; fi; done; }; trap cleanup EXIT
for index in $(seq 0 5); do port=$((PORT_BASE+index)); "${ROOT}/scripts/launch_phase131_point_route_server.sh" "${checkpoint}" "${port}" "${selected}" "${route_scale}" "${action_scale}" "${route_window}" "${route_threshold}" "${route_min_step}" "${route_cooldown}" "${route_max_triggers}"; policy_pids+=("$(cat "${OUT}/${selected}/policy_logs/port_${port}.pid")"); done
runner_rc=0
for trial in 0 1 2; do
  eval_pids=()
  for task_index in $(seq 0 5); do
    task="${tasks[$task_index]}"; seed=$((730080 + trial)); port=$((PORT_BASE+task_index)); display=$((DISPLAY_BASE+task_index)); pid="${policy_pids[$task_index]}"; shard="${OUT}/${selected}/trainheldout/${task}_seed${seed}"; mkdir -p "${shard}/videos"
    cmd="$(ps -p "${pid}" -o cmd= || true)"; if [[ "${cmd}" != *"--port ${port}"* || "${cmd}" != *"${checkpoint}"* ]]; then echo "unverified phase131 pid=${pid}" >&2; exit 5; fi
    (cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"; export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"; "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py --tasks "${task}" --variations 0 --episodes-per-variation 1 --seed-base "${seed}" --max-steps 400 --image-size 64 --use-point-cloud --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 --port "${port}" --video-dir "${shard}/videos" --results-json "${shard}/${task}.json") >"${shard}/evaluator.log" 2>&1 & eval_pids+=("$!")
  done
  for eval_pid in "${eval_pids[@]}"; do if ! wait "${eval_pid}"; then runner_rc=1; fi; done
done
/root/miniconda3/envs/libero/bin/python - "${OUT}/${selected}" "${selected}" "${route_scale}" "${action_scale}" "${route_schedule}" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]); per={}
for p in sorted((root/'trainheldout').glob('*_seed*/*.json')):
 for x in json.loads(p.read_text()).get('rollouts',[]):
  r=per.setdefault(x['task'],{'successes':0,'trials':0,'errors':0}); r['successes']+=int(bool(x.get('success'))); r['trials']+=1; r['errors']+=int(bool(x.get('error')))
for r in per.values(): r['success_rate']=r['successes']/r['trials']
macro=sum(r['success_rate'] for r in per.values())/len(per) if per else 0.0
out={'schema':'sparseroute-wam.rlbench-phase131-point-full90-trainheldout.v2','config':sys.argv[2],'route_scale':float(sys.argv[3]),'action_scale':float(sys.argv[4]),'route_schedule':sys.argv[5],'selection_split':'trainheldout','train_seed_range':[730000,730099],'training_demo_seeds':[730000,730079],'rollout_seeds':[730080,730081,730082],'validation_used':False,'sealed_test_used':False,'per_task':per,'macro_task_success_rate':macro,'successes':sum(r['successes'] for r in per.values()),'trials':sum(r['trials'] for r in per.values()),'errors':sum(r['errors'] for r in per.values())}
(root/'trainheldout_summary.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
PY
exit "${runner_rc}"
