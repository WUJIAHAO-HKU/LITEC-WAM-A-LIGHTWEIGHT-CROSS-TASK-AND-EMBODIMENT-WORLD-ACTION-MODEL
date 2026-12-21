#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P147="${ROOT}/results/phase147_rlbench_point_route11_full90_sweep"
P154="${ROOT}/results/phase154_rlbench_progress_point_route_gate"
OUT="${ROOT}/results/phase156_rlbench_progress_route11_gate"
PORT_BASE="${PORT_BASE:-13700}"
DISPLAY_BASE="${DISPLAY_BASE:-820}"

names=(h4_warm010 h4_warm100 h8_warm010 h8_warm100)
for name in "${names[@]}"; do
  while [[ ! -s "${P147}/${name}/summary.json" || ! -s "${P147}/${name}/route_best.pt" ]]; do sleep 30; done
done
while [[ ! -s "${P154}/summary.json" ]]; do sleep 30; done

selected="$(/root/miniconda3/envs/libero/bin/python - "${P147}" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]); names=("h4_warm010","h4_warm100","h8_warm010","h8_warm100")
print(min(names,key=lambda n:json.loads((root/n/"summary.json").read_text())["best_selection_score"]))
PY
)"
case "${selected}" in h4_*) horizon=4 ;; h8_*) horizon=8 ;; *) exit 7 ;; esac
limit_scale="$(/root/miniconda3/envs/libero/bin/python - "${P154}" <<'PY'
import json,pathlib,sys
d=json.loads((pathlib.Path(sys.argv[1])/"summary.json").read_text()); selected=d["selected"]
print(d["configs"].get(selected,{}).get("settings",{}).get("limit_scale",1.0))
PY
)"
checkpoint="${P147}/${selected}/route_best.pt"
tasks=(close_box plug_charger_in_power_supply toilet_seat_down put_umbrella_in_umbrella_stand slide_cabinet_open pick_and_lift open_box open_microwave unplug_charger toilet_seat_up open_fridge)
variations=(0 0 0 0 1 0 0 0 0 0 0)
mkdir -p "${OUT}/${selected}/policy_logs" "${OUT}/${selected}/trainheldout" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
printf '%s\n' "${selected}" >"${OUT}/offline_selected.txt"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
policy_pids=()
cleanup(){
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    [[ "${cmd}" == *run_eiwam_rlbench.py* && "${cmd}" == *"${checkpoint}"* ]] && kill "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT

for local_index in $(seq 0 5); do
  port=$((PORT_BASE + local_index)); log="${OUT}/${selected}/policy_logs/port_${port}.log"
  nohup /root/miniconda3/envs/libero/bin/python -u scripts/run_eiwam_rlbench.py \
    --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
    --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${port}" \
    --anchor-weight 1.0 --chunk-exec-steps 4 --position-only-tasks reach_target \
    --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
    --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
    --keypose-route-checkpoint "${checkpoint}" --keypose-route-tasks "${tasks[@]}" \
    --keypose-route-window 2 --keypose-route-threshold 1.0 --keypose-route-min-step 2 \
    --keypose-route-horizon "${horizon}" --keypose-route-cooldown 0 \
    --keypose-route-max-triggers 0 --keypose-route-limit-scale "${limit_scale}" \
    --keypose-route-action-scale 1.0 >"${log}" 2>&1 </dev/null &
  policy_pids+=("$!")
done

for _ in $(seq 1 360); do
  ready=0
  for local_index in $(seq 0 5); do
    port=$((PORT_BASE + local_index)); pid="${policy_pids[$local_index]}"; log="${OUT}/${selected}/policy_logs/port_${port}.log"
    if grep -q 'serving official 8-D actions' "${log}"; then ready=$((ready + 1))
    elif ! kill -0 "${pid}" 2>/dev/null; then cat "${log}" >&2; exit 3; fi
  done
  [[ "${ready}" -eq 6 ]] && break; sleep 1
done
[[ "${ready:-0}" -eq 6 ]] || exit 4

runner_rc=0
jobs=()
for task_index in "${!tasks[@]}"; do
  for trial in 0 1; do jobs+=("${task_index}:${trial}"); done
done
for batch_start in $(seq 0 6 $((${#jobs[@]} - 1))); do
  eval_pids=()
  for local_index in $(seq 0 5); do
    job_index=$((batch_start + local_index)); [[ "${job_index}" -lt "${#jobs[@]}" ]] || break
    IFS=: read -r task_index trial <<<"${jobs[$job_index]}"
    task="${tasks[$task_index]}"; variation="${variations[$task_index]}"; seed=$((730080 + trial))
    port=$((PORT_BASE + local_index)); display=$((DISPLAY_BASE + local_index)); shard="${OUT}/${selected}/trainheldout/${task}_seed${seed}"; mkdir -p "${shard}/videos"
    (cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"; export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"; "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py --tasks "${task}" --variations "${variation}" --episodes-per-variation 1 --seed-base "${seed}" --max-steps 400 --image-size 64 --use-point-cloud --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 --port "${port}" --video-dir "${shard}/videos" --results-json "${shard}/${task}.json") >"${shard}/evaluator.log" 2>&1 &
    eval_pids+=("$!")
  done
  for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done
done

/root/miniconda3/envs/libero/bin/python - "${P147}" "${OUT}" "${selected}" "${horizon}" "${limit_scale}" <<'PY'
import json,pathlib,sys
p147,out=map(pathlib.Path,sys.argv[1:3]); name=sys.argv[3]; horizon=int(sys.argv[4]); limit_scale=float(sys.argv[5]); per={}
for path in sorted((out/name/"trainheldout").glob("*_seed*/*.json")):
 for x in json.loads(path.read_text()).get("rollouts",[]):
  r=per.setdefault(x["task"],{"successes":0,"trials":0,"errors":0,"recoveries":0,"steps":0}); r["successes"]+=int(bool(x.get("success"))); r["trials"]+=1; r["errors"]+=int(bool(x.get("error"))); r["recoveries"]+=int(x.get("recovery_count",0)); r["steps"]+=int(x.get("steps",0))
for r in per.values(): r["success_rate"]=r["successes"]/r["trials"]
if len(per)!=11 or any(r["trials"]!=2 for r in per.values()): raise RuntimeError(f"incomplete route11 gate: {per}")
macro=sum(r["success_rate"] for r in per.values())/len(per)
payload={"schema":"sparseroute-wam.rlbench-phase156-progress-route11-gate.v1","selection_split":"trainheldout","train_seed_range":[730000,730099],"training_demo_seeds":[730000,730079],"rollout_seeds":[730080,730081],"validation_used":False,"sealed_test_used":False,"offline_selected":name,"offline_selection_score":json.loads((p147/name/"summary.json").read_text())["best_selection_score"],"settings":{"schedule":"continuous","horizon":horizon,"limit_scale":limit_scale,"action_scale":1.0},"per_task":per,"successes":sum(r["successes"] for r in per.values()),"trials":sum(r["trials"] for r in per.values()),"errors":sum(r["errors"] for r in per.values()),"macro_task_success_rate":macro,"ready_for_validation":macro>=0.60}
tmp=out/"summary.json.tmp"; tmp.write_text(json.dumps(payload,indent=2)+"\n"); tmp.replace(out/"summary.json"); print(json.dumps(payload,indent=2))
PY
exit "${runner_rc}"
