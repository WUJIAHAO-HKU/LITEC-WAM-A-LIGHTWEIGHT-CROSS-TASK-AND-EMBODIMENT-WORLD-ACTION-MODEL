#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P131="${ROOT}/results/phase131_rlbench_point_route_full90_gate"
P153="${ROOT}/results/phase153_rlbench_progress_point_route_full90"
P158="${ROOT}/results/phase158_rlbench_progress_motion_balanced_full90"
P154="${ROOT}/results/phase154_rlbench_progress_point_route_gate"
OUT="${ROOT}/results/phase155_rlbench_progress_six_task_gate"
PORT_BASE="${PORT_BASE:-13600}"
DISPLAY_BASE="${DISPLAY_BASE:-780}"

while [[ ! -s "${P154}/summary.json" || ! -s "${P154}/selected.txt" \
        || ! -s "${P131}/point_r256/trainheldout_summary.json" ]]; do sleep 30; done
selected="$(tr -d '[:space:]' <"${P154}/selected.txt")"
mkdir -p "${OUT}"

if [[ "${selected}" == phase151_selected ]]; then
  /root/miniconda3/envs/libero/bin/python - "${P131}" "${OUT}" <<'PY'
import json,pathlib,sys
p131,out=map(pathlib.Path,sys.argv[1:]); path=next(p131.glob("*/trainheldout_summary.json")); baseline=json.loads(path.read_text())
payload={"schema":"sparseroute-wam.rlbench-phase155-progress-six-task-gate.v2","selection_split":"trainheldout","train_seed_range":[730000,730099],"training_demo_seeds":[730000,730079],"paired_rollout_seeds":[730080,730081,730082],"validation_used":False,"sealed_test_used":False,"evaluation_skipped":"phase154 selected the paired full90 baseline","configs":{"baseline_full90":baseline},"selected":"baseline_full90"}
tmp=out/"summary.json.tmp"; tmp.write_text(json.dumps(payload,indent=2)+"\n"); tmp.replace(out/"summary.json"); (out/"selected.txt").write_text("baseline_full90\n")
PY
  exit 0
fi

case "${selected}" in
  progress_h4_cont_l025) checkpoint_root="${P153}"; checkpoint_name=progress_h4_r256; horizon=4; limit_scale=0.25 ;;
  progress_h4_cont_l100) checkpoint_root="${P153}"; checkpoint_name=progress_h4_r256; horizon=4; limit_scale=1.0 ;;
  progress_h8_cont_l025) checkpoint_root="${P153}"; checkpoint_name=progress_h8_r256; horizon=8; limit_scale=0.25 ;;
  progress_h8_cont_l100) checkpoint_root="${P153}"; checkpoint_name=progress_h8_r256; horizon=8; limit_scale=1.0 ;;
  motion_h4_cont_l025) checkpoint_root="${P158}"; checkpoint_name=motion_h4_r256; horizon=4; limit_scale=0.25 ;;
  motion_h4_cont_l100) checkpoint_root="${P158}"; checkpoint_name=motion_h4_r256; horizon=4; limit_scale=1.0 ;;
  motion_h8_cont_l025) checkpoint_root="${P158}"; checkpoint_name=motion_h8_r256; horizon=8; limit_scale=0.25 ;;
  motion_h8_cont_l100) checkpoint_root="${P158}"; checkpoint_name=motion_h8_r256; horizon=8; limit_scale=1.0 ;;
  *) echo "unexpected Phase154 selection: ${selected}" >&2; exit 7 ;;
esac
checkpoint="${checkpoint_root}/${checkpoint_name}/route_best.pt"
[[ -s "${checkpoint}" ]] || { echo "missing checkpoint: ${checkpoint}" >&2; exit 8; }

tasks=(open_box open_microwave open_fridge pick_and_lift plug_charger_in_power_supply toilet_seat_up)
mkdir -p "${OUT}/${selected}/policy_logs" "${OUT}/${selected}/trainheldout" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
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

for index in $(seq 0 5); do
  port=$((PORT_BASE + index)); log="${OUT}/${selected}/policy_logs/port_${port}.log"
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
  for index in $(seq 0 5); do
    port=$((PORT_BASE + index)); pid="${policy_pids[$index]}"; log="${OUT}/${selected}/policy_logs/port_${port}.log"
    if grep -q 'serving official 8-D actions' "${log}"; then ready=$((ready + 1))
    elif ! kill -0 "${pid}" 2>/dev/null; then cat "${log}" >&2; exit 3; fi
  done
  [[ "${ready}" -eq 6 ]] && break; sleep 1
done
[[ "${ready:-0}" -eq 6 ]] || exit 4

runner_rc=0
for trial in 0 1 2; do
  eval_pids=()
  for task_index in $(seq 0 5); do
    task="${tasks[$task_index]}"; seed=$((730080 + trial))
    port=$((PORT_BASE + task_index)); display=$((DISPLAY_BASE + task_index))
    shard="${OUT}/${selected}/trainheldout/${task}_seed${seed}"; mkdir -p "${shard}/videos"
    (cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"; export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"; "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py --tasks "${task}" --variations 0 --episodes-per-variation 1 --seed-base "${seed}" --max-steps 400 --image-size 64 --use-point-cloud --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 --port "${port}" --video-dir "${shard}/videos" --results-json "${shard}/${task}.json") >"${shard}/evaluator.log" 2>&1 &
    eval_pids+=("$!")
  done
  for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done
done

/root/miniconda3/envs/libero/bin/python - "${P131}" "${OUT}" "${selected}" "${horizon}" "${limit_scale}" <<'PY'
import json,pathlib,sys
p131,out=map(pathlib.Path,sys.argv[1:3]); name=sys.argv[3]; horizon=int(sys.argv[4]); limit_scale=float(sys.argv[5])
baseline=json.loads(next(p131.glob("*/trainheldout_summary.json")).read_text()); per={}
for path in sorted((out/name/"trainheldout").glob("*_seed*/*.json")):
 for x in json.loads(path.read_text()).get("rollouts",[]):
  r=per.setdefault(x["task"],{"successes":0,"trials":0,"errors":0,"recoveries":0,"steps":0}); r["successes"]+=int(bool(x.get("success"))); r["trials"]+=1; r["errors"]+=int(bool(x.get("error"))); r["recoveries"]+=int(x.get("recovery_count",0)); r["steps"]+=int(x.get("steps",0))
for r in per.values(): r["success_rate"]=r["successes"]/r["trials"]
progress={"settings":{"schedule":"continuous","horizon":horizon,"limit_scale":limit_scale,"action_scale":1.0},"per_task":per,"successes":sum(r["successes"] for r in per.values()),"trials":sum(r["trials"] for r in per.values()),"errors":sum(r["errors"] for r in per.values()),"recoveries":sum(r["recoveries"] for r in per.values()),"steps":sum(r["steps"] for r in per.values())}
if progress["trials"]!=18: raise RuntimeError(f"incomplete progress six-task gate: {progress}")
configs={"baseline_full90":baseline,name:progress}; selected=min(configs,key=lambda n:(-configs[n]["successes"],configs[n]["errors"],0 if n=="baseline_full90" else 1))
payload={"schema":"sparseroute-wam.rlbench-phase155-progress-six-task-gate.v2","selection_split":"trainheldout","train_seed_range":[730000,730099],"training_demo_seeds":[730000,730079],"paired_rollout_seeds":[730080,730081,730082],"validation_used":False,"sealed_test_used":False,"configs":configs,"selected":selected}
tmp=out/"summary.json.tmp"; tmp.write_text(json.dumps(payload,indent=2)+"\n"); tmp.replace(out/"summary.json"); (out/"selected.txt").write_text(selected+"\n"); print(json.dumps(payload,indent=2))
PY
exit "${runner_rc}"
