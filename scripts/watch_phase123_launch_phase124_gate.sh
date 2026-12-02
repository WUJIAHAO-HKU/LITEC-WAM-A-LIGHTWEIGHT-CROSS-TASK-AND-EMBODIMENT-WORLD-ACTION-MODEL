#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P123="${ROOT}/results/phase123_rlbench_spatial_short_horizon_sweep"
OUT="${ROOT}/results/phase124_rlbench_spatial_short_gate"
PORT_BASE="${PORT_BASE:-12940}"; DISPLAY_BASE="${DISPLAY_BASE:-380}"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"; chmod 700 "${RL_ROOT}/cache/xdg-runtime"
for config in lookahead_4_r128 lookahead_4_r256; do
  while [[ ! -f "${P123}/${config}/summary.json" ]]; do sleep 20; done
done
selected="$(/root/miniconda3/envs/libero/bin/python - "${P123}" <<'PY'
import json,pathlib,sys
r=pathlib.Path(sys.argv[1]); names=('lookahead_4_r128','lookahead_4_r256')
print(min(names,key=lambda n:json.loads((r/n/'summary.json').read_text())['best_selection_score']))
PY
)"
echo "${selected}" >"${OUT}/offline_selected.txt"
checkpoint="${P123}/${selected}/route_best.pt"
eval_tasks=(open_box open_box open_box open_box open_box open_microwave open_fridge pick_and_lift plug_charger_in_power_supply toilet_seat_up)
eval_seeds=(730350 730351 730352 730353 730354 730360 730361 730362 730363 730364)
policy_pids=(); eval_pids=()
cleanup() {
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    if [[ "${cmd}" == *'run_eiwam_rlbench.py'* && "${cmd}" == *"${checkpoint}"* ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT
for index in $(seq 0 9); do
  port=$((PORT_BASE+index)); "${ROOT}/scripts/launch_phase124_spatial_short_server.sh" "${checkpoint}" "${port}" "${selected}"
  policy_pids+=("$(cat "${OUT}/${selected}/policy_logs/port_${port}.pid")")
done
for index in $(seq 0 9); do
  task="${eval_tasks[$index]}"; seed="${eval_seeds[$index]}"; port=$((PORT_BASE+index)); display=$((DISPLAY_BASE+index)); pid="${policy_pids[$index]}"
  shard="${OUT}/${selected}/trainheldout/${task}_seed${seed}"; mkdir -p "${shard}/videos"
  cmd="$(ps -p "${pid}" -o cmd= || true)"
  if [[ "${cmd}" != *"--port ${port}"* || "${cmd}" != *"${checkpoint}"* ]]; then echo "unverified phase124 pid=${pid}" >&2; exit 5; fi
  (
    cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"
    export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py --tasks "${task}" --variations 0 \
      --episodes-per-variation 1 --seed-base "${seed}" --max-steps 400 \
      --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 --port "${port}" \
      --video-dir "${shard}/videos" --results-json "${shard}/${task}.json"
  ) >"${shard}/evaluator.log" 2>&1 & eval_pids+=("$!")
done
runner_rc=0; for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done
/root/miniconda3/envs/libero/bin/python - "${OUT}/${selected}" "${selected}" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]); per={}
for p in sorted((root/'trainheldout').glob('*_seed*/*.json')):
 for x in json.loads(p.read_text()).get('rollouts',[]):
  r=per.setdefault(x['task'],{'successes':0,'trials':0,'errors':0}); r['successes']+=int(bool(x.get('success'))); r['trials']+=1; r['errors']+=int(bool(x.get('error')))
for r in per.values(): r['success_rate']=r['successes']/r['trials']
out={'schema':'sparseroute-wam.rlbench-phase124-spatial-short-trainheldout.v1','config':sys.argv[2],'selection_split':'trainheldout','validation_used':False,'sealed_test_used':False,'per_task':per,'successes':sum(r['successes'] for r in per.values()),'trials':sum(r['trials'] for r in per.values()),'errors':sum(r['errors'] for r in per.values())}
(root/'trainheldout_summary.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
PY
exit "${runner_rc}"
