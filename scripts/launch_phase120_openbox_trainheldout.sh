#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
OUT="${ROOT}/results/phase120_rlbench_staged_true_keypose"
PORT_BASE="${PORT_BASE:-12900}"; DISPLAY_BASE="${DISPLAY_BASE:-340}"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"; chmod 700 "${RL_ROOT}/cache/xdg-runtime"
variants=("min128 128" "min160 160")
policy_pids=(); eval_pids=()
cleanup() {
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    if [[ "${cmd}" == *"run_eiwam_rlbench.py"* && "${cmd}" == *"--keypose-route-horizon 32"* ]]; then kill "${pid}" 2>/dev/null || true; fi
  done
}
trap cleanup EXIT
index=0
for variant in "${variants[@]}"; do
  read -r tag min_step <<<"${variant}"
  for offset in 0 1 2 3 4; do
    port=$((PORT_BASE + index)); "${ROOT}/scripts/launch_phase120_staged_true_keypose_server.sh" "${port}" "${min_step}" "${tag}"
    policy_pids+=("$(cat "${OUT}/${tag}/policy_logs/port_${port}.pid")"); index=$((index + 1))
  done
done
index=0
for variant in "${variants[@]}"; do
  read -r tag min_step <<<"${variant}"
  for offset in 0 1 2 3 4; do
    port=$((PORT_BASE + index)); display=$((DISPLAY_BASE + index)); seed=$((730320 + offset)); pid="${policy_pids[$index]}"
    shard="${OUT}/${tag}/trainheldout/open_box_seed${seed}"; mkdir -p "${shard}/videos"
    cmd="$(ps -p "${pid}" -o cmd= || true)"
    if [[ "${cmd}" != *"--port ${port}"* || "${cmd}" != *"--keypose-route-min-step ${min_step}"* ]]; then echo "unverified phase120 pid=${pid}" >&2; exit 5; fi
    (
      cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"
      export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
      "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py --tasks open_box --variations 0 \
        --episodes-per-variation 1 --seed-base "${seed}" --max-steps 400 \
        --environment-step-timeout-seconds 60 --headless --host 127.0.0.1 --port "${port}" \
        --video-dir "${shard}/videos" --results-json "${shard}/open_box.json"
    ) >"${shard}/evaluator.log" 2>&1 & eval_pids+=("$!"); index=$((index + 1))
  done
done
runner_rc=0; for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done
/root/miniconda3/envs/libero/bin/python - "${OUT}" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1]); rows=[]
for tag in ("min128","min160"):
 r=[]
 for p in sorted((root/tag/"trainheldout").glob("open_box_seed*/open_box.json")): r += json.loads(p.read_text()).get("rollouts",[])
 rows.append({"variant":tag,"successes":sum(bool(x.get("success")) for x in r),"trials":len(r),"errors":sum(bool(x.get("error")) for x in r),"mean_steps":sum(int(x.get("steps",400)) for x in r)/len(r)})
rows.sort(key=lambda x:(-x["successes"],x["errors"],x["mean_steps"],x["variant"]))
out={"schema":"sparseroute-wam.rlbench-phase120-staged-trainheldout.v1","selection_split":"trainheldout","validation_used":False,"sealed_test_used":False,"ranking":rows,"selected":rows[0]["variant"] if rows[0]["successes"]>=4 and rows[0]["errors"]==0 else None}
(root/"trainheldout_summary.json").write_text(json.dumps(out,indent=2)+"\n"); print(json.dumps(out,indent=2))
PY
exit "${runner_rc}"
