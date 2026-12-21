#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PHASE115="${ROOT}/results/phase115_rlbench_true_keypose_sweep"
PHASE116="${ROOT}/results/phase116_rlbench_true_keypose_gate"
SUMMARY="${PHASE116}/trainheldout_gate_summary.json"
OUT="${ROOT}/results/phase117_rlbench_true_keypose_validation"
PORT_BASE="${PORT_BASE:-12840}"
DISPLAY_BASE="${DISPLAY_BASE:-280}"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

while [[ ! -f "${SUMMARY}" ]]; do sleep 20; done
selected="$(/root/miniconda3/envs/libero/bin/python -c \
  'import json,sys; print(json.load(open(sys.argv[1])).get("selected") or "none")' \
  "${SUMMARY}")"
if [[ "${selected}" == "none" ]]; then
  echo '{"launched":false,"reason":"phase116_trainheldout_gate_failed"}' >"${OUT}/gate_status.json"
  exit 0
fi

mapfile -t tasks < <(
  /root/miniconda3/envs/libero/bin/python - "${PHASE116}/${selected}/trainheldout" <<'PY'
import json, pathlib, sys
tasks = set()
for path in pathlib.Path(sys.argv[1]).glob("*_seed*/*.json"):
    for rollout in json.loads(path.read_text()).get("rollouts", []):
        if rollout.get("success") and not rollout.get("error"):
            tasks.add(str(rollout["task"]))
print("\n".join(sorted(tasks)))
PY
)
if [[ "${#tasks[@]}" -eq 0 ]]; then
  echo '{"launched":false,"reason":"no_trainheldout_successful_tasks"}' >"${OUT}/gate_status.json"
  exit 0
fi

checkpoint="${PHASE115}/${selected}/route_best.pt"
policy_pids=()
cleanup() {
  for pid in "${policy_pids[@]:-}"; do
    cmd="$(ps -p "${pid}" -o cmd= 2>/dev/null || true)"
    if [[ "${cmd}" == *"run_eiwam_rlbench.py"* && "${cmd}" == *"${selected}/route_best.pt"* ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT

for offset in 0 1 2 3 4; do
  port=$((PORT_BASE + offset))
  "${ROOT}/scripts/launch_phase116_true_keypose_server.sh" \
    "${checkpoint}" "${port}" "phase117_${selected}" 16
  policy_pids+=("$(cat "${PHASE116}/phase117_${selected}/policy_logs/port_${port}.pid")")
done

runner_rc=0
for task in "${tasks[@]}"; do
  eval_pids=()
  for offset in 0 1 2 3 4; do
    port=$((PORT_BASE + offset)); display=$((DISPLAY_BASE + offset)); seed=$((740000 + offset))
    pid="${policy_pids[$offset]}"
    shard="${OUT}/${selected}/${task}_seed${seed}"
    mkdir -p "${shard}/videos"
    cmd="$(ps -p "${pid}" -o cmd= || true)"
    if [[ "${cmd}" != *"--port ${port}"* || "${cmd}" != *"${selected}/route_best.pt"* ]]; then
      echo "refusing unverified phase117 policy pid=${pid}: ${cmd}" >&2
      exit 5
    fi
    (
      cd "${RL_ROOT}"
      # shellcheck disable=SC1091
      source env/activate_rlbench.sh
      bash env/start_xorg_headless.sh "${display}"
      export DISPLAY=":${display}"
      export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
      "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
        --tasks "${task}" \
        --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
        --split validation --episodes-per-variation 1 --seed-base "${seed}" \
        --max-steps 400 --environment-step-timeout-seconds 60 --headless \
        --host 127.0.0.1 --port "${port}" --video-dir "${shard}/videos" \
        --results-json "${shard}/${task}.json"
    ) >"${shard}/evaluator.log" 2>&1 &
    eval_pids+=("$!")
  done
  for pid in "${eval_pids[@]}"; do if ! wait "${pid}"; then runner_rc=1; fi; done
done

/root/miniconda3/envs/libero/bin/python - "${OUT}/${selected}" "${selected}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); per_task = {}
for path in sorted(root.glob("*_seed*/*.json")):
    for rollout in json.loads(path.read_text()).get("rollouts", []):
        row = per_task.setdefault(rollout["task"], {"successes": 0, "trials": 0, "errors": 0})
        row["successes"] += int(bool(rollout.get("success")))
        row["trials"] += 1
        row["errors"] += int(bool(rollout.get("error")))
for row in per_task.values():
    row["success_rate"] = row["successes"] / row["trials"] if row["trials"] else 0.0
successes = sum(r["successes"] for r in per_task.values())
trials = sum(r["trials"] for r in per_task.values())
result = {
    "schema": "sparseroute-wam.rlbench-phase117-fixed-validation.v1",
    "selected_on": "trainheldout",
    "config": sys.argv[2],
    "split": "validation",
    "sealed_test_used": False,
    "successes": successes,
    "trials": trials,
    "errors": sum(r["errors"] for r in per_task.values()),
    "micro_success_rate": successes / trials if trials else 0.0,
    "per_task": per_task,
}
(root / "validation_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
PY
exit "${runner_rc}"
