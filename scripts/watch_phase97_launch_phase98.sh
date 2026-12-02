#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
P97="${ROOT}/results/phase97_rlbench_staged_pose_then_correction"
EVAL="${P97}/eval_open_box_validation5"
RESULT="${EVAL}/open_box.json"
STATE="${ROOT}/results/phase98_rlbench_multitask_gated"
mkdir -p "${STATE}"

while true; do
  eval_pid="$(cat "${EVAL}/eval.pid" 2>/dev/null || true)"
  if [[ -f "${RESULT}" ]] && { [[ -z "${eval_pid}" ]] || ! kill -0 "${eval_pid}" 2>/dev/null; }; then
    break
  fi
  sleep 15
done

/root/miniconda3/envs/libero/bin/python -c '
import json, pathlib, sys
x = json.loads(pathlib.Path(sys.argv[1]).read_text())
rollouts = x.get("rollouts", [])
assert len(rollouts) == 5, len(rollouts)
print("[phase97-terminal] episodes=5 success_rate={}".format(x["overall_mean_success_rate"]))
' "${RESULT}"

policy_pid="$(cat "${P97}/policy_logs/port_12756.pid")"
command="$(ps -p "${policy_pid}" -o cmd= || true)"
if [[ "${command}" == *"phase93_rlbench_correction_r8_full90/adapter_best.pt"* \
   && "${command}" == *"--port 12756"* \
   && "${command}" == *"--correction-gate-after-contact-recovery"* ]]; then
  kill "${policy_pid}"
  for _ in $(seq 1 40); do
    if ! kill -0 "${policy_pid}" 2>/dev/null; then break; fi
    sleep 0.25
  done
else
  echo "refusing to stop unverified Phase97 policy pid=${policy_pid}: ${command}" >&2
  exit 3
fi

cd "${ROOT}"
bash scripts/launch_phase98_multitask_gated_seed740000.sh 12756
echo "[phase98-dispatched]"
