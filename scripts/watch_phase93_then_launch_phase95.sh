#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
P93="${ROOT}/results/phase93_rlbench_correction_r8_full90/eval_open_box_validation5"
RESULT="${P93}/open_box.json"
P95="${ROOT}/results/phase95_rlbench_gated_correction"
mkdir -p "${P95}"

while true; do
  eval_pid="$(cat "${P93}/eval.pid" 2>/dev/null || true)"
  if [[ -f "${RESULT}" ]] && { [[ -z "${eval_pid}" ]] || ! kill -0 "${eval_pid}" 2>/dev/null; }; then
    break
  fi
  sleep 15
done

/root/miniconda3/envs/libero/bin/python -c '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
x = json.loads(p.read_text())
episodes = x.get("rollouts", x.get("episodes", x.get("results", [])))
if isinstance(episodes, dict):
    episodes = next(iter(episodes.values()))
assert len(episodes) == 5, len(episodes)
print("[phase93-terminal] episodes=5")
' "${RESULT}"

policy_pid="$(cat "${P93}/policy.pid")"
command="$(ps -p "${policy_pid}" -o cmd= || true)"
if [[ "${command}" == *"phase93_rlbench_correction_r8_full90/adapter_best.pt"* \
   && "${command}" == *"--port 12754"* ]]; then
  kill "${policy_pid}"
  for _ in $(seq 1 40); do
    if ! kill -0 "${policy_pid}" 2>/dev/null; then break; fi
    sleep 0.25
  done
else
  echo "refusing to stop unverified Phase93 policy pid=${policy_pid}: ${command}" >&2
  exit 3
fi

cd "${ROOT}"
bash scripts/launch_phase95_gated_correction_openbox_validation5.sh 12755
echo "[phase95-dispatched]"
