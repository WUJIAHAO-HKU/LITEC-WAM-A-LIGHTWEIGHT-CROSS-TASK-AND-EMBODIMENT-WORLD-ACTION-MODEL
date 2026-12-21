#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
P95="${ROOT}/results/phase95_rlbench_gated_correction/eval_open_box_validation5"
RESULT="${P95}/open_box.json"
STATE="${ROOT}/results/phase97_rlbench_staged_pose_then_correction"
mkdir -p "${STATE}"

while true; do
  eval_pid="$(cat "${P95}/eval.pid" 2>/dev/null || true)"
  if [[ -f "${RESULT}" ]] && { [[ -z "${eval_pid}" ]] || ! kill -0 "${eval_pid}" 2>/dev/null; }; then
    break
  fi
  sleep 15
done

/root/miniconda3/envs/libero/bin/python -c '
import json, pathlib, sys
x = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert len(x.get("rollouts", [])) == 5, len(x.get("rollouts", []))
print("[phase95-terminal] episodes=5 success_rate={}".format(x["overall_mean_success_rate"]))
' "${RESULT}"

policy_pid="$(cat "${ROOT}/results/phase95_rlbench_gated_correction/policy_logs/port_12755.pid")"
command="$(ps -p "${policy_pid}" -o cmd= || true)"
if [[ "${command}" == *"phase93_rlbench_correction_r8_full90/adapter_best.pt"* \
   && "${command}" == *"--port 12755"* ]]; then
  kill "${policy_pid}"
  for _ in $(seq 1 40); do
    if ! kill -0 "${policy_pid}" 2>/dev/null; then break; fi
    sleep 0.25
  done
else
  echo "refusing to stop unverified Phase95 policy pid=${policy_pid}: ${command}" >&2
  exit 3
fi

cd "${ROOT}"
bash scripts/launch_phase94_multitask_correction_r8.sh
train_pid="$(cat results/phase94_rlbench_multitask_correction_r8/train.pid)"
while kill -0 "${train_pid}" 2>/dev/null; do
  sleep 5
done
if [[ -f results/phase94_rlbench_multitask_correction_r8/summary.json ]]; then
  /root/miniconda3/envs/libero/bin/python -c '
import json, pathlib
p = pathlib.Path("results/phase94_rlbench_multitask_correction_r8/summary.json")
x = json.loads(p.read_text())
assert x["formal"] is True
assert x["validation_data_used"] is False and x["test_data_used"] is False
assert x["base_fingerprint_unchanged"] is True
print("[phase94-train-terminal] best_macro={}".format(x["best_macro_selection_score"]))
'
else
  echo "Phase94 GPU training failed; Phase97 remains independent and will still run" >&2
fi

bash scripts/launch_phase97_staged_pose_then_correction_openbox_validation5.sh 12756
echo "[phase97-dispatched]"
