#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
CLIENT_ROOT="${ROOT}/external/RoboChallengeInference_table30_v2"
OUT="${ROOT}/results/official_scored_table30_v2"
EXPECTED_UPSTREAM_COMMIT="454c8b4850db8863ca02d0abbd369a74d681f2f0"
EXPECTED_DEMO_SHA256="551a41b35f7d0f00cd55b108eb2d6f9bd1cf97f0fb52e0bd31a8c7d01d20cad9"
EXPECTED_PROMPT_ROUTER_SHA256="d28ab20ddc2bb09e1a3474da232710f3d362bf37a51ad676bed149a30dd86bbb"
EXPECTED_ONLINE_RUNNER_SHA256="c6fa29646cd4dffe6e9d429e48888c85d3e7fd3bdd1a97632be7a59c0b914ccb"
EXPECTED_CALIBRATION_MAP_SHA256="4be49105f654809173bfdc464532b0b3d37045145913cce47fc1d3fde86291f1"
EXPECTED_RECOVERY_SHA256="273f72ae9515219ae1caad42bfd9cce30268c22abec0724446a829327faf8b40"
EXPECTED_RECOVERY_MANIFEST_SHA256="af70809f6676fbec84e7dccfb4f5b6f01314bd5f04e55d1efea93263597bfdd1"

: "${ROBOCHALLENGE_USER_TOKEN:?ROBOCHALLENGE_USER_TOKEN is required}"
: "${ROBOCHALLENGE_SUBMISSION_ID:?ROBOCHALLENGE_SUBMISSION_ID is required}"

actual_commit="$(git -C "${CLIENT_ROOT}" rev-parse HEAD)"
actual_demo_sha="$(sha256sum "${CLIENT_ROOT}/demo.py" | awk '{print $1}')"
actual_prompt_router_sha="$(sha256sum "${ROOT}/src/sparseroute_wam/robochallenge_table30.py" | awk '{print $1}')"
actual_online_runner_sha="$(sha256sum "${ROOT}/scripts/run_eiwam_robochallenge.py" | awk '{print $1}')"
actual_calibration_map_sha="$(sha256sum "${ROOT}/results/phase72_eiwam_full_arx5_selection/task_gripper_calibration_map.json" | awk '{print $1}')"
actual_recovery_sha="$(sha256sum "${ROOT}/src/sparseroute_wam/robochallenge_recovery.py" | awk '{print $1}')"
actual_recovery_manifest_sha="$(sha256sum "${ROOT}/results/phase1136_table30_trainonly_long_trajectory_banks/manifest.json" | awk '{print $1}')"
if [[ "${actual_commit}" != "${EXPECTED_UPSTREAM_COMMIT}" ]]; then
  echo "refusing unexpected Table30-v2 upstream commit: ${actual_commit}" >&2
  exit 3
fi
if [[ "${actual_demo_sha}" != "${EXPECTED_DEMO_SHA256}" ]]; then
  echo "refusing unexpected production demo.py SHA256: ${actual_demo_sha}" >&2
  exit 4
fi
if [[ "${actual_prompt_router_sha}" != "${EXPECTED_PROMPT_ROUTER_SHA256}" ]]; then
  echo "refusing unexpected Table30-v2 prompt router SHA256: ${actual_prompt_router_sha}" >&2
  exit 7
fi
if [[ "${actual_online_runner_sha}" != "${EXPECTED_ONLINE_RUNNER_SHA256}" ]]; then
  echo "refusing unexpected online runner SHA256: ${actual_online_runner_sha}" >&2
  exit 8
fi
if [[ "${actual_calibration_map_sha}" != "${EXPECTED_CALIBRATION_MAP_SHA256}" ]]; then
  echo "refusing unexpected task calibration map SHA256: ${actual_calibration_map_sha}" >&2
  exit 9
fi
if [[ "${actual_recovery_sha}" != "${EXPECTED_RECOVERY_SHA256}" ]]; then
  echo "refusing unexpected trajectory recovery implementation SHA256: ${actual_recovery_sha}" >&2
  exit 10
fi
if [[ "${actual_recovery_manifest_sha}" != "${EXPECTED_RECOVERY_MANIFEST_SHA256}" ]]; then
  echo "refusing unexpected train-only trajectory bank manifest SHA256: ${actual_recovery_manifest_sha}" >&2
  exit 11
fi
python_processes="$(pgrep -a -x python 2>/dev/null || true)"
python_processes+=$'\n'"$(pgrep -a -x python3 2>/dev/null || true)"
if grep -q -- "run_eiwam_robochallenge.py.*--run-id" <<<"${python_processes}"; then
  echo "refusing to overlap the scored client with legacy task-specific workers" >&2
  exit 5
fi

mkdir -p "${OUT}"
lock="${OUT}/worker.lock"
log="${OUT}/worker.console.log"
pid_file="${OUT}/worker.pid"

cd "${CLIENT_ROOT}"
nohup flock -n "${lock}" \
  /root/miniconda3/envs/libero/bin/python -u demo.py \
    --checkpoint "${ROOT}/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt" \
    --execution_horizon 4 \
    --trajectory_recovery_root "${ROOT}/results/phase1136_table30_trainonly_long_trajectory_banks" \
    --log_file "${OUT}/worker.api.log" \
  >"${log}" 2>&1 < /dev/null &
pid="$!"
echo "${pid}" >"${pid_file}"
sleep 2
if ! kill -0 "${pid}" 2>/dev/null; then
  tail -n 120 "${log}" >&2
  exit 6
fi
printf '[table30-v2] scored worker ready pid=%s demo_sha256=%s prompt_router_sha256=%s\n' \
  "${pid}" "${actual_demo_sha}" "${actual_prompt_router_sha}"
