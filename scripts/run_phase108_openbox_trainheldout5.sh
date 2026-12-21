#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${PORT:-12759}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-169}"
POLICY_PID="${POLICY_PID:?POLICY_PID must identify the Phase108 policy}"
OUT="${ROOT}/results/phase108_rlbench_openbox_pose_tube_latch/trainheldout_seed730090_5"
mkdir -p "${OUT}/videos" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

policy_cmd="$(ps -p "${POLICY_PID}" -o cmd= || true)"
if [[ "${policy_cmd}" != *"--port ${PORT}"* \
   || "${policy_cmd}" != *"contact_recovery_pose_train.json"* \
   || "${policy_cmd}" != *"--gripper-latch-tasks open_box"* ]]; then
  echo "refusing unverified Phase108 policy pid=${POLICY_PID}: ${policy_cmd}" >&2
  exit 3
fi

(
  cd "${RL_ROOT}"
  # shellcheck disable=SC1091
  source env/activate_rlbench.sh
  bash env/start_xorg_headless.sh "${DISPLAY_NUMBER}"
  export DISPLAY=":${DISPLAY_NUMBER}"
  export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
  "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
    --tasks open_box --variations 0 \
    --episodes-per-variation 5 --seed-base 730090 \
    --max-steps 400 --environment-step-timeout-seconds 60 \
    --headless --host 127.0.0.1 --port "${PORT}" \
    --video-dir "${OUT}/videos" --results-json "${OUT}/open_box.json"
) >"${OUT}/evaluator.log" 2>&1

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/summarize_rlbench_closed_loop.py" \
  --result "${OUT}/open_box.json" --output "${OUT}/open_box.summary.json"
