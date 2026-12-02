#!/usr/bin/env bash
set -uo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${PORT:?PORT is required}"
POLICY_PID="${POLICY_PID:?POLICY_PID is required}"
TASK="${TASK:?TASK is required}"
SEED="${SEED:-740000}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:?DISPLAY_NUMBER is required}"
TAG="${TAG:-l12_r128}"
OUT="${OUT:-${ROOT}/results/phase112_rlbench_early_keypose_route/${TAG}/validation_seed${SEED}/${TASK}}"

policy_cmd="$(ps -p "${POLICY_PID}" -o cmd= || true)"
if [[ "${policy_cmd}" != *"--port ${PORT}"* \
   || "${policy_cmd}" != *"phase111_rlbench_keypose_capacity_sweep/l12_r128/route_best.pt"* \
   || "${policy_cmd}" != *"--keypose-route-min-step 2"* ]]; then
  echo "refusing unverified Phase112 policy pid=${POLICY_PID}: ${policy_cmd}" >&2
  exit 3
fi

mkdir -p "${OUT}/videos" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
(
  cd "${RL_ROOT}"
  # shellcheck disable=SC1091
  source env/activate_rlbench.sh
  bash env/start_xorg_headless.sh "${DISPLAY_NUMBER}"
  export DISPLAY=":${DISPLAY_NUMBER}"
  export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
  "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
    --tasks "${TASK}" \
    --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
    --split validation --episodes-per-variation 1 --seed-base "${SEED}" \
    --max-steps 400 --environment-step-timeout-seconds 60 \
    --headless --host 127.0.0.1 --port "${PORT}" \
    --video-dir "${OUT}/videos" --results-json "${OUT}/${TASK}.json"
) >"${OUT}/evaluator.log" 2>&1
rc="$?"

if [[ -f "${OUT}/${TASK}.json" ]]; then
  /root/miniconda3/envs/libero/bin/python \
    "${ROOT}/scripts/summarize_rlbench_closed_loop.py" \
    --result "${OUT}/${TASK}.json" --output "${OUT}/${TASK}.summary.json"
fi
exit "${rc}"
