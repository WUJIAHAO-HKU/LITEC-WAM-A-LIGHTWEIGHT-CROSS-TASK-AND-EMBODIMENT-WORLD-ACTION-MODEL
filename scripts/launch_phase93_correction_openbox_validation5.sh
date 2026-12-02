#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-12754}"
ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RLBENCH_ROOT="${RLBENCH_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
OUT="${ROOT}/results/phase93_rlbench_correction_r8_full90/eval_open_box_validation5"
CHECKPOINT="${ROOT}/results/phase93_rlbench_correction_r8_full90/adapter_best.pt"
mkdir -p "${OUT}/videos" "${RLBENCH_ROOT}/cache/xdg-runtime"
chmod 700 "${RLBENCH_ROOT}/cache/xdg-runtime"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "phase93 checkpoint is missing: ${CHECKPOINT}" >&2
  exit 2
fi

nohup /root/miniconda3/envs/libero/bin/python scripts/run_eiwam_rlbench.py \
  --adapter-checkpoint "${CHECKPOINT}" \
  --rlbench-root "${RLBENCH_ROOT}" --host 127.0.0.1 --port "${PORT}" \
  --anchor-weight 1.0 --chunk-exec-steps 4 \
  --position-only-tasks reach_target \
  --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
  --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
  >"${OUT}/policy.log" 2>&1 < /dev/null &
POLICY_PID="$!"
echo "${POLICY_PID}" >"${OUT}/policy.pid"

for _ in $(seq 1 30); do
  if grep -q "serving official 8-D actions" "${OUT}/policy.log" 2>/dev/null; then break; fi
  if ! kill -0 "${POLICY_PID}" 2>/dev/null; then
    echo "phase93 policy server exited during startup" >&2
    tail -n 80 "${OUT}/policy.log" >&2
    exit 3
  fi
  sleep 1
done
grep -q "serving official 8-D actions" "${OUT}/policy.log"

DISPLAY_NUM="${DISPLAY_NUM:-161}"
(
  cd "${RLBENCH_ROOT}"
  # shellcheck disable=SC1091
  source env/activate_rlbench.sh
  bash env/start_xorg_headless.sh "${DISPLAY_NUM}"
  export DISPLAY=":${DISPLAY_NUM}"
  export XDG_RUNTIME_DIR="${RLBENCH_ROOT}/cache/xdg-runtime"
  "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
    --tasks open_box \
    --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
    --split validation --episodes-per-variation 5 --seed-base 740000 --max-steps 400 \
    --headless --host 127.0.0.1 --port "${PORT}" \
    --video-dir "${OUT}/videos" --results-json "${OUT}/open_box.json"
) >"${OUT}/eval.log" 2>&1 < /dev/null &
EVAL_PID="$!"
echo "${EVAL_PID}" >"${OUT}/eval.pid"
printf '[phase93] policy_pid=%s eval_pid=%s port=%s\n' \
  "${POLICY_PID}" "${EVAL_PID}" "${PORT}"
