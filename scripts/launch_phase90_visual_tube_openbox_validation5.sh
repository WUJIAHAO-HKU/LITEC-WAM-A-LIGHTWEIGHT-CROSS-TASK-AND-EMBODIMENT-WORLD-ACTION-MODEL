#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:-12751}"
OUT="${ROOT}/results/phase90_rlbench_visual_tube_recovery/eval_open_box_validation5"
POLICY_OUT="${ROOT}/results/phase90_rlbench_visual_tube_recovery/policy_logs"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-152}"
mkdir -p "${OUT}/videos" "${POLICY_OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

nohup /root/miniconda3/envs/libero/bin/python scripts/run_eiwam_rlbench.py \
  --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${PORT}" \
  --anchor-weight 1.0 --chunk-exec-steps 4 \
  --position-only-tasks reach_target \
  --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
  --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
  --visual-recovery-calibration results/phase90_rlbench_visual_tube_recovery/calibration/manifest.json \
  --visual-recovery-tasks open_box \
  --visual-recovery-window 12 --visual-recovery-threshold 0.008 \
  --visual-recovery-min-step 40 --visual-recovery-horizon 32 \
  --visual-recovery-cooldown 20 --visual-recovery-weight 1.0 \
  --visual-recovery-max-distance 0.08 --visual-recovery-max-step 0.04 \
  --visual-recovery-neighbors 8 --visual-recovery-pose-candidates 256 \
  --visual-recovery-orientation-weight 0.04 --visual-recovery-visual-weight -1 \
  --visual-recovery-progress-slack 0.02 --visual-recovery-use-expert-gripper \
  >"${POLICY_OUT}/port_${PORT}.log" 2>&1 < /dev/null &
POLICY_PID="$!"
echo "${POLICY_PID}" >"${POLICY_OUT}/port_${PORT}.pid"

for _ in $(seq 1 30); do
  if grep -q "serving official 8-D actions" "${POLICY_OUT}/port_${PORT}.log"; then
    break
  fi
  if ! kill -0 "${POLICY_PID}" 2>/dev/null; then
    cat "${POLICY_OUT}/port_${PORT}.log" >&2
    exit 1
  fi
  sleep 1
done
grep -q "serving official 8-D actions" "${POLICY_OUT}/port_${PORT}.log"

(
  cd "${RL_ROOT}"
  # shellcheck disable=SC1091
  source env/activate_rlbench.sh
  bash env/start_xorg_headless.sh "${DISPLAY_NUMBER}"
  export DISPLAY=":${DISPLAY_NUMBER}"
  export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
  "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
    --tasks open_box \
    --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
    --split validation --episodes-per-variation 5 --seed-base 740000 \
    --max-steps 400 --headless --host 127.0.0.1 --port "${PORT}" \
    --video-dir "${OUT}/videos" --results-json "${OUT}/open_box.json"
) >"${OUT}/eval.log" 2>&1 < /dev/null &
EVAL_PID="$!"
echo "${EVAL_PID}" >"${OUT}/eval.pid"
printf '[phase90] policy_pid=%s eval_pid=%s port=%s\n' \
  "${POLICY_PID}" "${EVAL_PID}" "${PORT}"
