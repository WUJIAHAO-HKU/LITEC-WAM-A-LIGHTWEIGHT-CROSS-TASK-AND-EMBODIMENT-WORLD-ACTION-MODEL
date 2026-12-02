#!/usr/bin/env bash
set -euo pipefail
if [[ "$#" -lt 2 ]]; then echo "usage: $0 PORT TASK [TASK ...]" >&2; exit 2; fi
PORT="$1"; shift
ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
OUT="${ROOT}/results/phase89_rlbench_monotonic_tube_recovery/policy_logs"
mkdir -p "${OUT}"; cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
nohup /root/miniconda3/envs/libero/bin/python scripts/run_eiwam_rlbench.py \
  --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${PORT}" \
  --anchor-weight 1.0 --chunk-exec-steps 4 \
  --position-only-tasks reach_target \
  --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
  --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
  --contact-recovery-calibration results/phase89_rlbench_monotonic_tube_recovery/contact_recovery_monotonic_train.json \
  --contact-recovery-tasks "$@" \
  --contact-recovery-window 12 --contact-recovery-threshold 0.008 \
  --contact-recovery-min-step 40 --contact-recovery-horizon 32 \
  --contact-recovery-cooldown 20 --contact-recovery-weight 1.0 \
  --contact-recovery-max-distance 0.08 --contact-recovery-max-step 0.04 \
  --contact-recovery-neighbors 8 --contact-recovery-orientation-weight 0.04 \
  --contact-recovery-progress-slack 0.02 --contact-recovery-use-expert-gripper \
  >"${OUT}/port_${PORT}.log" 2>&1 < /dev/null &
PID="$!"; echo "$PID" >"${OUT}/port_${PORT}.pid"
echo "[phase89-monotonic-tube] port=${PORT} pid=${PID} tasks=$*"
