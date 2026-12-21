#!/usr/bin/env bash
# Orientation-aware 32-step expert-tube recovery after observable stagnation.
set -euo pipefail

if [[ "$#" -lt 2 ]]; then
  echo "usage: $0 PORT TASK [TASK ...]" >&2
  exit 2
fi
PORT="$1"; shift
PAPER_ROOT="${PAPER_ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RLBENCH_ROOT="${RLBENCH_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
OUTPUT_ROOT="${PAPER_ROOT}/results/phase86_rlbench_pose_tube_recovery/policy_logs"
mkdir -p "${OUTPUT_ROOT}"
cd "${PAPER_ROOT}"
export PYTHONPATH="${PAPER_ROOT}/src:${PAPER_ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
nohup /root/miniconda3/envs/libero/bin/python scripts/run_eiwam_rlbench.py \
  --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --rlbench-root "${RLBENCH_ROOT}" --host 127.0.0.1 --port "${PORT}" \
  --anchor-weight 1.0 --chunk-exec-steps 4 \
  --position-only-tasks reach_target \
  --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
  --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
  --contact-recovery-calibration results/phase85_rlbench_pose_contact_recovery/contact_recovery_pose_train.json \
  --contact-recovery-tasks "$@" \
  --contact-recovery-window 12 --contact-recovery-threshold 0.008 \
  --contact-recovery-min-step 40 --contact-recovery-horizon 32 \
  --contact-recovery-cooldown 20 --contact-recovery-weight 1.0 \
  --contact-recovery-max-distance 0.08 --contact-recovery-max-step 0.04 \
  --contact-recovery-neighbors 8 --contact-recovery-orientation-weight 0.04 \
  --contact-recovery-use-expert-gripper \
  >"${OUTPUT_ROOT}/port_${PORT}.log" 2>&1 < /dev/null &
PID="$!"
echo "${PID}" >"${OUTPUT_ROOT}/port_${PORT}.pid"
echo "[phase86-pose-tube] port=${PORT} pid=${PID} tasks=$*"
