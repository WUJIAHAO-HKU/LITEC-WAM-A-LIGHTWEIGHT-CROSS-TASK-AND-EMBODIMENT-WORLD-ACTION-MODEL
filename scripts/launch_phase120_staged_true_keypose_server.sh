#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:?port is required}"
MIN_STEP="${2:?keypose min step is required}"
TAG="${3:?tag is required}"
CHECKPOINT="${ROOT}/results/phase115_rlbench_true_keypose_sweep/lookahead_32_r128/route_best.pt"
OUT="${ROOT}/results/phase120_rlbench_staged_true_keypose/${TAG}/policy_logs"
mkdir -p "${OUT}"; cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
nohup /root/miniconda3/envs/libero/bin/python -u scripts/run_eiwam_rlbench.py \
  --adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --rlbench-root "${RL_ROOT}" --host 127.0.0.1 --port "${PORT}" \
  --anchor-weight 1.0 --chunk-exec-steps 4 \
  --position-only-tasks reach_target \
  --reach-target-calibration results/phase79_reach_visual_calibration/calibration_v3.json \
  --reach-target-servo-weight 1.0 --reach-target-max-step 0.04 \
  --keypose-route-checkpoint "${CHECKPOINT}" --keypose-route-tasks open_box \
  --keypose-route-window 2 --keypose-route-threshold 1.0 \
  --keypose-route-min-step "${MIN_STEP}" --keypose-route-horizon 32 \
  --keypose-route-cooldown 0 --keypose-route-max-triggers 8 \
  --keypose-route-limit-scale 1.0 \
  >"${OUT}/port_${PORT}.log" 2>&1 < /dev/null &
pid="$!"; echo "${pid}" >"${OUT}/port_${PORT}.pid"
for _ in $(seq 1 90); do
  if grep -q "serving official 8-D actions" "${OUT}/port_${PORT}.log"; then
    printf '[phase120-policy] ready pid=%s port=%s tag=%s min_step=%s\n' "${pid}" "${PORT}" "${TAG}" "${MIN_STEP}"
    exit 0
  fi
  if ! kill -0 "${pid}" 2>/dev/null; then cat "${OUT}/port_${PORT}.log" >&2; exit 3; fi
  sleep 1
done
exit 4
