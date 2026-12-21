#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
P131="${ROOT}/results/phase131_rlbench_point_route_full90_gate"
P144="${ROOT}/results/phase144_rlbench_point_route_warm_ablation"
P154="${ROOT}/results/phase154_rlbench_progress_point_route_gate"
P155="${ROOT}/results/phase155_rlbench_progress_six_task_gate"
OUT="${ROOT}/results/phase145_rlbench_rgbd_route11_full90"
DATA="${ROOT}/data/rlbench_mt15_rgbd_pilot"
SUMMARY="${OUT}/summary.json"

while [[ ! -s "${P144}/summary.json" || ! -s "${P154}/summary.json" || ! -s "${P155}/summary.json" || ! -s "${P131}/point_r256/trainheldout_summary.json" ]]; do
  sleep 30
done
mkdir -p "${OUT}/logs" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

tasks=(close_box toilet_seat_down put_umbrella_in_umbrella_stand slide_cabinet_open unplug_charger)
for pass in $(seq 1 10); do
  pids=()
  index=0
  for task in "${tasks[@]}"; do
    display=$((800 + index))
    log="${OUT}/logs/pass${pass}_${task}.log"
    (
      cd "${RL_ROOT}"
      source env/activate_rlbench.sh
      bash env/start_xorg_headless.sh "${display}"
      export DISPLAY=":${display}"
      export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
      export RL_BENCHMARK_ROOT="${RL_ROOT}"
      "${RL_SIM_PYTHON}" "${ROOT}/scripts/collect_phase125_rlbench_rgbd.py" \
        --manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
        --output-root "${DATA}" --tasks "${task}" \
        --episode-start 0 --episode-end 90 --image-size 64 \
        --max-attempts 10 --display ":${display}"
    ) >"${log}" 2>&1 &
    pids+=("$!")
    echo "$!" >"${OUT}/logs/pass${pass}_${task}.pid"
    index=$((index + 1))
  done
  for pid in "${pids[@]}"; do wait "${pid}" || true; done
  if /root/miniconda3/envs/libero/bin/python \
      "${ROOT}/scripts/finalize_phase145_rgbd_route11_full90.py" \
      --manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
      --data-root "${DATA}" --summary "${SUMMARY}" --image-size 64 \
      >"${OUT}/logs/finalize_pass${pass}.log" 2>&1; then
    cat "${OUT}/logs/finalize_pass${pass}.log"
    exit 0
  fi
done

cat "${OUT}/logs/finalize_pass10.log" >&2
exit 1
