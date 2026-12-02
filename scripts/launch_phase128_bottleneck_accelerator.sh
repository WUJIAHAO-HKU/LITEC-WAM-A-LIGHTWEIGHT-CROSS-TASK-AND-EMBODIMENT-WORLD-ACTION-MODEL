#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
OUT="${ROOT}/results/phase128_rlbench_rgbd_full90/bottleneck_accelerator"
DATA="${ROOT}/data/rlbench_mt15_rgbd_pilot"

mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

tasks=(open_fridge plug_charger_in_power_supply)
ranges=("27:32" "35:38" "40:41" "51:56" "59:62" "64:65" "74:79" "82:85" "87:88")
pids=()
index=0

for task in "${tasks[@]}"; do
  for range in "${ranges[@]}"; do
    IFS=: read -r start end <<<"${range}"
    display=$((580 + index))
    tag="${task}_${start}_${end}"
    (
      cd "${RL_ROOT}"
      source env/activate_rlbench.sh
      bash env/start_xorg_headless.sh "${display}"
      export DISPLAY=":${display}"
      export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
      export RL_BENCHMARK_ROOT="${RL_ROOT}"
      "${RL_SIM_PYTHON}" "${ROOT}/scripts/collect_phase125_rlbench_rgbd.py" \
        --manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
        --output-root "${DATA}" \
        --tasks "${task}" \
        --episode-start "${start}" \
        --episode-end "${end}" \
        --image-size 64 \
        --display ":${display}"
    ) >"${OUT}/${tag}.log" 2>&1 &
    pids+=("$!")
    echo "$!" >"${OUT}/${tag}.pid"
    index=$((index + 1))
  done
done

rc=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    rc=1
  fi
done
exit "${rc}"
