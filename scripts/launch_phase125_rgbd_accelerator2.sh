#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
OUT="${ROOT}/results/phase125_rlbench_rgbd_pilot/accelerator2"; DATA="${ROOT}/data/rlbench_mt15_rgbd_pilot"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"; chmod 700 "${RL_ROOT}/cache/xdg-runtime"
specs=("plug_charger_in_power_supply:15:20:421" "open_fridge:17:20:422")
pids=()
for spec in "${specs[@]}"; do
  IFS=: read -r task start end display <<<"${spec}"
  (
    cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"
    export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime" RL_BENCHMARK_ROOT="${RL_ROOT}"
    "${RL_SIM_PYTHON}" "${ROOT}/scripts/collect_phase125_rlbench_rgbd.py" --manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" --output-root "${DATA}" --tasks "${task}" --episode-start "${start}" --episode-end "${end}" --image-size 64 --display ":${display}"
  ) >"${OUT}/${task}_${start}_${end}.log" 2>&1 & pids+=("$!")
done
rc=0; for pid in "${pids[@]}"; do if ! wait "${pid}"; then rc=1; fi; done; exit "${rc}"
