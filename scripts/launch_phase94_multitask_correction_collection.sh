#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL="${RL:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
BASE="${ROOT}/results/phase94_rlbench_multitask_train_corrections"
mkdir -p "${BASE}" "${RL}/cache/xdg-runtime"
chmod 700 "${RL}/cache/xdg-runtime"

tasks=(slide_cabinet_open close_box pick_and_lift toilet_seat_up)
displays=(162 163 164 165)
pids=()
episodes=($(seq 0 19))

for i in "${!tasks[@]}"; do
  task="${tasks[$i]}"; display="${displays[$i]}"
  out="${BASE}/${task}_train20"
  mkdir -p "${out}"
  (
    cd "${RL}"
    # shellcheck disable=SC1091
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${display}"
    export DISPLAY=":${display}"
    export XDG_RUNTIME_DIR="${RL}/cache/xdg-runtime"
    cd "${ROOT}"
    export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
    "${RL_SIM_PYTHON}" scripts/collect_rlbench_train_corrections.py \
      --rlbench-root "${RL}" \
      --manifest "${ROOT}/manifests/rlbench_eiwam_mt15_phase82_full_query_spatial.json" \
      --task "${task}" --episode-indices "${episodes[@]}" \
      --output-dir "${out}" --samples-per-episode 12 --lookahead 8 \
      --perturbation-min-m 0.008 --perturbation-max-m 0.025 --seed 94000
  ) >"${out}/collector.log" 2>&1 &
  pids+=("$!")
  printf '[phase94-collector] task=%s episodes=0-19 display=%s pid=%s\n' \
    "${task}" "${display}" "$!"
done
printf '%s\n' "${pids[@]}" >"${BASE}/collector.pids"

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then failed=1; fi
done
if [[ "${failed}" -ne 0 ]]; then
  echo "one or more Phase94 correction collectors failed" >&2
  exit 1
fi
echo "[phase94-collector] complete"
