#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
DATA="${ROOT}/data/rlbench_mt15_rgbd_pilot"
OUT="${ROOT}/results/phase128_rgbd_gap_accelerator2"
MAX_PARALLEL="${MAX_PARALLEL:-36}"
DISPLAY_BASE="${DISPLAY_BASE:-700}"
MAX_ROUNDS="${MAX_ROUNDS:-4}"
tasks=(open_fridge plug_charger_in_power_supply open_microwave toilet_seat_up open_box pick_and_lift)

mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

count_complete() {
  find "${DATA}" -type f -name 'episode*.npz' 2>/dev/null | wc -l
}

cd "${ROOT}"
for round in $(seq 1 "${MAX_ROUNDS}"); do
  before="$(count_complete)"
  [[ "${before}" -ge 540 ]] && break
  jobs=()
  labels=()
  for task in "${tasks[@]}"; do
    for episode in $(seq 0 89); do
      [[ -s "${DATA}/${task}/variation0/episode${episode}.npz" ]] && continue
      labels+=("${task}:${episode}")
      [[ "${#labels[@]}" -ge "${MAX_PARALLEL}" ]] && break 2
    done
  done
  [[ "${#labels[@]}" -eq 0 ]] && break

  slot=0
  for label in "${labels[@]}"; do
    task="${label%%:*}"; episode="${label##*:}"
    display=$((DISPLAY_BASE + slot))
    log="${OUT}/round${round}_slot${slot}_${task}_episode${episode}.log"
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
        --episode-start "${episode}" --episode-end "$((episode + 1))" \
        --image-size 64 --display ":${display}"
    ) >"${log}" 2>&1 &
    jobs+=("$!")
    slot=$((slot + 1))
  done

  round_rc=0
  for pid in "${jobs[@]}"; do
    if ! wait "${pid}"; then round_rc=1; fi
  done
  after="$(count_complete)"
  printf '[gap2] round=%s before=%s after=%s launched=%s rc=%s\n' \
    "${round}" "${before}" "${after}" "${#jobs[@]}" "${round_rc}"
  [[ "${after}" -ge 540 ]] && break
  [[ "${after}" -le "${before}" ]] && sleep 10
done

final="$(count_complete)"
printf '[gap2] final=%s/540\n' "${final}"
[[ "${final}" -ge 540 ]]
