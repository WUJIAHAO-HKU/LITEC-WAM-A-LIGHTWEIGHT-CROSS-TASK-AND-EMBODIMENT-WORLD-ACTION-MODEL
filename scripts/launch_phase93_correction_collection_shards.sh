#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL="${RL:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
BASE="${ROOT}/results/phase93_rlbench_train_corrections"
mkdir -p "${BASE}" "${RL}/cache/xdg-runtime"
chmod 700 "${RL}/cache/xdg-runtime"

starts=(10 30 50 70)
ends=(29 49 69 89)
displays=(157 158 159 160)
pids=()
manifests=(
  "${ROOT}/results/phase91_rlbench_train_corrections/open_box_train10/manifest.json"
)

for i in "${!starts[@]}"; do
  start="${starts[$i]}"; end="${ends[$i]}"; display="${displays[$i]}"
  out="${BASE}/open_box_${start}_${end}"
  mkdir -p "${out}"
  episodes=($(seq "${start}" "${end}"))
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
      --task open_box --episode-indices "${episodes[@]}" \
      --output-dir "${out}" --samples-per-episode 12 --lookahead 8 \
      --perturbation-min-m 0.008 --perturbation-max-m 0.025 --seed 91000
  ) >"${out}/collector.log" 2>&1 &
  pids+=("$!")
  manifests+=("${out}/manifest.json")
  printf '[phase93-collector] range=%s-%s display=%s pid=%s\n' \
    "${start}" "${end}" "${display}" "$!"
done
printf '%s\n' "${pids[@]}" >"${BASE}/collector.pids"

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then failed=1; fi
done
if [[ "${failed}" -ne 0 ]]; then
  echo "one or more Phase93 correction collectors failed" >&2
  exit 1
fi

mkdir -p "${BASE}/open_box_train90"
/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/merge_rlbench_correction_shards.py" \
  --manifests "${manifests[@]}" \
  --output "${BASE}/open_box_train90/manifest.json" \
  --expected-episodes 90
echo "[phase93-collector] complete"
