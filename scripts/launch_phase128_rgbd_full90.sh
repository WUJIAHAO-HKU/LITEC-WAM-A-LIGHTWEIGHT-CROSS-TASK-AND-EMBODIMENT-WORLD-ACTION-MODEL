#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
OUT="${ROOT}/results/phase128_rlbench_rgbd_full90"; DATA="${ROOT}/data/rlbench_mt15_rgbd_pilot"
mkdir -p "${OUT}/logs" "${RL_ROOT}/cache/xdg-runtime"; chmod 700 "${RL_ROOT}/cache/xdg-runtime"
tasks=(open_box open_microwave open_fridge pick_and_lift plug_charger_in_power_supply toilet_seat_up)
ranges=("20:44" "44:67" "67:90"); pids=(); index=0
for task in "${tasks[@]}"; do
  for range in "${ranges[@]}"; do
    IFS=: read -r start end <<<"${range}"; display=$((450+index)); tag="${task}_${start}_${end}"
    (
      cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"
      export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime" RL_BENCHMARK_ROOT="${RL_ROOT}"
      "${RL_SIM_PYTHON}" "${ROOT}/scripts/collect_phase125_rlbench_rgbd.py" --manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" --output-root "${DATA}" --tasks "${task}" --episode-start "${start}" --episode-end "${end}" --image-size 64 --display ":${display}"
    ) >"${OUT}/logs/${tag}.log" 2>&1 & pids+=("$!"); echo "$!" >"${OUT}/logs/${tag}.pid"; index=$((index+1))
  done
done
rc=0; for pid in "${pids[@]}"; do if ! wait "${pid}"; then rc=1; fi; done
/root/miniconda3/envs/libero/bin/python - "${DATA}" "${OUT}" <<'PY'
import json,pathlib,sys
data=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]); tasks=('open_box','open_microwave','open_fridge','pick_and_lift','plug_charger_in_power_supply','toilet_seat_up')
counts={t:len(list(data.glob(f'{t}/variation*/episode*.npz'))) for t in tasks}; complete=all(v==90 for v in counts.values())
payload={'schema':'sparseroute-wam.rlbench-phase128-rgbd-full90.v1','source_split':'train','validation_data_used':False,'test_data_used':False,'counts':counts,'episodes':sum(counts.values()),'complete':complete}
(out/'summary.json').write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps(payload,indent=2)); raise SystemExit(0 if complete else 1)
PY
exit "${rc}"
