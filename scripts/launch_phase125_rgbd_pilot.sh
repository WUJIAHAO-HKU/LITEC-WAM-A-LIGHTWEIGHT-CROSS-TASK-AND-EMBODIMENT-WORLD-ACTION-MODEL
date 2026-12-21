#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
OUT="${ROOT}/results/phase125_rlbench_rgbd_pilot"
DATA="${ROOT}/data/rlbench_mt15_rgbd_pilot"
tasks=(open_box open_microwave open_fridge pick_and_lift plug_charger_in_power_supply toilet_seat_up)
mkdir -p "${OUT}/logs" "${DATA}" "${RL_ROOT}/cache/xdg-runtime"; chmod 700 "${RL_ROOT}/cache/xdg-runtime"
pids=()
for index in $(seq 0 5); do
  task="${tasks[$index]}"; display=$((410+index)); log="${OUT}/logs/${task}.log"
  (
    cd "${RL_ROOT}"; source env/activate_rlbench.sh; bash env/start_xorg_headless.sh "${display}"
    export DISPLAY=":${display}" XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime" RL_BENCHMARK_ROOT="${RL_ROOT}"
    "${RL_SIM_PYTHON}" "${ROOT}/scripts/collect_phase125_rlbench_rgbd.py" \
      --manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
      --output-root "${DATA}" --tasks "${task}" \
      --episode-start 0 --episode-end 20 --image-size 64 --display ":${display}"
  ) >"${log}" 2>&1 & pids+=("$!"); echo "$!" >"${OUT}/logs/${task}.pid"
done
rc=0; for pid in "${pids[@]}"; do if ! wait "${pid}"; then rc=1; fi; done
/root/miniconda3/envs/libero/bin/python - "${DATA}" "${OUT}" <<'PY'
import json,pathlib,sys
data=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]); rows=[]
for p in sorted(data.glob('*/variation*/episode*.npz')):
 rows.append(str(p.relative_to(data)))
summary={'schema':'sparseroute-wam.rlbench-phase125-rgbd-pilot.v1','source_split':'train','validation_data_used':False,'test_data_used':False,'episodes':len(rows),'files':rows}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))
PY
exit "${rc}"
