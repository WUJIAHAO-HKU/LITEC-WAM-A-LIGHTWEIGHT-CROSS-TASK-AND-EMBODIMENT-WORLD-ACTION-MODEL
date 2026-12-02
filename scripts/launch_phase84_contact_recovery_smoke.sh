#!/usr/bin/env bash
set -euo pipefail

PAPER_ROOT="${PAPER_ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RLBENCH_ROOT="${RLBENCH_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PROTOCOL="${PAPER_ROOT}/manifests/rlbench_eiwam_mt15_v1.json"
OUTPUT_ROOT="${PAPER_ROOT}/results/phase84_rlbench_contact_recovery/eval_seed740000"
mkdir -p "${OUTPUT_ROOT}/videos" "${RLBENCH_ROOT}/cache/xdg-runtime"
chmod 700 "${RLBENCH_ROOT}/cache/xdg-runtime"

launch_shard() {
  local shard="$1" display_number="$2" port="$3"
  shift 3
  (
    cd "${RLBENCH_ROOT}"
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${display_number}"
    export DISPLAY=":${display_number}"
    export XDG_RUNTIME_DIR="${RLBENCH_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks "$@" \
      --protocol-manifest "${PROTOCOL}" \
      --split validation \
      --episodes-per-variation 1 \
      --seed-base 740000 \
      --max-steps 400 \
      --headless \
      --host 127.0.0.1 \
      --port "${port}" \
      --video-dir "${OUTPUT_ROOT}/videos/shard_${shard}" \
      --results-json "${OUTPUT_ROOT}/shard_${shard}.json"
  ) >"${OUTPUT_ROOT}/shard_${shard}.log" 2>&1 &
}

PIDS=()
launch_shard 0 131 12745 close_box open_box; PIDS+=("$!")
launch_shard 1 132 12746 open_microwave slide_cabinet_open; PIDS+=("$!")
launch_shard 2 133 12747 toilet_seat_up open_fridge; PIDS+=("$!")
printf '%s\n' "${PIDS[@]}" >"${OUTPUT_ROOT}/eval.pids"

failed=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then failed=1; fi
done
if [[ "${failed}" -ne 0 ]]; then exit 1; fi

"${RLBENCH_ROOT}/env/conda-prefix/bin/python" - "${OUTPUT_ROOT}" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1])
payloads=[json.loads((root/f"shard_{i}.json").read_text()) for i in range(3)]
rollouts=[r for p in payloads for r in p["rollouts"]]
summary={
 "benchmark":"rlbench", "protocol":payloads[0]["protocol"], "split":"validation",
 "seed":740000, "route":"train-only task-isolated stagnation contact recovery",
 "test_data_used":False, "successes":sum(int(r["success"]) for r in rollouts),
 "episodes":len(rollouts), "success_rate":sum(int(r["success"]) for r in rollouts)/len(rollouts),
 "per_task_success_rate":{r["task"]:float(r["success"]) for r in rollouts}, "rollouts":rollouts,
}
(root/"phase84_contact_recovery_smoke.json").write_text(json.dumps(summary,indent=2))
print(json.dumps({k:summary[k] for k in ("successes","episodes","success_rate")},indent=2))
PY
