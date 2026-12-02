#!/usr/bin/env bash
set -euo pipefail
PAPER_ROOT="${PAPER_ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RLBENCH_ROOT="${RLBENCH_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PROTOCOL="${PAPER_ROOT}/manifests/rlbench_eiwam_mt15_v1.json"
OUTPUT_ROOT="${PAPER_ROOT}/results/phase87_rlbench_task_action_lora_r8/eval_validation_smoke_seed740000"
mkdir -p "${OUTPUT_ROOT}/videos" "${RLBENCH_ROOT}/cache/xdg-runtime"

launch_shard() {
  local shard="$1" display_number="$2" port="$3"; shift 3
  (
    cd "${RLBENCH_ROOT}"
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${display_number}"
    export DISPLAY=":${display_number}"
    export XDG_RUNTIME_DIR="${RLBENCH_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks "$@" --protocol-manifest "${PROTOCOL}" --split validation \
      --episodes-per-variation 1 --seed-base 740000 --max-steps 400 --headless \
      --host 127.0.0.1 --port "${port}" \
      --video-dir "${OUTPUT_ROOT}/videos/shard_${shard}" \
      --results-json "${OUTPUT_ROOT}/shard_${shard}.json"
  ) >"${OUTPUT_ROOT}/shard_${shard}.log" 2>&1 &
}

PIDS=()
launch_shard 0 137 12749 close_box close_microwave plug_charger_in_power_supply toilet_seat_down take_umbrella_out_of_umbrella_stand; PIDS+=("$!")
launch_shard 1 138 12750 put_umbrella_in_umbrella_stand slide_cabinet_open close_fridge pick_and_lift open_box; PIDS+=("$!")
launch_shard 2 139 12751 open_microwave unplug_charger toilet_seat_up open_fridge; PIDS+=("$!")
printf '%s\n' "${PIDS[@]}" >"${OUTPUT_ROOT}/eval.pids"
failed=0
for pid in "${PIDS[@]}"; do if ! wait "${pid}"; then failed=1; fi; done
[[ "${failed}" -eq 0 ]]
