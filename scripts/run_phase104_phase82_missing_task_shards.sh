#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:-12742}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-158}"
P82="${ROOT}/results/phase82_rlbench_query_spatial_full10k"
SMOKE="${P82}/eval_validation_smoke/mt15_seed740000"
P104="${ROOT}/results/phase104_rlbench_complete_mt15_baseline"
SHARDS="${P104}/phase82_missing5/shards"
mkdir -p "${SHARDS}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

policy_pid="${POLICY_PID:-17325}"
policy_cmd="$(ps -p "${policy_pid}" -o cmd= || true)"
if [[ "${policy_cmd}" != *"phase82_rlbench_query_spatial_full10k/adapter_best.pt"* \
   || "${policy_cmd}" != *"--port ${PORT}"* ]]; then
  echo "refusing unverified Phase82 policy pid=${policy_pid}: ${policy_cmd}" >&2
  exit 3
fi

old_parent="${OLD_EVAL_PARENT:-}"
if [[ -z "${old_parent}" ]]; then
  echo "OLD_EVAL_PARENT must name the verified legacy Phase82 evaluator parent" >&2
  exit 4
fi
old_parent_cmd="$(ps -p "${old_parent}" -o cmd= || true)"
if [[ "${old_parent_cmd}" != *"launch_phase82_mt15_validation_smoke.sh"* ]]; then
  echo "refusing unverified Phase82 evaluator parent pid=${old_parent}: ${old_parent_cmd}" >&2
  exit 4
fi
mapfile -t children < <(pgrep -P "${old_parent}" || true)
for child in "${children[@]}"; do
  child_cmd="$(ps -p "${child}" -o cmd= || true)"
  [[ "${child_cmd}" == *"controlvla_eval/run_rlbench_eval.py"* ]] || {
    echo "refusing unverified evaluator child pid=${child}: ${child_cmd}" >&2
    exit 5
  }
done
if ((${#children[@]})); then kill -TERM "${children[@]}"; fi
kill -TERM "${old_parent}"
sleep 2
for child in "${children[@]}"; do kill -0 "${child}" 2>/dev/null && kill -KILL "${child}" || true; done
kill -0 "${old_parent}" 2>/dev/null && kill -KILL "${old_parent}" || true

if [[ -d "${SMOKE}/videos/shard_2" && ! -e "${SMOKE}/videos/legacy_pre_phase104_shard_2" ]]; then
  mv "${SMOKE}/videos/shard_2" "${SMOKE}/videos/legacy_pre_phase104_shard_2"
fi
if [[ -f "${SMOKE}/shard_2.log" && ! -e "${SMOKE}/legacy_pre_phase104_shard_2.log" ]]; then
  mv "${SMOKE}/shard_2.log" "${SMOKE}/legacy_pre_phase104_shard_2.log"
fi

tasks=(open_box open_microwave unplug_charger toilet_seat_up open_fridge)
for task in "${tasks[@]}"; do
  (
    cd "${RL_ROOT}"
    # shellcheck disable=SC1091
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${DISPLAY_NUMBER}"
    export DISPLAY=":${DISPLAY_NUMBER}"
    export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks "${task}" \
      --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
      --split validation --episodes-per-variation 1 --seed-base 740000 \
      --max-steps 400 --environment-step-timeout-seconds 60 \
      --headless --host 127.0.0.1 --port "${PORT}" \
      --video-dir "${SHARDS}/videos_${task}" \
      --results-json "${SHARDS}/${task}.json"
  ) >"${SHARDS}/${task}.log" 2>&1
done

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/merge_phase104_rlbench_task_shards.py" \
  --sources "${SMOKE}/shard_0.json" "${SMOKE}/shard_1.json" \
            "${SHARDS}/open_box.json" "${SHARDS}/open_microwave.json" \
            "${SHARDS}/unplug_charger.json" "${SHARDS}/toilet_seat_up.json" \
            "${SHARDS}/open_fridge.json" \
  --expected-tasks reach_target close_box close_microwave plug_charger_in_power_supply \
            toilet_seat_down take_umbrella_out_of_umbrella_stand \
            put_umbrella_in_umbrella_stand slide_cabinet_open close_fridge \
            pick_and_lift open_box open_microwave unplug_charger toilet_seat_up \
            open_fridge \
  --expected-seed 740000 \
  --output "${P104}/phase82_mt15_validation_seed740000.json"

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/summarize_rlbench_closed_loop.py" \
  --result "${P104}/phase82_mt15_validation_seed740000.json" \
  --output "${P104}/phase82_mt15_validation_seed740000_official_summary.json"

policy_cmd="$(ps -p "${policy_pid}" -o cmd= || true)"
if [[ "${policy_cmd}" == *"phase82_rlbench_query_spatial_full10k/adapter_best.pt"* \
   && "${policy_cmd}" == *"--port ${PORT}"* ]]; then
  kill "${policy_pid}"
fi

python3 - "${P104}/phase82_mt15_validation_seed740000.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
print("[phase104-phase82-terminal] successes={}/{} errors={}".format(
    sum(bool(item["success"]) for item in d["rollouts"]),
    len(d["rollouts"]),
    sum(item.get("error") is not None for item in d["rollouts"]),
))
PY
