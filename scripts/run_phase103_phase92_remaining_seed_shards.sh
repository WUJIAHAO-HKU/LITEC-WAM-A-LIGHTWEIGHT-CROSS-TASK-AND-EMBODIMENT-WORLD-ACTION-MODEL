#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:-12753}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-156}"
P92="${ROOT}/results/phase92_rlbench_correction_pose_tube"
OUT="${P92}/eval_open_box_validation5"
SHARDS="${ROOT}/results/phase103_rlbench_eval_timeout_guard/phase92/shards"
mkdir -p "${SHARDS}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

policy_pid="$(cat "${P92}/policy_logs/port_${PORT}.pid")"
policy_cmd="$(ps -p "${policy_pid}" -o cmd= || true)"
if [[ "${policy_cmd}" != *"phase91_rlbench_correction_r8_pilot/adapter_best.pt"* \
   || "${policy_cmd}" != *"--port ${PORT}"* \
   || "${policy_cmd}" != *"--contact-recovery-use-expert-gripper"* ]]; then
  echo "refusing unverified Phase92 policy pid=${policy_pid}: ${policy_cmd}" >&2
  exit 3
fi

old_parent="${OLD_EVAL_PARENT:-}"
if [[ -z "${old_parent}" ]]; then
  echo "OLD_EVAL_PARENT must name the already verified Phase92 evaluator parent" >&2
  exit 4
fi
old_parent_cmd="$(ps -p "${old_parent}" -o cmd= || true)"
if [[ "${old_parent_cmd}" != *"restart_phase103_phase92_timeout60.sh"* ]]; then
  echo "refusing unverified Phase92 evaluator parent pid=${old_parent}: ${old_parent_cmd}" >&2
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

cp "${OUT}/open_box.json" "${SHARDS}/prefix_740000_740002.json"
echo "$$" >"${OUT}/eval.pid"

for seed in 740003 740004; do
  (
    cd "${RL_ROOT}"
    # shellcheck disable=SC1091
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "${DISPLAY_NUMBER}"
    export DISPLAY=":${DISPLAY_NUMBER}"
    export XDG_RUNTIME_DIR="${RL_ROOT}/cache/xdg-runtime"
    "${RL_SIM_PYTHON}" controlvla_eval/run_rlbench_eval.py \
      --tasks open_box \
      --protocol-manifest "${ROOT}/manifests/rlbench_eiwam_mt15_v1.json" \
      --split validation --episodes-per-variation 1 --seed-base "${seed}" \
      --max-steps 400 --environment-step-timeout-seconds 60 \
      --headless --host 127.0.0.1 --port "${PORT}" \
      --video-dir "${SHARDS}/videos_${seed}" \
      --results-json "${SHARDS}/seed_${seed}.json"
  ) >"${SHARDS}/seed_${seed}.log" 2>&1
done

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/merge_phase103_rlbench_seed_shards.py" \
  --sources "${SHARDS}/prefix_740000_740002.json" \
            "${SHARDS}/seed_740003.json" "${SHARDS}/seed_740004.json" \
  --expected-seeds 740000 740001 740002 740003 740004 \
  --output "${OUT}/open_box.json"

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/summarize_rlbench_closed_loop.py" \
  --result "${OUT}/open_box.json" --output "${OUT}/official_summary.json"

policy_cmd="$(ps -p "${policy_pid}" -o cmd= || true)"
if [[ "${policy_cmd}" == *"phase91_rlbench_correction_r8_pilot/adapter_best.pt"* \
   && "${policy_cmd}" == *"--port ${PORT}"* ]]; then
  kill "${policy_pid}"
fi

python3 - "${OUT}/open_box.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
print("[phase103-phase92-terminal] successes={}/{} errors={}".format(
    sum(bool(item["success"]) for item in d["rollouts"]),
    len(d["rollouts"]),
    sum(item.get("error") is not None for item in d["rollouts"]),
))
PY
