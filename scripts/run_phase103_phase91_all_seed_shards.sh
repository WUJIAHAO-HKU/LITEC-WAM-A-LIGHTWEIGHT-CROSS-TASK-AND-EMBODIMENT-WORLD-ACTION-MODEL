#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${1:-12751}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-157}"
P91="${ROOT}/results/phase91_rlbench_correction_r8_pilot"
OUT="${P91}/eval_open_box_validation5"
SHARDS="${ROOT}/results/phase103_rlbench_eval_timeout_guard/phase91/shards"
mkdir -p "${OUT}" "${SHARDS}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

policy_pid="$(cat "${P91}/policy_logs/port_${PORT}.pid")"
policy_cmd="$(ps -p "${policy_pid}" -o cmd= || true)"
if [[ "${policy_cmd}" != *"phase91_rlbench_correction_r8_pilot/adapter_best.pt"* \
   || "${policy_cmd}" != *"--port ${PORT}"* ]]; then
  echo "refusing unverified Phase91 policy pid=${policy_pid}: ${policy_cmd}" >&2
  exit 3
fi

old_parent="${OLD_EVAL_PARENT:-}"
if [[ -z "${old_parent}" ]]; then
  echo "OLD_EVAL_PARENT must name the verified legacy Phase91 evaluator parent" >&2
  exit 4
fi
old_parent_cmd="$(ps -p "${old_parent}" -o cmd= || true)"
if [[ "${old_parent_cmd}" != *"launch_phase91_correction_openbox_validation5.sh"* ]]; then
  echo "refusing unverified Phase91 evaluator parent pid=${old_parent}: ${old_parent_cmd}" >&2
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

# The legacy evaluator did not atomically journal rollouts. Its two videos remain
# diagnostic only and are deliberately excluded from the formal fixed-seed rerun.
if [[ -d "${OUT}/videos" && ! -e "${OUT}/legacy_pre_phase103_videos" ]]; then
  mv "${OUT}/videos" "${OUT}/legacy_pre_phase103_videos"
fi
if [[ -f "${OUT}/eval.log" && ! -e "${OUT}/legacy_pre_phase103_eval.log" ]]; then
  mv "${OUT}/eval.log" "${OUT}/legacy_pre_phase103_eval.log"
fi
echo "$$" >"${OUT}/eval.pid"

for seed in 740000 740001 740002 740003 740004; do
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
  --sources "${SHARDS}/seed_740000.json" "${SHARDS}/seed_740001.json" \
            "${SHARDS}/seed_740002.json" "${SHARDS}/seed_740003.json" \
            "${SHARDS}/seed_740004.json" \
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
print("[phase103-phase91-terminal] successes={}/{} errors={}".format(
    sum(bool(item["success"]) for item in d["rollouts"]),
    len(d["rollouts"]),
    sum(item.get("error") is not None for item in d["rollouts"]),
))
PY
