#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
RL_ROOT="${RL_ROOT:-/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench}"
PORT="${PORT:-12753}"
POLICY_PID="${POLICY_PID:-24568}"
DISPLAY_NUMBER="${DISPLAY_NUMBER:-160}"
OUT="${ROOT}/results/phase107_rlbench_keypose_incremental_l24_r32/eval_open_box_seed740000"
mkdir -p "${OUT}" "${RL_ROOT}/cache/xdg-runtime"
chmod 700 "${RL_ROOT}/cache/xdg-runtime"

policy_cmd="$(ps -p "${POLICY_PID}" -o cmd= || true)"
if [[ "${policy_cmd}" != *"phase105_rlbench_keypose_route_l24_r32/route_best.pt"* \
   || "${policy_cmd}" != *"--port ${PORT}"* ]]; then
  echo "refusing unverified Phase107 policy pid=${POLICY_PID}: ${policy_cmd}" >&2
  exit 3
fi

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
    --split validation --episodes-per-variation 1 --seed-base 740000 \
    --max-steps 400 --environment-step-timeout-seconds 60 \
    --headless --host 127.0.0.1 --port "${PORT}" \
    --video-dir "${OUT}/videos" \
    --results-json "${OUT}/open_box.json"
) >"${OUT}/evaluator.log" 2>&1

/root/miniconda3/envs/libero/bin/python \
  "${ROOT}/scripts/summarize_rlbench_closed_loop.py" \
  --result "${OUT}/open_box.json" \
  --output "${OUT}/open_box.summary.json"

/root/miniconda3/envs/libero/bin/python - "${OUT}/open_box.summary.json" <<'PY'
import hashlib
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
summary = json.loads(path.read_text())
print(json.dumps({
    "successes": summary["micro_successes"],
    "trials": summary["micro_trials"],
    "errors": summary["errors"],
    "source_sha256": summary["source_sha256"],
    "summary_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
}, indent=2))
PY
