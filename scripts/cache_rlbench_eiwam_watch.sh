#!/usr/bin/env bash
# Incrementally cache frozen visual features while RLBench conversion grows.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/root/miniconda3/envs/libero/bin/python"
CONVERTED="/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench/data/dynamic_vla/eiwam_mt15_v1_latent"
BASE="${ROOT}/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
OUTPUT="${ROOT}/data/rlbench_mt15_feature_cache"
LOG_DIR="${ROOT}/results/phase73_rlbench_feature_cache"
PID_FILE="${LOG_DIR}/watch.pid"
mkdir -p "${LOG_DIR}"

if [[ "${1:-}" != "--run" ]]; then
  if [[ -f "${PID_FILE}" ]]; then
    pid="$(cat "${PID_FILE}")"
    if [[ -r "/proc/${pid}/cmdline" ]] && tr '\0' ' ' <"/proc/${pid}/cmdline" | grep -q "cache_rlbench_eiwam_watch.sh --run"; then
      echo "[feature-watch] already active pid=${pid}"
      exit 0
    fi
  fi
  nohup setsid bash "$0" --run >>"${LOG_DIR}/watch.log" 2>&1 &
  echo "$!" >"${PID_FILE}"
  echo "[feature-watch] launched pid=$!"
  exit 0
fi

export PYTHONPATH="${ROOT}/src:${ROOT}/scripts:${PYTHONPATH:-}"
while true; do
  "${PYTHON}" "${ROOT}/scripts/cache_rlbench_eiwam_features.py" \
    --converted-root "${CONVERTED}" --base-checkpoint "${BASE}" \
    --output-root "${OUTPUT}" --batch-frames 256 --device cuda
  collectors="$(${PYTHON} - <<'PY'
from pathlib import Path
count=0
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try: args=path.read_bytes().split(b'\0')
    except OSError: continue
    if any(arg.endswith(b'/collect_eiwam_mt15_demos.py') for arg in args): count+=1
print(count)
PY
)"
  echo "[feature-watch] active_collectors=${collectors}"
  [[ "${collectors}" == "0" ]] && break
  sleep 120
done
