#!/usr/bin/env bash
# Wait for 15-task train/val coverage, then launch the first honest MT15 pilot.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RL_ROOT="/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench"
PYTHON="/root/miniconda3/envs/libero/bin/python"
PROTOCOL="${ROOT}/manifests/rlbench_eiwam_mt15_v1.json"
CONVERTED="${RL_ROOT}/data/dynamic_vla/eiwam_mt15_v1_latent"
BASE="${ROOT}/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
MANIFEST="${ROOT}/manifests/rlbench_eiwam_mt15_phase73_pilot.json"
OUTPUT="${ROOT}/results/phase73_rlbench_mt15_pilot"
FEATURES="${ROOT}/data/rlbench_mt15_feature_cache"
LOG_DIR="${ROOT}/results/phase73_rlbench_mt15_pilot"
PID_FILE="${LOG_DIR}/watch.pid"
mkdir -p "${LOG_DIR}"

if [[ "${1:-}" != "--run" ]]; then
  if [[ -f "${PID_FILE}" ]]; then
    pid="$(cat "${PID_FILE}")"
    if [[ -r "/proc/${pid}/cmdline" ]] && tr '\0' ' ' <"/proc/${pid}/cmdline" | grep -q "launch_phase73_rlbench_pilot_when_ready.sh --run"; then
      echo "[phase73-watch] already active pid=${pid}"
      exit 0
    fi
  fi
  nohup setsid bash "$0" --run >>"${LOG_DIR}/watch.log" 2>&1 &
  echo "$!" >"${PID_FILE}"
  echo "[phase73-watch] launched pid=$!"
  exit 0
fi

export PYTHONPATH="${ROOT}/src:${ROOT}/scripts:${PYTHONPATH:-}"
while [[ ! -f "${OUTPUT}/summary.json" ]]; do
  "${PYTHON}" "${ROOT}/scripts/build_rlbench_eiwam_manifest.py" \
    --protocol-manifest "${PROTOCOL}" --converted-root "${CONVERTED}" \
    --base-checkpoint "${BASE}" --output "${MANIFEST}" --allow-incomplete
  ready="$("${PYTHON}" - "${MANIFEST}" "${FEATURES}" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
train={x['task'] for x in p['episodes'] if x['split']=='train'}
val={x['task'] for x in p['episodes'] if x['split']=='val'}
tasks=set(p['tasks'])
from pathlib import Path
feature_root=Path(sys.argv[2])
cached=sum((feature_root/x['task']/f"episode_{x['episode_index']:03d}.npy").exists() for x in p['episodes'])
print('yes' if train==tasks and val==tasks and cached==len(p['episodes']) else 'no')
print(f"[phase73-watch] train_coverage={len(train)}/15 val_coverage={len(val)}/15 cache={cached}/{len(p['episodes'])}",file=sys.stderr)
PY
)"
  if [[ "${ready}" == "yes" ]]; then
    echo "[phase73-watch] coverage gate passed; starting pilot training"
    "${PYTHON}" "${ROOT}/scripts/train_eiwam_rlbench.py" \
      --manifest "${MANIFEST}" --base-checkpoint "${BASE}" --output-dir "${OUTPUT}" \
      --allow-incomplete-pilot --steps 1500 --batch-size 16 --workers 12 \
      --feature-cache-root "${FEATURES}" \
      --learning-rate 2e-4 --adapter-rank 16 --latent-action-dim 16 \
      --anchor-weight 1.0 --flow-steps 12 --eval-every 100 --val-batches 200 \
      --sampling-mode task-balanced
    break
  fi
  sleep 120
done
