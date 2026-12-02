#!/usr/bin/env bash
# Train the coordinate-preserving task-query RLBench route only after all
# frozen train/offline-val episodes and both caches are complete.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RL_ROOT="/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench"
PYTHON="/root/miniconda3/envs/libero/bin/python"
PROTOCOL="${ROOT}/manifests/rlbench_eiwam_mt15_v1.json"
CONVERTED="${RL_ROOT}/data/dynamic_vla/eiwam_mt15_v1_latent"
BASE="${ROOT}/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
INITIAL="${ROOT}/results/phase77_rlbench_eepose_initialmemory10k/adapter_best.pt"
MANIFEST="${ROOT}/manifests/rlbench_eiwam_mt15_phase82_full_query_spatial.json"
FEATURES="${ROOT}/data/rlbench_mt15_feature_cache"
SPATIAL="${ROOT}/data/rlbench_mt15_spatial_cache_g16"
OUTPUT="${ROOT}/results/phase82_rlbench_query_spatial_full10k"
PID_FILE="${OUTPUT}/watch.pid"
mkdir -p "${OUTPUT}"

if [[ "${1:-}" != "--run" ]]; then
  if [[ -f "${PID_FILE}" ]]; then
    pid="$(cat "${PID_FILE}")"
    if [[ -r "/proc/${pid}/cmdline" ]] && tr '\0' ' ' <"/proc/${pid}/cmdline" | grep -q "launch_phase82_query_spatial_when_complete.sh --run"; then
      echo "[phase82-watch] already active pid=${pid}"
      exit 0
    fi
  fi
  nohup setsid bash "$0" --run >>"${OUTPUT}/watch.log" 2>&1 &
  echo "$!" >"${PID_FILE}"
  echo "[phase82-watch] launched pid=$!"
  exit 0
fi

export PYTHONPATH="${ROOT}/src:${ROOT}/scripts:${PYTHONPATH:-}"
while [[ ! -f "${OUTPUT}/summary.json" ]]; do
  "${PYTHON}" "${ROOT}/scripts/cache_rlbench_spatial_grids.py" \
    --converted-root "${CONVERTED}" --output-root "${SPATIAL}" \
    --grid-size 16 --image-size 64
  "${PYTHON}" "${ROOT}/scripts/build_rlbench_eiwam_manifest.py" \
    --protocol-manifest "${PROTOCOL}" --converted-root "${CONVERTED}" \
    --base-checkpoint "${BASE}" --output "${MANIFEST}" \
    --train-episodes-per-task 90 --total-episodes-per-task 100 \
    --frame-interval 2 --window-stride 4 --image-size 64 \
    --state-representation ee_pose_gripper --persistent-initial-frame \
    --allow-incomplete
  ready="$("${PYTHON}" - "${MANIFEST}" "${FEATURES}" "${SPATIAL}" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.load(open(sys.argv[1]))
feature_root, spatial_root = Path(sys.argv[2]), Path(sys.argv[3])
episodes = manifest['episodes']
per_task = {task: 0 for task in manifest['tasks']}
features = spatial = 0
for row in episodes:
    per_task[row['task']] += 1
    relative = Path(row['task']) / f"variation_{row['variation']}" / f"episode_{row['episode_index']:03d}.npy"
    features += (feature_root / relative).exists()
    spatial += (spatial_root / relative).exists()
complete = (
    len(episodes) == 1500
    and all(value == 100 for value in per_task.values())
    and features == len(episodes)
    and spatial == len(episodes)
)
print('yes' if complete else 'no')
print(
    f"[phase82-watch] episodes={len(episodes)}/1500 features={features}/{len(episodes)} "
    f"spatial={spatial}/{len(episodes)}",
    file=sys.stderr,
)
PY
)"
  if [[ "${ready}" == "yes" ]]; then
    "${PYTHON}" "${ROOT}/scripts/build_rlbench_eiwam_manifest.py" \
      --protocol-manifest "${PROTOCOL}" --converted-root "${CONVERTED}" \
      --base-checkpoint "${BASE}" --output "${MANIFEST}" \
      --train-episodes-per-task 90 --total-episodes-per-task 100 \
      --frame-interval 2 --window-stride 4 --image-size 64 \
      --state-representation ee_pose_gripper --persistent-initial-frame
    echo "[phase82-watch] full data/cache gate passed; starting formal training"
    "${PYTHON}" "${ROOT}/scripts/train_eiwam_rlbench.py" \
      --manifest "${MANIFEST}" --base-checkpoint "${BASE}" \
      --initial-adapter-checkpoint "${INITIAL}" --output-dir "${OUTPUT}" \
      --steps 10000 --batch-size 64 --workers 8 --cpu-threads 4 \
      --learning-rate 5e-5 --weight-decay 1e-4 \
      --adapter-rank 16 --latent-action-dim 16 \
      --flow-steps 12 --anchor-weight 1.0 --eval-every 500 --val-batches 200 \
      --feature-cache-root "${FEATURES}" --spatial-cache-root "${SPATIAL}" \
      --spatial-grid-size 16 --spatial-encoder-kind flat_plus_query \
      --spatial-warmup-steps 2000 \
      --sampling-mode task-balanced --seed 20260903
    break
  fi
  sleep 120
done
