#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
CORRECTIONS="${ROOT}/results/phase91_rlbench_train_corrections/open_box_train10/manifest.json"
OUT="${ROOT}/results/phase91_rlbench_correction_r8_pilot"
mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

if [[ ! -f "${CORRECTIONS}" ]]; then
  echo "correction manifest is not complete: ${CORRECTIONS}" >&2
  exit 2
fi

nohup /root/miniconda3/envs/libero/bin/python \
  scripts/train_eiwam_rlbench_corrections.py \
  --correction-manifest "${CORRECTIONS}" \
  --formal-manifest manifests/rlbench_eiwam_mt15_phase82_full_query_spatial.json \
  --initial-adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --output-dir "${OUT}" \
  --holdout-episodes 8 9 \
  --task-action-rank 8 \
  --steps 1000 --batch-size 16 \
  --learning-rate 2e-4 --weight-decay 1e-4 \
  --residual-l2-weight 0.01 --eval-every 100 \
  --workers 0 --cpu-threads 4 --seed 20260902 \
  >"${OUT}/train.log" 2>&1 < /dev/null &
PID="$!"
echo "${PID}" >"${OUT}/train.pid"
echo "[phase91-correction] pid=${PID} output=${OUT}"
