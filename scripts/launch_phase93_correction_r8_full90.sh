#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
CORRECTIONS="${ROOT}/results/phase93_rlbench_train_corrections/open_box_train90/manifest.json"
OUT="${ROOT}/results/phase93_rlbench_correction_r8_full90"
mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

if [[ ! -f "${CORRECTIONS}" ]]; then
  echo "merged correction manifest is not complete: ${CORRECTIONS}" >&2
  exit 2
fi

/root/miniconda3/envs/libero/bin/python \
  scripts/audit_rlbench_correction_manifest.py \
  --manifest "${CORRECTIONS}" --expected-episodes 90 --min-samples 500 \
  | tee "${OUT}/input_audit.json"

if [[ -f "${OUT}/train.pid" ]] && kill -0 "$(cat "${OUT}/train.pid")" 2>/dev/null; then
  echo "phase93 training is already active: pid=$(cat "${OUT}/train.pid")" >&2
  exit 3
fi

nohup /root/miniconda3/envs/libero/bin/python \
  scripts/train_eiwam_rlbench_corrections.py \
  --correction-manifest "${CORRECTIONS}" \
  --formal-manifest manifests/rlbench_eiwam_mt15_phase82_full_query_spatial.json \
  --initial-adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --output-dir "${OUT}" \
  --holdout-episodes 80 81 82 83 84 85 86 87 88 89 \
  --task-action-rank 8 \
  --steps 2000 --batch-size 8 \
  --learning-rate 2e-4 --weight-decay 1e-4 \
  --residual-l2-weight 0.01 --eval-every 100 \
  --workers 0 --cpu-threads 8 --seed 20260902 \
  >"${OUT}/train.log" 2>&1 < /dev/null &
PID="$!"
echo "${PID}" >"${OUT}/train.pid"
echo "[phase93-train] pid=${PID} output=${OUT}"
