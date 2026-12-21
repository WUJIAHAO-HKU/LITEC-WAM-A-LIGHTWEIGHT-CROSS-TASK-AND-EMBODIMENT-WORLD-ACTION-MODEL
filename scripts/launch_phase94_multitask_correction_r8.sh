#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/blockdata/SparseRoute-WAM-Paper}"
OUT="${ROOT}/results/phase94_rlbench_multitask_correction_r8"
OPEN_BOX="${ROOT}/results/phase93_rlbench_train_corrections/open_box_train90/manifest.json"
BASE="${ROOT}/results/phase94_rlbench_multitask_train_corrections"
SLIDE="${BASE}/slide_cabinet_open_train20/manifest.json"
CLOSE_BOX="${BASE}/close_box_train20/manifest.json"
PICK="${BASE}/pick_and_lift_train20/manifest.json"
TOILET="${BASE}/toilet_seat_up_train20/manifest.json"
mkdir -p "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}"

for manifest in "${OPEN_BOX}" "${SLIDE}" "${CLOSE_BOX}" "${PICK}" "${TOILET}"; do
  if [[ ! -f "${manifest}" ]]; then
    echo "correction manifest is not complete: ${manifest}" >&2
    exit 2
  fi
done

/root/miniconda3/envs/libero/bin/python scripts/audit_rlbench_correction_manifest.py \
  --manifest "${OPEN_BOX}" --expected-episodes 90 --min-samples 500 \
  >"${OUT}/audit_open_box.json"
for pair in \
  "${SLIDE}:slide_cabinet_open" \
  "${CLOSE_BOX}:close_box" \
  "${PICK}:pick_and_lift" \
  "${TOILET}:toilet_seat_up"; do
  manifest="${pair%%:*}"; task="${pair##*:}"
  /root/miniconda3/envs/libero/bin/python scripts/audit_rlbench_correction_manifest.py \
    --manifest "${manifest}" --expected-episodes 20 --min-samples 100 \
    >"${OUT}/audit_${task}.json"
done

if [[ -f "${OUT}/train.pid" ]] && kill -0 "$(cat "${OUT}/train.pid")" 2>/dev/null; then
  echo "Phase94 multitask training is already active" >&2
  exit 3
fi

nohup /root/miniconda3/envs/libero/bin/python \
  scripts/train_eiwam_rlbench_multitask_corrections.py \
  --correction-manifests "${OPEN_BOX}" "${SLIDE}" "${CLOSE_BOX}" "${PICK}" "${TOILET}" \
  --holdout-counts 10 2 2 2 2 \
  --formal-manifest manifests/rlbench_eiwam_mt15_phase82_full_query_spatial.json \
  --initial-adapter-checkpoint results/phase82_rlbench_query_spatial_full10k/adapter_best.pt \
  --output-dir "${OUT}" --task-action-rank 8 \
  --steps 3000 --batch-size 8 --learning-rate 2e-4 --weight-decay 1e-4 \
  --residual-l2-weight 0.01 --eval-every 100 \
  --workers 0 --cpu-threads 8 --seed 20260902 \
  >"${OUT}/train.log" 2>&1 < /dev/null &
PID="$!"
echo "${PID}" >"${OUT}/train.pid"
echo "[phase94-train] pid=${PID} output=${OUT}"
