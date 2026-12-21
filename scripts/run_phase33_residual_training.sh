#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src
COMMON=(
  scripts/train_libero_short.py --dataset-kind libero
  --manifest manifests/phase33_residual_contact.json
  --init-checkpoint results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt
  --steps 1600 --batch-size 32 --workers 4 --hidden 776 --experts 8 --top-k 2
  --capacity-factor 3.0 --dispatch-mode dense_reference --seed 20260842
  --memory-cap-gib 16 --action-route-conditioning --language-mode tokens --use-wrist
  --mode action_only --warmup-steps 80 --min-lr-ratio 0.15
)
mkdir -p results/phase33_residual_contact
CUDA_VISIBLE_DEVICES=0 "$PY" "${COMMON[@]}" --learning-rate 5e-6 \
  --action-finetune-scope full --output-dir results/phase33_residual_contact/full_s1600_lr5e6 \
  > results/phase33_residual_contact/full_s1600_lr5e6.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=0 "$PY" "${COMMON[@]}" --learning-rate 1e-5 \
  --action-finetune-scope flow --output-dir results/phase33_residual_contact/flow_s1600_lr1e5 \
  > results/phase33_residual_contact/flow_s1600_lr1e5.log 2>&1 &
P2=$!
status=0
wait "$P1" || status=$?
wait "$P2" || status=$?
exit "$status"
