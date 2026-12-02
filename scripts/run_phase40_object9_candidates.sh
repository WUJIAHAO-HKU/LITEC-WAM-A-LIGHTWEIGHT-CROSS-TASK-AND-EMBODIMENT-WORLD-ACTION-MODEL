#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0

"$PY" scripts/filter_suite_manifest.py \
  --input manifests/libero_four_suite_v1_phase_language.json \
  --output manifests/phase40_object9_true_phase_language.json \
  --suite libero_object \
  --task-substring pick_up_the_orange_juice_and_place_it_in_the_basket \
  --phase-plan-map manifests/phase40_object9_phase_plan.json

INIT=results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt
COMMON=(
  --manifest manifests/phase40_object9_true_phase_language.json
  --dataset-kind libero
  --init-checkpoint "$INIT"
  --batch-size 4
  --workers 4
  --hidden 776
  --experts 8
  --top-k 2
  --capacity-factor 3.0
  --dispatch-mode dense_reference
  --memory-cap-gib 4
  --language-mode tokens
  --use-wrist
  --action-route-conditioning
  --mode action_only
  --action-finetune-scope full
  --min-lr-ratio 1.0
)

"$PY" scripts/train_libero_short.py "${COMMON[@]}" \
  --steps 300 --learning-rate 2e-6 --initial-window-repeats 0 \
  --seed 20260842 --output-dir results/phase40_object9_recovery/full_s300_lr2e6_r0 &
P1=$!
"$PY" scripts/train_libero_short.py "${COMMON[@]}" \
  --steps 400 --learning-rate 5e-6 --initial-window-repeats 4 \
  --seed 20260843 --output-dir results/phase40_object9_recovery/full_s400_lr5e6_r4 &
P2=$!
"$PY" scripts/train_libero_short.py "${COMMON[@]}" \
  --steps 600 --learning-rate 2e-6 --initial-window-repeats 8 \
  --seed 20260844 --output-dir results/phase40_object9_recovery/full_s600_lr2e6_r8 &
P3=$!
wait "$P1" "$P2" "$P3"
