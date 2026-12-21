#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
INIT=results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt
COMMON=(
  --manifest manifests/phase40_object9_true_phase_language.json
  --dataset-kind libero --init-checkpoint "$INIT"
  --batch-size 4 --workers 4 --hidden 776 --experts 8 --top-k 2
  --capacity-factor 3.0 --dispatch-mode dense_reference
  --memory-cap-gib 4 --language-mode tokens --use-wrist
  --action-route-conditioning --mode action_only --min-lr-ratio 1.0
)
"$PY" scripts/train_libero_short.py "${COMMON[@]}" \
  --action-finetune-scope flow_output --steps 800 --learning-rate 1e-5 \
  --initial-window-repeats 4 --seed 20260845 \
  --output-dir results/phase41_object9_preserve_vision/flowout_s800_lr1e5_r4 &
P1=$!
"$PY" scripts/train_libero_short.py "${COMMON[@]}" \
  --action-finetune-scope flow --steps 600 --learning-rate 5e-6 \
  --initial-window-repeats 4 --seed 20260846 \
  --output-dir results/phase41_object9_preserve_vision/flow_s600_lr5e6_r4 &
P2=$!
"$PY" scripts/train_libero_short.py "${COMMON[@]}" \
  --action-finetune-scope flow --steps 800 --learning-rate 2e-6 \
  --initial-window-repeats 8 --seed 20260847 \
  --output-dir results/phase41_object9_preserve_vision/flow_s800_lr2e6_r8 &
P3=$!
wait "$P1" "$P2" "$P3"
