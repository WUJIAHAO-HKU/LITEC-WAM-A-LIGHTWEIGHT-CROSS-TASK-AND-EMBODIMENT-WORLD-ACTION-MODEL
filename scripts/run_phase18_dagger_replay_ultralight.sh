#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
RECOVERY="$ROOT/manifests/phase18_dagger_round1.json"
REPLAY="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
INIT="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt"
BASE="$ROOT/results/phase18_dagger_replay_finetune"
export PYTHONPATH="$ROOT/src"
for spec in s1_lr1e5:1 s2_lr1e5:2; do
  name=${spec%%:*}; steps=${spec##*:}; rm -rf "$BASE/$name"
  "$PY" "$ROOT/scripts/train_libero_short.py" \
    --manifest "$RECOVERY" --replay-manifest "$REPLAY" --init-checkpoint "$INIT" \
    --output-dir "$BASE/$name" --steps "$steps" --batch-size 2 --workers 0 \
    --hidden 776 --experts 8 --top-k 2 --capacity-factor 3 \
    --dispatch-mode dense_reference --learning-rate 1e-5 --seed 20260834 \
    --memory-cap-gib 12 --router-supervision-weight 0 --action-route-conditioning \
    --language-mode tokens --use-wrist --mode action_only
done
