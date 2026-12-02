#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
RECOVERY="$ROOT/manifests/phase18_dagger_contact.json"
REPLAY="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
INIT="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt"
BASE="$ROOT/results/phase18_dagger_contact_finetune"
export PYTHONPATH="$ROOT/src"
run_one(){ local n=$1 s=$2 l=$3; rm -rf "$BASE/$n"; "$PY" "$ROOT/scripts/train_libero_short.py" --manifest "$RECOVERY" --replay-manifest "$REPLAY" --init-checkpoint "$INIT" --output-dir "$BASE/$n" --steps "$s" --batch-size 2 --workers 0 --hidden 776 --experts 8 --top-k 2 --capacity-factor 3 --dispatch-mode dense_reference --learning-rate "$l" --seed 20260834 --memory-cap-gib 12 --router-supervision-weight 0 --action-route-conditioning --language-mode tokens --use-wrist --mode action_only --action-finetune-scope flow_output >"$BASE/$n.log" 2>&1; }
mkdir -p "$BASE"; run_one output20_lr3e5 20 3e-5 & p1=$!; run_one output50_lr1e5 50 1e-5 & p2=$!; wait "$p1"; wait "$p2"
