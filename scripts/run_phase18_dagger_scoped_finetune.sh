#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
RECOVERY="$ROOT/manifests/phase18_dagger_round1.json"
REPLAY="$ROOT/manifests/libero_four_suite_v1_phase_language.json"
INIT="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt"
BASE="$ROOT/results/phase18_dagger_scoped_finetune"
export PYTHONPATH="$ROOT/src"
run_one() {
 local name=$1 scope=$2 steps=$3 lr=$4; rm -rf "$BASE/$name"
 "$PY" "$ROOT/scripts/train_libero_short.py" --manifest "$RECOVERY" --replay-manifest "$REPLAY" --init-checkpoint "$INIT" --output-dir "$BASE/$name" --steps "$steps" --batch-size 2 --workers 0 --hidden 776 --experts 8 --top-k 2 --capacity-factor 3 --dispatch-mode dense_reference --learning-rate "$lr" --seed 20260834 --memory-cap-gib 12 --router-supervision-weight 0 --action-route-conditioning --language-mode tokens --use-wrist --mode action_only --action-finetune-scope "$scope" >"$BASE/$name.log" 2>&1
}
mkdir -p "$BASE"
run_one output10_lr1e4 flow_output 10 1e-4 & p1=$!
run_one output20_lr3e5 flow_output 20 3e-5 & p2=$!
run_one output50_lr1e5 flow_output 50 1e-5 & p3=$!
run_one flow5_lr1e5 flow 5 1e-5 & p4=$!
for p in "$p1" "$p2" "$p3" "$p4"; do wait "$p"; done
"$PY" - "$BASE" <<'PY'
import json,pathlib,sys
for p in sorted(pathlib.Path(sys.argv[1]).glob('*/result.json')):
 x=json.loads(p.read_text());print(p.parent.name,x['trainable_parameters'],x['validation_before']['action'],x['validation_after']['action'])
PY
