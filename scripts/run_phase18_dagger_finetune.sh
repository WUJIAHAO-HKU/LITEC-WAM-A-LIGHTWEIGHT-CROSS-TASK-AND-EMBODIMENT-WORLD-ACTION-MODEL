#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
MANIFEST="$ROOT/manifests/phase18_dagger_round1.json"
INIT="$ROOT/results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt"
BASE="$ROOT/results/phase18_dagger_finetune"
export PYTHONPATH="$ROOT/src"

run_one() {
  local name=$1 steps=$2 lr=$3
  rm -rf "$BASE/$name"
  "$PY" "$ROOT/scripts/train_libero_short.py" \
    --manifest "$MANIFEST" --init-checkpoint "$INIT" \
    --output-dir "$BASE/$name" --steps "$steps" --batch-size 4 --workers 0 \
    --hidden 776 --experts 8 --top-k 2 --capacity-factor 3 \
    --dispatch-mode dense_reference --learning-rate "$lr" \
    --seed 20260834 --memory-cap-gib 12 --router-supervision-weight 0 \
    --action-route-conditioning --language-mode tokens --use-wrist \
    --mode action_only >"$BASE/$name.log" 2>&1
}

mkdir -p "$BASE"
run_one s5_lr1e5 5 1e-5 & p1=$!
run_one s10_lr1e5 10 1e-5 & p2=$!
run_one s20_lr1e5 20 1e-5 & p3=$!
run_one s40_lr5e6 40 5e-6 & p4=$!
run_one s20_lr3e5 20 3e-5 & p5=$!
status=0
for pid in "$p1" "$p2" "$p3" "$p4" "$p5"; do wait "$pid" || status=1; done

"$PY" - "$BASE" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
rows=[]
for result in sorted(root.glob('*/result.json')):
    x=json.loads(result.read_text())
    rows.append({
        'name':result.parent.name,
        'steps':x['steps'],
        'lr':x['learning_rate'],
        'recovery_last':x['history'][-1]['action'],
        'base_val_before':x['validation_before']['action'],
        'base_val_after':x['validation_after']['action'],
        'grad_norm_last':x['history'][-1]['grad_norm'],
    })
print(json.dumps(rows,sort_keys=True))
PY
exit "$status"
