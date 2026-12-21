#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
CALVIN=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/calvin
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
OUT="$ROOT/results/calvin_debug_sparse_closed_loop_smoke"
export PYTHONPATH="$ROOT/src"
export WAM_CALVIN_BRIDGE_DIR="$CALVIN/controlvla_eval"
mkdir -p "$OUT"

"$PY" "$ROOT/scripts/serve_sparse_wam_calvin.py" \
  --checkpoint "$ROOT/results/calvin_debug_dualview_sparse_500_seed20260829/model_final.pt" \
  --manifest "$ROOT/manifests/calvin_debug_v1.json" --port 12750 \
  --flow-steps 8 --memory-cap-gib 50 >"$OUT/server.log" 2>&1 &
server_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 90); do
  if grep -q '"ready": true' "$OUT/server.log"; then ready=1; break; fi
  sleep 1
done
test "$ready" -eq 1

cd "$CALVIN"
"$CALVIN/.venv/bin/python" controlvla_eval/run_calvin_eval.py \
  --dataset-path "$CALVIN/datasets/calvin_debug_dataset" \
  --num-sequences 1 --sequence-workers 1 --max-steps 5 --use-wrist \
  --host 127.0.0.1 --port 12750 \
  --results-json "$OUT/result.json" --overwrite-results
