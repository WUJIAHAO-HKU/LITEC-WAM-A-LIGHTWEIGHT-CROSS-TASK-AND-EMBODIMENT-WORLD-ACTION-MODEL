#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
CALVIN=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/calvin
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
DATASET="$CALVIN/datasets/task_D_D"
MANIFEST="$ROOT/manifests/calvin_task_D_D_v1.json"
RESULTS="$ROOT/results"
export PYTHONPATH="$ROOT/src"
export WAM_CALVIN_BRIDGE_DIR="$CALVIN/controlvla_eval"

exec 9>"$RESULTS/calvin_formal_experiments.lock"
if ! flock -n 9; then
  echo "CALVIN formal experiment pipeline already running"
  exit 0
fi

while ! test -s "$DATASET/training/.hydra/merged_config.yaml" || \
      ! test -s "$DATASET/validation/.hydra/merged_config.yaml" || \
      ! test -s "$DATASET/training/lang_annotations/auto_lang_ann.npy"; do
  sleep 60
done

if ! test -s "$MANIFEST"; then
  "$PY" "$ROOT/scripts/build_calvin_manifest.py" \
    --dataset-root "$DATASET" --output "$MANIFEST"
fi

train_one() {
  local kind="$1" experts="$2" top_k="$3" router="$4" weighting="$5"
  local out="$RESULTS/calvin_formal_${kind}_100k_windows_seed20260829"
  mkdir -p "$out"
  if ! test -s "$out/result.json" || ! test -s "$out/model_final.pt"; then
    "$PY" "$ROOT/scripts/train_libero_short.py" --dataset-kind calvin \
      --manifest "$MANIFEST" --output-dir "$out" --steps 12500 --batch-size 8 \
      --workers 8 --calvin-block-size 256 --hidden 992 \
      --experts "$experts" --top-k "$top_k" --capacity-factor 3 \
      --learning-rate 1e-4 --warmup-steps 500 --min-lr-ratio 0.1 \
      --seed 20260829 --memory-cap-gib 50 \
      --router-supervision-weight "$router" --phase-class-weighting "$weighting" \
      --language-mode tokens --use-wrist --mode joint >"$out/train.log" 2>&1
  fi
  if ! test -s "$out/openloop_test512.json"; then
    "$PY" "$ROOT/scripts/evaluate_libero_open_loop.py" --dataset-kind calvin \
      --manifest "$MANIFEST" --checkpoint "$out/model_final.pt" \
      --output "$out/openloop_test512.json" --split test --max-windows 512 \
      --batch-size 8 --flow-steps 8 --seed 20260830 --memory-cap-gib 50
  fi
}

train_one sparse 8 2 0.02 inverse_sqrt & sparse_train=$!
train_one dense 1 1 0.0 none & dense_train=$!
wait "$sparse_train"
wait "$dense_train"

evaluate_one() {
  local kind="$1" port="$2"
  local train_out="$RESULTS/calvin_formal_${kind}_100k_windows_seed20260829"
  local eval_out="$RESULTS/calvin_formal_${kind}_lh_mtlc_1000_seed20260829"
  local -a persistence=(--overwrite-results)
  mkdir -p "$eval_out"
  if "$PY" - "$eval_out/result.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
raise SystemExit(0 if p.is_file() and json.loads(p.read_text()).get("status") == "complete" else 1)
PY
  then
    echo "skip completed CALVIN evaluation $kind"
    return 0
  fi
  if test -s "$eval_out/result.json"; then
    persistence=(--resume)
  fi
  "$PY" "$ROOT/scripts/serve_sparse_wam_calvin.py" \
    --checkpoint "$train_out/model_final.pt" --manifest "$MANIFEST" \
    --port "$port" --flow-steps 8 --memory-cap-gib 50 >"$eval_out/server.log" 2>&1 &
  local server_pid=$!
  cleanup() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  }
  trap cleanup EXIT
  local ready=0
  for _ in $(seq 1 90); do
    if grep -q '"ready": true' "$eval_out/server.log"; then ready=1; break; fi
    sleep 1
  done
  test "$ready" -eq 1
  cd "$CALVIN"
  "$CALVIN/.venv/bin/python" controlvla_eval/run_calvin_eval.py \
    --dataset-path "$DATASET" --num-sequences 1000 --sequence-workers 8 \
    --max-steps 360 --use-wrist --host 127.0.0.1 --port "$port" \
    --results-json "$eval_out/result.json" "${persistence[@]}" \
    >"$eval_out/eval.log" 2>&1
  cleanup
  trap - EXIT
}

evaluate_one sparse 12760 & sparse_eval=$!
evaluate_one dense 12761 & dense_eval=$!
wait "$sparse_eval"
wait "$dense_eval"

echo "CALVIN formal sparse/dense training and LH-MTLC-1000 evaluation complete"
