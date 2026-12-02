#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
TRAIN=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
EVAL="$ROOT/envs/libero/bin/python"; MANIFEST="$ROOT/manifests/libero_four_suite_v1_phase_language.json"; BASE="$ROOT/results/phase18_dagger_contact_spatial"
export PYTHONPATH="$ROOT/src" LIBERO_CONFIG_PATH="$ROOT/config/libero" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval
run_one(){ local n=$1 p=$2 o="$BASE/$1"; rm -rf "$o";mkdir -p "$o"; "$TRAIN" "$ROOT/scripts/serve_sparse_wam_libero.py" --checkpoint "$ROOT/results/phase18_dagger_contact_finetune/$n/model_final.pt" --manifest "$MANIFEST" --gripper-inference-mode flow --minimum-open-calls 4 --port "$p" --memory-cap-gib 12 --flow-steps 12 --action-commit-steps 1 --action-samples 3 >"$o/server.log" 2>&1 & local s=$!; trap 'kill '"$s"' 2>/dev/null || true' RETURN; for _ in $(seq 1 120);do grep -q 'ready.*true' "$o/server.log"&&break;sleep 1;done; "$EVAL" "$ROOT/scripts/run_wam_libero_eval.py" --suites libero_spatial --num-trials 1 --initial-state-indices 0 --max-steps 300 --img-size 64 --use-wrist --host 127.0.0.1 --port "$p" --policy-request-timeout 60 --video-limit 0 --no-trace --results-json "$o/result.json"; }
mkdir -p "$BASE";run_one output20_lr3e5 14407 & a=$!;run_one output50_lr1e5 14408 & b=$!;wait "$a";wait "$b"
