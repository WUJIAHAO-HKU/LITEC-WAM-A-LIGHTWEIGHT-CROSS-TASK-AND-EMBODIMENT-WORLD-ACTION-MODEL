#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
RESULTS="$ROOT/results"
CALVIN_DATA=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/calvin/datasets

exec 9>"$RESULTS/calvin_formal_download.lock"
if ! flock -n 9; then
  echo "CALVIN formal stream extractor already running"
  exit 0
fi

while ! test -s "$RESULTS/phase5_multiseed_closedloop_summary.json"; do
  if ! kill -0 46230 2>/dev/null && ! test -s "$RESULTS/phase5_multiseed_closedloop_summary.json"; then
    echo "Phase5 posttrain pipeline exited before its closed-loop summary" >&2
    exit 1
  fi
  sleep 30
done

"$PY" "$ROOT/scripts/stream_extract_calvin_official.py" \
  --split D --destination "$CALVIN_DATA" --block-mib 8 --transport sequential \
  --safety-margin-gib 20

echo "CALVIN D-to-D formal dataset ready"
