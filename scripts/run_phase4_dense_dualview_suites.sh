#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
CHECKPOINT="$ROOT/results/phase4_formal_dualview_dense_100k_windows_seed20260829/model_final.pt"

"$ROOT/scripts/run_phase3_suite_pilot.sh" "$CHECKPOINT" \
  phase4_formal_dualview_dense_spatial_n3_pilot 12741 \
  dense-token-dualview-100k libero_spatial true &
spatial_pid=$!

"$ROOT/scripts/run_phase3_suite_pilot.sh" "$CHECKPOINT" \
  phase4_formal_dualview_dense_object_n3_pilot 12742 \
  dense-token-dualview-100k libero_object true &
object_pid=$!

set +e
wait "$spatial_pid"
spatial_rc=$?
wait "$object_pid"
object_rc=$?
set -e
echo "SUITE_RC $spatial_rc $object_rc"
test "$spatial_rc" -eq 0
test "$object_rc" -eq 0
