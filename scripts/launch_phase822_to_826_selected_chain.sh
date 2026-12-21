#!/usr/bin/env bash
set -euo pipefail

PAPER=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
PHASE815="$PAPER/results/phase815_rlbench_strict_composite_v23_closemicrowave_top5/summary.json"
PHASE817="$PAPER/results/phase817_rlbench_plug_seed72_low_contention_replay/summary.json"
PUT_DECISION="$PAPER/results/phase824_rlbench_put_geometry_knn_selection/decision.json"
PLUG_DECISION="$PAPER/results/phase821_rlbench_plug_margin_selection/decision.json"
PUT_PHASE803_DECISION="$PAPER/results/phase803_rlbench_put_statebank/decision.json"
CHAIN="$PAPER/results/phase826_rlbench_selected_chain"

mkdir -p "$CHAIN"
exec 9>"$CHAIN/chain.lock"
if ! flock -n 9; then
  exit 0
fi
cd "$PAPER"

# The single-episode contact replay is deliberately allowed to finish first.
while [[ ! -f "$PHASE815" ]]; do sleep 20; done
while [[ ! -f "$PHASE817" ]]; do sleep 20; done

# Each task-local candidate is paired with its unmodified baseline on the same
# selection seeds and runs serially to remove simulator-contention confounds.
bash scripts/launch_phase822_823_put_selection_pair.sh
set +e
$PY scripts/select_phase823_rlbench_put_geometry_knn.py
put_status=$?
set -e

bash scripts/launch_phase819_820_plug_selection_pair.sh
set +e
$PY scripts/select_phase820_rlbench_plug_margin.py
plug_status=$?
set -e

if [[ ! -f "$PUT_DECISION" || ! -f "$PLUG_DECISION" ]]; then
  echo "selection decision missing" >&2
  exit 2
fi

if [[ -f "$PUT_PHASE803_DECISION" ]]; then
  bash scripts/launch_phase825_rlbench_strict_composite_v24_selected.sh
  set +e
  $PY scripts/select_phase815_rlbench_close_microwave_top5.py \
    --candidate results/phase825_rlbench_strict_composite_v24_selected \
    --out results/phase826_rlbench_selected_full_decision/decision.json
  gate_status=$?
  set -e
else
  # If neither task-local route wins paired selection, spend the full rollout
  # budget only on an identical-policy low-contention replication.
  bash scripts/launch_phase818_rlbench_strict_composite_v23_low_contention.sh
  set +e
  $PY scripts/select_phase815_rlbench_close_microwave_top5.py \
    --candidate results/phase818_rlbench_strict_composite_v23_low_contention \
    --out results/phase826_rlbench_selected_full_decision/decision.json
  gate_status=$?
  set -e
fi

printf '%s\n' \
  "put_selection_exit=$put_status" \
  "plug_selection_exit=$plug_status" \
  "full_gate_exit=$gate_status" > "$CHAIN/status.txt"
exit "$gate_status"
