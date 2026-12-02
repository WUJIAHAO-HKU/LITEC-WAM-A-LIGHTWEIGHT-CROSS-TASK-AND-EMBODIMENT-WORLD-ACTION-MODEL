#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
RESULT=/root/blockdata1/eiwam_rlbench_results
BASE_CHECKPOINT=$RESULT/phase1313_plug_contact_acquisition/plug_contact_servo.pt
TRAIN_OUT=$RESULT/phase1315_plug_contact_acquisition_near_weighted
EVAL_OUT=$RESULT/phase1316_plug_contact_acquisition_near_weighted_selection
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt

while [[ ! -s "$BASE_CHECKPOINT" ]]; do
  sleep 15
done

cd "$ROOT"
mkdir -p "$TRAIN_OUT"
"$PY" -u scripts/train_phase1313_rlbench_plug_contact_acquisition.py \
  --data-root "$RESULT/phase1301_rlbench_plug_prong_alignment_train" \
  --out "$TRAIN_OUT" \
  --steps 1800 \
  --near-contact-weight 4.0 \
  >"$TRAIN_OUT/train.log" 2>&1

env \
  PHASE1304_CONTACT_VARIANT=success_only \
  PHASE1304_CONTACT_CHECKPOINT="$TRAIN_OUT/plug_contact_servo.pt" \
  PHASE1304_MAX_STEP_M=0.006 \
  PHASE1304_MAX_TOTAL_M=0.012 \
  PHASE1304_CONTACT_THRESHOLD=0.55 \
  PHASE1304_MAX_STEPS=16 \
  PHASE1304_GEOMETRY_WEIGHT=0.0 \
  PHASE1304_CONTACT_CONFIRM_STEPS=2 \
  PHASE1304_GEOMETRY_TARGET_M=-0.008510544,0.002764509,-0.004722341 \
  PHASE1304_RELEASE_PROTOTYPE_MAX_ERROR_M=0.007 \
  "$PY" -u scripts/run_phase1304_rlbench_plug_contact_servo_selection.py \
    --adapter "$ADAPTER" \
    --out "$EVAL_OUT" \
    --parallel 1 \
    --port-base 37200 \
    --display-base 72 \
    >"$RESULT/phase1316_plug_contact_acquisition_near_weighted_selection.log" 2>&1

"$PY" - "$EVAL_OUT/summary.json" "$RESULT/phase1316_plug_contact_acquisition_near_weighted_decision.json" <<'PY'
import json
import sys
from pathlib import Path

summary_path, decision_path = map(Path, sys.argv[1:])
summary = json.loads(summary_path.read_text())
successful = []
for path in sorted((summary_path.parent / "closed_loop_gate").glob("*/plug_charger_in_power_supply.json")):
    row = json.loads(path.read_text())
    if float(row["overall_mean_success_rate"]) > 0.5:
        successful.append(int(row["seed_base"]))
baseline = {730065, 730066}
decision = {
    "schema": "sparseroute-wam.rlbench-phase1316-near-weighted-decision.v1",
    "candidate_successes": int(summary["successes"]),
    "candidate_trials": int(summary["trials"]),
    "candidate_errors": int(summary["errors"]),
    "successful_seeds": successful,
    "preserved_baseline_successes": sorted(baseline.intersection(successful)),
    "new_success_seeds": sorted(set(successful) - baseline),
    "accepted_for_gate": int(summary["successes"]) > 2 and baseline.issubset(successful),
    "official_validation_used": False,
    "sealed_test_used": False,
}
decision_path.write_text(json.dumps(decision, indent=2) + "\n")
print(json.dumps(decision, indent=2))
PY
