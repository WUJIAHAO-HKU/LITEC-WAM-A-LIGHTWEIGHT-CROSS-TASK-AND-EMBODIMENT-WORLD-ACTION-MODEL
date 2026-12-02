#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
while ! test -s "$ROOT/results/phase9_four_suite_closedloop_summary.json"; do sleep 60; done
"$ROOT/scripts/run_phase9_baseline_wave.sh"
"$ROOT/scripts/run_phase9_baseline_closedloop.sh"
"$ROOT/scripts/aggregate_phase9_comparison.py"
