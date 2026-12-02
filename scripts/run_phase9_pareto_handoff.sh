#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper
while ! test -s "$ROOT/results/phase9_four_suite_controlled_comparison.json"; do sleep 60; done
"$ROOT/scripts/aggregate_phase9_pareto.py"
