#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/blockdata/SparseRoute-WAM-Paper

count_openloop() {
  find "$ROOT/results" -maxdepth 2 \
    -path '*phase9_four_suite_action_route_w0p0*_h776_seed*/openloop_test512.json' \
    -type f | wc -l
}

while [[ "$(count_openloop)" -lt 4 ]]; do sleep 30; done
"$ROOT/scripts/run_phase9_action_route_wave2.sh"
test "$(count_openloop)" -eq 8
"$ROOT/scripts/run_phase9_four_suite_closedloop.sh"
"$ROOT/scripts/aggregate_phase9_four_suite_closedloop.py"
