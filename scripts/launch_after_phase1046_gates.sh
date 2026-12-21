#!/usr/bin/env bash
set -u

cd /root/blockdata/SparseRoute-WAM-Paper
phase1046_pid=34457

while kill -0 "$phase1046_pid" 2>/dev/null; do
  if ! tr '\0' ' ' < "/proc/$phase1046_pid/cmdline" | grep -q 'run_phase1046_rlbench_strict_mixed_fixed_v31.py'; then
    break
  fi
  sleep 10
done

bash scripts/launch_phase1047.sh \
  > results/phase1047_launcher.log 2>&1
phase1047_rc=$?

bash scripts/launch_phase1048.sh \
  > results/phase1048_launcher.log 2>&1
phase1048_rc=$?

printf 'phase1047_rc=%s phase1048_rc=%s\n' "$phase1047_rc" "$phase1048_rc"
