from pathlib import Path
import json
import re
import sys


root = Path("/root/blockdata/SparseRoute-WAM-Paper/results")
task_name = sys.argv[1] if len(sys.argv) > 1 else "plug_charger_in_power_supply"
name_hint = sys.argv[2] if len(sys.argv) > 2 else "plug"
for phase in sorted(path for path in root.iterdir() if name_hint in path.name.lower()):
    rows = []
    for result_file in phase.rglob(f"{task_name}.json"):
        match = re.search(r"seed(\d+)", str(result_file))
        if match is None:
            continue
        try:
            result = json.loads(result_file.read_text())
        except Exception:
            continue
        rollout = (result.get("rollouts") or [{}])[0]
        success = bool(rollout.get("success", False))
        steps = rollout.get("steps", "?")
        rows.append((int(match.group(1)), success, steps))
    if rows:
        rows.sort()
        successes = [seed for seed, success, _ in rows if success]
        failures = [seed for seed, success, _ in rows if not success]
        print(
            f"{phase.name}: {len(successes)}/{len(rows)} "
            f"S={successes} F={failures}"
        )
