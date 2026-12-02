import json
from pathlib import Path


root = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase477_rlbench_put_two_point_registration_diagnostic3/trainheldout"
)
for path in sorted(root.glob("*/*.json")):
    row = json.loads(path.read_text())["rollouts"][0]
    print(path.parent.name, "success", row.get("success"), "steps", row.get("steps"))
    diagnostics = row.get("privileged_put_diagnostics", [])
    releases = [item for item in diagnostics if float(item.get("gripper_open", 0)) >= 0.5]
    carried = [item for item in diagnostics if item.get("grasped")]
    for label, items in (("last_carried", carried), ("last_release", releases)):
        if not items:
            continue
        item = items[-1]
        print(
            " ", label,
            "step", item.get("step"),
            "reward", item.get("reward"),
            "umbrella_relative_sensor", item.get("umbrella_relative_sensor"),
        )
