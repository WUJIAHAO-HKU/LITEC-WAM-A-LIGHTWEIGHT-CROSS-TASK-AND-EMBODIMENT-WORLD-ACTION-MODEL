import copy
import json
from pathlib import Path

source = Path("results/phase70o_eiwam_pick_gripper_multidensity_bagging/calibration_262_65.json")
root = Path("results/phase1118_pick_gripper_weight_sweep")
root.mkdir(parents=True, exist_ok=True)
payload = json.loads(source.read_text(encoding="utf-8"))
for index in range(11):
    alpha = index / 10.0
    candidate = copy.deepcopy(payload)
    candidate["selected"]["name"] = f"phase1118_member0_{alpha:.1f}"
    candidate["selected"]["weights"] = [alpha, 1.0 - alpha]
    candidate["selection_note"] = "Predeclared two-member convex sweep; val selects, test remains untouched."
    (root / f"calibration_alpha_{index:02d}.json").write_text(
        json.dumps(candidate, indent=2) + "\n", encoding="utf-8"
    )
