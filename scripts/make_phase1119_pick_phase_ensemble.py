import copy
import itertools
import json
from pathlib import Path

source = Path("results/phase70o_eiwam_pick_gripper_multidensity_bagging/calibration_262_65.json")
root = Path("results/phase1119_pick_phase_gripper_ensemble")
root.mkdir(parents=True, exist_ok=True)
payload = json.loads(source.read_text(encoding="utf-8"))
members = payload["selected"]["members"]
for values in itertools.product((0.2, 0.8), repeat=3):
    alphas = [0.5, values[0], 0.5, values[1], values[2]]
    candidate = copy.deepcopy(payload)
    candidate["selected"] = {
        "name": "phase1119_" + "_".join(str(value).replace(".", "p") for value in values),
        "type": "phase_conditioned_gripper_mlp_ensemble",
        "phase_weights": [[alpha, 1.0 - alpha] for alpha in alphas],
        "members": members,
        "phase_classifier": None,
    }
    candidate["selection_note"] = (
        "Predeclared 2^3 phase corner sweep on validation; phases 0/2 fixed at baseline."
    )
    name = "_".join(str(value).replace(".", "p") for value in values)
    (root / f"calibration_{name}.json").write_text(
        json.dumps(candidate, indent=2) + "\n", encoding="utf-8"
    )
