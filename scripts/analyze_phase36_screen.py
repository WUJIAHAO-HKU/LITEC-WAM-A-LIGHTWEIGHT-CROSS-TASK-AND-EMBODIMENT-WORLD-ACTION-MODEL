#!/usr/bin/env python3
"""Select Phase36 candidates from a strictly paired five-state screen."""

import argparse
import json
from pathlib import Path


CURRENT = {
    "spatial4": "results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt",
    "spatial7": "results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt",
}


def load(path: Path, task_id: int):
    document = json.loads(path.read_text(encoding="utf-8"))
    tasks = document["libero_spatial"]["tasks"]
    task = next(row for row in tasks if int(row["task_id"]) == task_id)
    rows = {
        int(row["initial_state_index"]): bool(row["success"])
        for row in task["rollouts"]
    }
    if sorted(rows) != list(range(27, 32)):
        raise RuntimeError(f"unexpected state set in {path}: {sorted(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/phase36_screen_states27_31")
    args = parser.parse_args()
    root = Path(args.root)
    result = {"schema_version": "phase36-screen-selection-v1", "states": list(range(27, 32)), "tasks": {}}

    for name, task_id in (("spatial4", 4), ("spatial7", 7)):
        labels = [f"{name}_current", f"{name}_full", f"{name}_flow"]
        rows = {label: load(root / label / "result.json", task_id) for label in labels}
        reference_states = set(rows[labels[0]])
        if any(set(value) != reference_states for value in rows.values()):
            raise RuntimeError(f"paired state mismatch for {name}")
        successes = {label: sum(value.values()) for label, value in rows.items()}
        current = labels[0]
        challengers = labels[1:]
        best = max(challengers, key=lambda label: (successes[label], label.endswith("_full")))
        selected = best if successes[best] > successes[current] else current
        selected_checkpoint = (
            CURRENT[name]
            if selected == current
            else f"results/phase36_focused_recovery/{name}_{selected.rsplit('_', 1)[1]}_s800/model_final.pt"
        )
        result["tasks"][name] = {
            "task_id": task_id,
            "successes": successes,
            "selected_label": selected,
            "selected_checkpoint": selected_checkpoint,
            "advances_new_candidate": selected != current,
            "paired_rows": {
                str(state): {label: rows[label][state] for label in labels}
                for state in sorted(reference_states)
            },
        }

    output = root / "selection.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
