from pathlib import Path

import numpy as np
import torch

from serve_sparse_wam_libero import WAMPolicy


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CHECKPOINT = ROOT / "results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt"
MANIFEST = ROOT / "manifests/libero_four_suite_v1_phase_language.json"


def observation():
    images = {
        "focus": np.zeros((64, 64, 3), dtype=np.uint8),
        "wrist": np.zeros((64, 64, 3), dtype=np.uint8),
    }
    payload = {
        "gripper_qpos": np.zeros(2, dtype=np.float32),
        "ee_pose": np.zeros(7, dtype=np.float32),
    }
    return payload, images


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = WAMPolicy(CHECKPOINT, MANIFEST, device, 8, "flow", None, 4)
    explicit = WAMPolicy(CHECKPOINT, MANIFEST, device, 8, "flow", None, 4, 1, 1)
    base.reset("pick up the object", 123)
    first = base.act(*observation())
    explicit.reset("pick up the object", 123)
    second = explicit.act(*observation())
    np.testing.assert_array_equal(first["action"], second["action"])
    assert first["diagnostics"]["sampled_new_chunk"] is True

    del base, explicit
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    committed = WAMPolicy(CHECKPOINT, MANIFEST, device, 8, "flow", None, 4, 2, 1)
    committed.reset("pick up the object", 456)
    diagnostics = [committed.act(*observation())["diagnostics"] for _ in range(3)]
    assert [row["sampled_new_chunk"] for row in diagnostics] == [True, False, True]
    assert [row["cached_actions_remaining"] for row in diagnostics] == [1, 0, 1]
    assert all(row["minimum_open_guard_applied"] for row in diagnostics)
    committed.reset("pick up the object", 456)
    assert not committed.cached_actions

    averaged = WAMPolicy(CHECKPOINT, MANIFEST, device, 8, "flow", None, 4, 1, 3)
    averaged.reset("pick up the object", 789)
    row = averaged.act(*observation())
    assert row["diagnostics"]["action_samples"] == 3
    assert row["diagnostics"]["sampled_new_chunk"] is True
    median = WAMPolicy(CHECKPOINT, MANIFEST, device, 8, "flow", None, 4, 1, 3, "median")
    median.reset("pick up the object", 789)
    median_row = median.act(*observation())
    assert median_row["diagnostics"]["action_aggregation"] == "median"
    assert np.isfinite(median_row["action"]).all()

    del committed, averaged, median
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    single = WAMPolicy(CHECKPOINT, MANIFEST, device, 8, "flow", None, 4)
    ensemble = WAMPolicy(
        CHECKPOINT,
        MANIFEST,
        device,
        8,
        "flow",
        None,
        4,
        ensemble_checkpoint=CHECKPOINT,
        ensemble_secondary_weight=0.0,
    )
    single.reset("pick up the object", 999)
    single_row = single.act(*observation())
    ensemble.reset("pick up the object", 999)
    ensemble_row = ensemble.act(*observation())
    np.testing.assert_array_equal(single_row["action"], ensemble_row["action"])
    assert ensemble_row["diagnostics"]["ensemble_models"] == 2
    assert ensemble_row["diagnostics"]["ensemble_secondary_weight"] == 0.0
    print({"passed": True, "device": str(device), "checks": 14})


if __name__ == "__main__":
    main()
