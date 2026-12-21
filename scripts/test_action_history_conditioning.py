from pathlib import Path

import torch

from sparseroute_wam.data import LiberoHDF5Dataset
from sparseroute_wam.models import SparseRouteWAM


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
MANIFEST = ROOT / "manifests/libero_four_suite_v1_phase_language.json"


def main() -> None:
    dataset = LiberoHDF5Dataset.from_manifest(
        MANIFEST,
        split="train",
        max_windows=8,
        initial_window_repeats=1,
        include_wrist=True,
    )
    first = dataset[0]
    assert first["action_history"].shape == (5, 7)
    assert torch.count_nonzero(first["action_history"]) == 0
    later = dataset[min(7, len(dataset) - 1)]
    assert later["action_history"].shape == (5, 7)

    model = SparseRouteWAM(
        hidden=32,
        experts=4,
        top_k=2,
        use_wrist=True,
        language_mode="hash",
        action_route_conditioning=True,
        action_history_conditioning=True,
    )
    batch = {key: value[None] for key, value in first.items() if isinstance(value, torch.Tensor)}
    context = model.encode_context(
        batch["context_rgb"],
        batch["robot_state"],
        batch["language_features"],
        None,
        None,
        batch["context_wrist"],
        batch["action_history"],
    )
    assert context.shape == (1, 32)
    assert torch.isfinite(context).all()
    assert model.parameter_counts()["total"] > 0
    print({"passed": True, "checks": 7, "windows": len(dataset)})


if __name__ == "__main__":
    main()
