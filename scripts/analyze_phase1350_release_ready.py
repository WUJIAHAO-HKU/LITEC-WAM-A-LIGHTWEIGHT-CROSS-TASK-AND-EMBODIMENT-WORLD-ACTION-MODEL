#!/usr/bin/env python3
"""Report final release-gate probabilities by train-only temporal offset."""

from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))
import train_phase1348_rlbench_plug_release_ready as release_ready  # noqa: E402


DATA_ROOT = Path(
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1301_rlbench_plug_prong_alignment_train"
)


def main() -> None:
    for phase, window in ((1350, 0), (1351, 1)):
        loaded = release_ready.load_data(DATA_ROOT, window)
        front, wrist, state, motion, geometry, detected = loaded[:6]
        episode, distance = loaded[6], loaded[7]
        data = (front, wrist, state, motion, geometry, detected)
        checkpoint = torch.load(
            Path("/root/blockdata1/eiwam_rlbench_results")
            / f"phase{phase}_plug_release_ready_w{window}_gpu"
            / "plug_contact_servo.pt",
            map_location="cuda",
        )
        model = release_ready.PlugContactServo().cuda().eval()
        model.load_state_dict(checkpoint["state_dict"])
        logits = release_ready.predict(
            model, data, np.arange(len(episode))
        )[2]
        probability = (
            1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        ).min(axis=1)
        print(f"phase={phase} window={window}")
        for offset in range(9):
            selected = distance == offset
            values = probability[selected]
            print(
                f"offset={offset} n={int(selected.sum())} "
                f"mean={float(values.mean()):.6f} "
                f"min={float(values.min()):.6f} "
                f"max={float(values.max()):.6f} "
                f"above_099={int((values >= 0.99).sum())}"
            )


if __name__ == "__main__":
    main()
