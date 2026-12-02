import os
import unittest
from pathlib import Path

import torch

from sparseroute_wam.data import LiberoHDF5Dataset
from sparseroute_wam.models import SparseRouteWAM


class LiberoAndModelTest(unittest.TestCase):
    def test_dataset_and_model_smoke(self) -> None:
        value = os.environ.get("LIBERO_TEST_FILE")
        if not value:
            self.skipTest("set LIBERO_TEST_FILE to run the real-data integration test")
        dataset_file = Path(value)
        self.assertTrue(dataset_file.is_file(), f"missing {dataset_file}")
        dataset = LiberoHDF5Dataset([dataset_file], max_windows=2)
        first = dataset[0]
        self.assertEqual(first["context_rgb"].shape, (5, 3, 64, 64))
        self.assertEqual(first["future_rgb"].shape, (8, 3, 64, 64))
        self.assertEqual(first["future_actions"].shape, (8, 7))
        batch = {
            key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else [value]
            for key, value in first.items()
        }
        model = SparseRouteWAM(hidden=64)
        output = model(batch)
        self.assertEqual(output["future_rgb"].shape, (1, 8, 3, 64, 64))
        self.assertEqual(output["event_logits"].shape, (1, 8, 3))
        self.assertTrue(torch.isfinite(output["action_flow_loss"]))


if __name__ == "__main__":
    unittest.main()
