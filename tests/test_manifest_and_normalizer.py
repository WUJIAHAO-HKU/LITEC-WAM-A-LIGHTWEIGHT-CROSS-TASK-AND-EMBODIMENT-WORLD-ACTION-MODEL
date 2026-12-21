import json
import os
import unittest
from pathlib import Path

import numpy as np

from sparseroute_wam.data import ActionNormalizer, LiberoHDF5Dataset


class ManifestAndNormalizerTest(unittest.TestCase):
    def test_round_trip_and_split_isolation(self) -> None:
        value = os.environ.get("LIBERO_MANIFEST")
        if not value:
            self.skipTest("set LIBERO_MANIFEST")
        path = Path(value)
        payload = json.loads(path.read_text(encoding="utf-8"))
        identities: dict[tuple[str, str], str] = {}
        for row in payload["demos"]:
            identity = (row["relative_path"], row["demo_name"])
            self.assertNotIn(identity, identities)
            identities[identity] = row["split"]
        stats = payload["action_stats"]["train"]
        normalizer = ActionNormalizer.from_dict(stats)
        raw = np.array([[0.1, -0.2, 0.3, 0.01, -0.02, 0.03, -1.0]], dtype=np.float32)
        restored = normalizer.denormalize(normalizer.normalize(raw))
        np.testing.assert_allclose(raw, restored, rtol=1e-6, atol=1e-6)
        self.assertEqual(float(normalizer.normalize(raw)[0, 6]), -1.0)
        train = LiberoHDF5Dataset.from_manifest(path, split="train", max_windows=4)
        val = LiberoHDF5Dataset.from_manifest(path, split="val", max_windows=4)
        self.assertEqual(len(train), 4)
        self.assertEqual(len(val), 4)
        self.assertIn("future_actions_raw", train[0])
        self.assertFalse(np.allclose(train[0]["future_actions"], train[0]["future_actions_raw"]))


if __name__ == "__main__":
    unittest.main()
