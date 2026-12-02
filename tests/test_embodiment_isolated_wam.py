from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from sparseroute_wam.data.robochallenge_arx5 import (
    ARX5_OFFICIAL_CAMERA_MAP,
    ARX5Episode,
    ARX5Normalizer,
    RoboChallengeARX5Dataset,
    action_vector,
    state_vector,
)
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM, SparseRouteWAM


class EmbodimentIsolatedWAMTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.backbone = SparseRouteWAM(
            hidden=64,
            experts=4,
            top_k=2,
            use_wrist=True,
            language_mode="hash",
        )
        self.model = EmbodimentIsolatedSparseRouteWAM(
            self.backbone,
            arx5_tasks=4,
            adapter_rank=4,
            latent_action_dim=8,
        )

    def arx5_batch(self, batch_size: int = 2) -> dict[str, torch.Tensor]:
        return {
            "context_rgb": torch.randn(batch_size, 5, 3, 64, 64),
            "context_wrist": torch.randn(batch_size, 5, 3, 64, 64),
            "context_side": torch.randn(batch_size, 5, 3, 64, 64),
            "future_rgb": torch.randn(batch_size, 8, 3, 64, 64),
            "robot_state": torch.randn(batch_size, 5, 14),
            "future_actions": torch.randn(batch_size, 8, 7),
            "phase_labels": torch.randint(0, 5, (batch_size, 8)),
            "task_index": torch.arange(batch_size) % 4,
        }

    def libero_batch(self, batch_size: int = 2) -> dict[str, torch.Tensor]:
        return {
            "context_rgb": torch.randn(batch_size, 5, 3, 64, 64),
            "context_wrist": torch.randn(batch_size, 5, 3, 64, 64),
            "robot_state": torch.randn(batch_size, 5, 9),
            "future_actions": torch.randn(batch_size, 8, 7),
            "language_features": torch.randn(batch_size, 64),
        }

    def test_native_codec_starts_as_identity(self) -> None:
        actions = torch.randn(2, 8, 7)
        codec = self.model.arx5_action_codec
        self.assertTrue(torch.equal(codec.decode(codec.encode(actions)), actions))

    def test_arx5_loss_and_shapes(self) -> None:
        losses = self.model.arx5_losses(self.arx5_batch())
        self.assertTrue(torch.isfinite(losses["total"]))
        self.assertTrue(torch.isfinite(losses["first_step"]))
        sampled = self.model.sample_arx5_actions(self.arx5_batch(), steps=2)
        self.assertEqual(sampled.shape, (2, 8, 7))
        counts = self.model.parameter_counts()
        self.assertGreater(counts["trainable_arx5"], 0)
        self.assertEqual(
            sum(p.numel() for p in self.model.parameters()), counts["total"]
        )

    def test_cached_visual_path(self) -> None:
        batch = self.arx5_batch()
        self.model.eval()
        with torch.no_grad():
            raw_context = self.model.encode_arx5_context(batch)
            view_features = []
            for key in ("context_rgb", "context_wrist", "context_side"):
                view = batch[key]
                feature = self.model.backbone.visual(
                    view.reshape(-1, *view.shape[2:])
                ).reshape(view.shape[0], view.shape[1], -1)
                view_features.append(feature)
            batch["context_visual"] = torch.stack(view_features, dim=2)
            cached_context = self.model.encode_arx5_context(batch)
        self.assertTrue(torch.allclose(raw_context, cached_context, atol=1e-6, rtol=1e-6))
        batch["future_visual"] = torch.randn(2, 8, 64)
        for key in ("context_rgb", "context_wrist", "context_side", "future_rgb"):
            del batch[key]
        losses = self.model.arx5_losses(batch)
        self.assertTrue(torch.isfinite(losses["total"]))

    def test_arx5_update_cannot_change_libero_path(self) -> None:
        libero = self.libero_batch()
        self.model.eval()
        with torch.no_grad():
            before = self.model.forward_libero(libero)["future_rgb"].clone()
        frozen = {
            name: value.detach().clone()
            for name, value in self.model.backbone.state_dict().items()
        }
        optimizer = torch.optim.AdamW(self.model.trainable_parameters(), lr=1e-3)
        self.model.train()
        loss = self.model.arx5_losses(self.arx5_batch())["total"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.model.backbone.parameters()))
        optimizer.step()
        for name, value in self.model.backbone.state_dict().items():
            self.assertTrue(torch.equal(value, frozen[name]), name)
        self.model.eval()
        with torch.no_grad():
            after = self.model.forward_libero(libero)["future_rgb"]
        self.assertTrue(torch.equal(before, after))

    def test_arx5_state_schema(self) -> None:
        row = {
            "joint_positions": [0.0] * 6,
            "joint_velocities": [0.1] * 6,
            "gripper_width": 0.02,
            "gripper_velocity": -0.01,
        }
        self.assertEqual(state_vector(row).shape, (14,))
        self.assertEqual(action_vector(row).shape, (7,))
        self.assertEqual(
            ARX5_OFFICIAL_CAMERA_MAP,
            {
                "cam_arm": "left_hand",
                "cam_global": "right_hand",
                "cam_side": "high",
            },
        )

    def test_window_limit_is_task_episode_and_time_stratified(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks = ("task_a", "task_b", "task_c", "task_d")
            episodes = []
            for task_index, task in enumerate(tasks):
                for episode_number in range(2):
                    path = root / f"{task}_{episode_number}"
                    path.mkdir()
                    episodes.append(
                        ARX5Episode(
                            task=task,
                            task_index=task_index,
                            path=path,
                            episode_name=path.name,
                            frames=100 + task_index * 20 + episode_number * 5,
                            robot_id=f"robot_{episode_number}",
                        )
                    )
            normalizer = ARX5Normalizer(
                action_mean=(0.0,) * 7,
                action_std=(1.0,) * 7,
                state_mean=(0.0,) * 14,
                state_std=(1.0,) * 14,
            )
            dataset = RoboChallengeARX5Dataset(
                episodes,
                normalizer=normalizer,
                max_windows=24,
            )
            self.assertEqual(len(dataset), 24)
            task_counts = {task: 0 for task in tasks}
            episode_counts = {index: 0 for index in range(len(episodes))}
            for window in dataset.windows:
                task_counts[episodes[window.episode_index].task] += 1
                episode_counts[window.episode_index] += 1
            self.assertEqual(task_counts, {task: 6 for task in tasks})
            self.assertEqual(set(episode_counts.values()), {3})
            self.assertEqual(
                {episodes[window.episode_index].task for window in dataset.windows[:4]},
                set(tasks),
            )
            self.assertGreater(max(window.timestep for window in dataset.windows), 70)

            full_dataset = RoboChallengeARX5Dataset(
                episodes,
                normalizer=normalizer,
            )
            weights = full_dataset.sampling_weights("task-robot-balanced")
            stratum_weight = {}
            for weight, window in zip(weights.tolist(), full_dataset.windows):
                episode = episodes[window.episode_index]
                key = (episode.task, episode.robot_id)
                stratum_weight[key] = stratum_weight.get(key, 0.0) + weight
            totals = list(stratum_weight.values())
            self.assertLess(max(totals) - min(totals), 1e-9)

    def test_feature_cache_is_loaded_without_persistent_memmap_handles(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            episode_path = root / "episode"
            episode_path.mkdir()
            cache_root = root / "cache"
            cache_path = cache_root / "task"
            cache_path.mkdir(parents=True)
            np.save(
                cache_path / "episode.npy",
                np.zeros((50, 3, 64), dtype=np.float16),
            )
            dataset = RoboChallengeARX5Dataset(
                [
                    ARX5Episode(
                        task="task",
                        task_index=0,
                        path=episode_path,
                        episode_name="episode",
                        frames=100,
                        robot_id="robot",
                    )
                ],
                normalizer=ARX5Normalizer(
                    action_mean=(0.0,) * 7,
                    action_std=(1.0,) * 7,
                    state_mean=(0.0,) * 14,
                    state_std=(1.0,) * 14,
                ),
                feature_cache_root=cache_root,
            )
            value = dataset._features(0)
            self.assertIs(type(value), np.ndarray)
            self.assertNotIsInstance(value, np.memmap)


if __name__ == "__main__":
    unittest.main()
