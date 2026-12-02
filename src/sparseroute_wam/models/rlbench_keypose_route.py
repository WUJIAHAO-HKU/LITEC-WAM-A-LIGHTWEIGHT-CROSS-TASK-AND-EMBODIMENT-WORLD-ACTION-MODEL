"""Train-only macro-keypose recovery route for the frozen RLBench EI-WAM."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def build_point_route_features(
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    front_points: np.ndarray,
    wrist_points: np.ndarray,
    ee_xyz: np.ndarray,
    grid_size: int = 16,
) -> np.ndarray:
    """Build aligned EE-relative XYZ+RGB+camera features for PointRoute."""
    arrays = []
    for camera_index, (rgb, points) in enumerate((
        (front_rgb, front_points), (wrist_rgb, wrist_points),
    )):
        rgb = np.asarray(rgb, dtype=np.uint8)
        points = np.asarray(points, dtype=np.float32)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or points.shape != rgb.shape:
            raise ValueError("PointRoute RGB and point cloud must be aligned HxWx3 arrays")
        rows = np.linspace(0, rgb.shape[0] - 1, int(grid_size)).round().astype(int)
        cols = np.linspace(0, rgb.shape[1] - 1, int(grid_size)).round().astype(int)
        sampled_rgb = rgb[np.ix_(rows, cols)].reshape(-1, 3).astype(np.float32)
        sampled_points = points[np.ix_(rows, cols)].reshape(-1, 3)
        # A simulator depth ray can occasionally become NaN/Inf after an IK
        # collision.  Treat only that ray as missing (zero EE-relative XYZ)
        # instead of poisoning every token and the complete policy action.
        origin = np.asarray(ee_xyz, np.float32).reshape(1, 3)
        valid = np.all(np.isfinite(sampled_points), axis=1, keepdims=True)
        sampled_points = np.where(valid, sampled_points, origin)
        relative = np.clip(
            (sampled_points - origin) / 0.5,
            -4.0, 4.0,
        )
        colour = sampled_rgb / 127.5 - 1.0
        camera = np.zeros((len(relative), 2), dtype=np.float32)
        camera[:, camera_index] = 1.0
        feature = np.concatenate((relative, colour, camera), axis=1)
        if not np.all(np.isfinite(feature)):
            raise ValueError("PointRoute point features contain NaN/Inf")
        arrays.append(feature.astype(np.float32))
    return np.concatenate(arrays, axis=0)


def split_macro_action(action: np.ndarray, horizon: int) -> np.ndarray:
    """Turn one lookahead displacement into safe incremental commands.

    The learned target is a single macro displacement, not ``horizon``
    independent full displacements.  Translation and axis-angle rotation are
    therefore divided across the execution horizon while the gripper command
    is held constant.
    """
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (7,):
        raise ValueError("macro action must have shape (7,)")
    if horizon < 1:
        raise ValueError("macro execution horizon must be positive")
    if not np.all(np.isfinite(action)):
        raise ValueError("macro action contains NaN/Inf")
    chunk = np.repeat(action[None], int(horizon), axis=0)
    chunk[:, :6] /= float(horizon)
    return chunk


class RLBenchKeyposeRoute(nn.Module):
    """A shared low-rank projection with task-isolated output rows.

    The route consumes the frozen EI-WAM context and emits six normalized
    macro-pose coordinates plus a gripper logit.  Only the selected task row
    participates in a forward pass, preserving embodiment/task isolation.
    """

    def __init__(self, hidden: int, tasks: int, rank: int = 32) -> None:
        super().__init__()
        if min(hidden, tasks, rank) < 1:
            raise ValueError("hidden, tasks, and rank must be positive")
        self.hidden = int(hidden)
        self.tasks = int(tasks)
        self.rank = int(rank)
        self.down = nn.Sequential(
            nn.Linear(hidden, rank, bias=False),
            nn.LayerNorm(rank),
            nn.SiLU(),
        )
        self.task_up = nn.Parameter(torch.zeros(tasks, rank, 7))
        self.task_bias = nn.Parameter(torch.zeros(tasks, 7))

    def forward(self, context: torch.Tensor, task_index: torch.Tensor) -> torch.Tensor:
        if context.ndim != 2 or context.shape[1] != self.hidden:
            raise ValueError("keypose context must have shape BxH")
        task_index = task_index.long().reshape(-1)
        if task_index.shape[0] != context.shape[0]:
            raise ValueError("keypose task-index batch mismatch")
        if torch.any(task_index < 0) or torch.any(task_index >= self.tasks):
            raise ValueError("keypose task index is outside the route vocabulary")
        latent = self.down(context)
        return (
            torch.einsum("br,brd->bd", latent, self.task_up[task_index])
            + self.task_bias[task_index]
        )

    def selected_parameter_count(self) -> int:
        shared = sum(parameter.numel() for parameter in self.down.parameters())
        per_task = self.rank * 7 + 7
        return shared + per_task


class RLBenchSpatialKeyposeRoute(nn.Module):
    """Coordinate-preserving true-keypose route over cached RGB grids.

    Unlike :class:`RLBenchKeyposeRoute`, this head does not consume the single
    pooled EI-WAM context vector.  It retains every cell from both cameras and
    all context frames, then fuses that spatial signal with proprioception and
    a task embedding before applying task-isolated output rows.
    """

    def __init__(
        self,
        context_frames: int,
        grid_size: int,
        state_dim: int,
        tasks: int,
        rank: int = 128,
    ) -> None:
        super().__init__()
        if min(context_frames, grid_size, state_dim, tasks, rank) < 1:
            raise ValueError("all spatial keypose dimensions must be positive")
        self.context_frames = int(context_frames)
        self.grid_size = int(grid_size)
        self.state_dim = int(state_dim)
        self.tasks = int(tasks)
        self.rank = int(rank)
        spatial_dim = self.context_frames * 2 * 3 * self.grid_size * self.grid_size
        condition_rank = max(16, self.rank // 2)
        self.spatial_down = nn.Sequential(
            nn.LayerNorm(spatial_dim),
            nn.Linear(spatial_dim, self.rank, bias=False),
            nn.SiLU(),
        )
        self.state_down = nn.Sequential(
            nn.LayerNorm(self.context_frames * self.state_dim),
            nn.Linear(self.context_frames * self.state_dim, condition_rank),
            nn.SiLU(),
        )
        self.task_embedding = nn.Embedding(self.tasks, condition_rank)
        self.fuse = nn.Sequential(
            nn.Linear(self.rank + 2 * condition_rank, self.rank),
            nn.LayerNorm(self.rank),
            nn.SiLU(),
        )
        self.task_up = nn.Parameter(torch.zeros(self.tasks, self.rank, 7))
        self.task_bias = nn.Parameter(torch.zeros(self.tasks, 7))

    def forward(
        self,
        spatial: torch.Tensor,
        state: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        expected_spatial = (
            spatial.shape[0], self.context_frames, 2, 3,
            self.grid_size, self.grid_size,
        )
        if tuple(spatial.shape) != expected_spatial:
            raise ValueError(
                f"spatial keypose grid shape {tuple(spatial.shape)} != {expected_spatial}"
            )
        expected_state = (spatial.shape[0], self.context_frames, self.state_dim)
        if tuple(state.shape) != expected_state:
            raise ValueError(
                f"spatial keypose state shape {tuple(state.shape)} != {expected_state}"
            )
        task_index = task_index.long().reshape(-1)
        if task_index.shape[0] != spatial.shape[0]:
            raise ValueError("spatial keypose task-index batch mismatch")
        if torch.any(task_index < 0) or torch.any(task_index >= self.tasks):
            raise ValueError("spatial keypose task index is outside the route vocabulary")
        latent = self.fuse(torch.cat((
            self.spatial_down(spatial.flatten(1)),
            self.state_down(state.flatten(1)),
            self.task_embedding(task_index),
        ), dim=-1))
        return (
            torch.einsum("br,brd->bd", latent, self.task_up[task_index])
            + self.task_bias[task_index]
        )

    def selected_parameter_count(self) -> int:
        shared_modules = (self.spatial_down, self.state_down, self.fuse)
        shared = sum(
            parameter.numel()
            for module in shared_modules
            for parameter in module.parameters()
        )
        shared += self.task_embedding.embedding_dim
        return shared + self.rank * 7 + 7


class RLBenchPointRoute(nn.Module):
    """Small task-isolated action route over metric two-camera point sets.

    Each point carries EE-relative world XYZ, RGB, and a two-way camera tag.
    Task-conditioned soft attention extracts several affordance landmarks; a
    compact fusion head then predicts a short macro action.  The shared WAM is
    kept frozen and this route is activated only for its enabled task row.
    """

    def __init__(
        self,
        state_dim: int,
        tasks: int,
        rank: int = 256,
        point_width: int = 64,
        queries: int = 8,
        gripper_steps: int = 1,
        contact_anchor: bool = False,
        completion_anchor: bool = False,
        world_context_dim: int = 0,
    ) -> None:
        super().__init__()
        if min(state_dim, tasks, rank, point_width, queries, gripper_steps) < 1:
            raise ValueError("all PointRoute dimensions must be positive")
        self.state_dim = int(state_dim)
        self.tasks = int(tasks)
        self.rank = int(rank)
        self.point_width = int(point_width)
        self.queries = int(queries)
        self.gripper_steps = int(gripper_steps)
        self.contact_anchor = bool(contact_anchor)
        self.completion_anchor = bool(completion_anchor)
        self.world_context_dim = int(world_context_dim)
        if self.world_context_dim < 0:
            raise ValueError("world context dimension must be nonnegative")
        if self.completion_anchor and self.queries < 2:
            raise ValueError("completion anchor requires at least two point queries")
        self.output_dim = 6 + self.gripper_steps
        condition = max(32, self.rank // 4)
        self.point_encoder = nn.Sequential(
            nn.Linear(8, self.point_width), nn.LayerNorm(self.point_width), nn.SiLU(),
            nn.Linear(self.point_width, self.point_width), nn.SiLU(),
        )
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(self.state_dim), nn.Linear(self.state_dim, condition), nn.SiLU(),
        )
        self.task_embedding = nn.Embedding(self.tasks, condition)
        self.task_queries = nn.Parameter(
            torch.randn(self.tasks, self.queries, self.point_width) * 0.02
        )
        self.state_queries = nn.Linear(
            condition, self.queries * self.point_width, bias=False
        )
        fusion_dim = self.queries * (self.point_width + 3) + 2 * condition
        self.fuse = nn.Sequential(
            nn.Linear(fusion_dim, self.rank), nn.LayerNorm(self.rank), nn.SiLU(),
        )
        if self.world_context_dim:
            # A zero-initialized residual gate preserves a warm-started
            # point-only route exactly, while allowing the frozen WAM context
            # to make a measurable learned contribution during adaptation.
            self.world_context_encoder = nn.Sequential(
                nn.LayerNorm(self.world_context_dim),
                nn.Linear(self.world_context_dim, self.rank), nn.SiLU(),
            )
            self.world_context_gate = nn.Parameter(torch.zeros(()))
        self.task_up = nn.Parameter(
            torch.zeros(self.tasks, self.rank, self.output_dim)
        )
        self.task_bias = nn.Parameter(torch.zeros(self.tasks, self.output_dim))

    def forward(
        self, points: torch.Tensor, state: torch.Tensor, task_index: torch.Tensor,
        return_landmarks: bool = False,
        world_context: torch.Tensor | None = None,
        world_context_scale: float = 1.0,
    ) -> torch.Tensor:
        if points.ndim != 3 or points.shape[2] != 8:
            raise ValueError("PointRoute points must have shape BxNx8")
        if tuple(state.shape) != (points.shape[0], self.state_dim):
            raise ValueError("PointRoute state shape mismatch")
        task_index = task_index.long().reshape(-1)
        if task_index.shape[0] != points.shape[0]:
            raise ValueError("PointRoute task-index batch mismatch")
        if torch.any(task_index < 0) or torch.any(task_index >= self.tasks):
            raise ValueError("PointRoute task index is outside its vocabulary")
        encoded = self.point_encoder(points)
        state_feature = self.state_encoder(state)
        queries = self.task_queries[task_index] + self.state_queries(state_feature).reshape(
            -1, self.queries, self.point_width
        )
        scores = torch.einsum("bqd,bnd->bqn", queries, encoded) / np.sqrt(
            float(self.point_width)
        )
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.einsum("bqn,bnd->bqd", weights, encoded)
        landmarks = torch.einsum("bqn,bnd->bqd", weights, points[:, :, :3])
        fused = self.fuse(torch.cat((
            pooled.flatten(1), landmarks.flatten(1), state_feature,
            self.task_embedding(task_index),
        ), dim=-1))
        if self.world_context_dim:
            if world_context is None or tuple(world_context.shape) != (
                points.shape[0], self.world_context_dim
            ):
                raise ValueError("frozen WAM context shape mismatch")
            fused = fused + (
                float(world_context_scale) * torch.tanh(self.world_context_gate)
                * self.world_context_encoder(world_context.float())
            )
        elif world_context is not None:
            raise ValueError("point-only route cannot consume frozen WAM context")
        output = (
            torch.einsum("br,brd->bd", fused, self.task_up[task_index])
            + self.task_bias[task_index]
        )
        if self.contact_anchor:
            # Translation remains in the trainer's 0.15 m normalized units.
            # The first learned point-query supplies an equivariant contact
            # target; a bounded residual permits gripper/surface offsets.
            contact_translation = (
                landmarks[:, 0, :] * (0.5 / 0.15)
                + torch.tanh(output[:, :3]) * (0.06 / 0.15)
            )
            output = torch.cat((
                torch.where((state[:, 7:8] >= 0.5),
                            contact_translation, output[:, :3]),
                output[:, 3:],
            ), dim=1)
        if self.completion_anchor:
            # The second learned query grounds the destination in the live
            # observation; only XY is anchored because the goal surface may
            # lie below the demonstrated end-effector height.
            completion_xy = (
                landmarks[:, 1, :2] * (0.5 / 0.15)
                + torch.tanh(output[:, :2]) * (0.06 / 0.15)
            )
            output = torch.cat((
                torch.where((state[:, 7:8] < 0.5),
                            completion_xy, output[:, :2]),
                output[:, 2:],
            ), dim=1)
        if return_landmarks:
            return output, landmarks, weights
        return output

    def selected_parameter_count(self) -> int:
        shared = sum(
            p.numel() for module in (
                self.point_encoder, self.state_encoder, self.state_queries, self.fuse
            ) for p in module.parameters()
        )
        if self.world_context_dim:
            shared += sum(p.numel() for p in self.world_context_encoder.parameters()) + 1
        per_task = (
            self.task_embedding.embedding_dim
            + self.queries * self.point_width
            + self.rank * self.output_dim + self.output_dim
        )
        return shared + per_task


class RLBenchObservationProgress(nn.Module):
    """Tiny task-isolated estimator of demonstration phase from live observations.

    The action route may use normalized demonstration phase to disambiguate
    approach/contact/retreat states.  At deployment that phase must be inferred
    from the current RGB-D point set and proprioception: wall-clock policy steps
    continue increasing while the robot is stalled and therefore cause phase
    drift.  This head deliberately stays separate from the frozen action route
    so it can be fitted after action training without changing the shared WAM.
    """

    def __init__(
        self,
        state_dim: int,
        tasks: int,
        rank: int = 128,
        point_width: int = 64,
        queries: int = 8,
    ) -> None:
        super().__init__()
        if min(state_dim, tasks, rank, point_width, queries) < 1:
            raise ValueError("all observation-progress dimensions must be positive")
        self.state_dim = int(state_dim)
        self.tasks = int(tasks)
        self.rank = int(rank)
        self.point_width = int(point_width)
        self.queries = int(queries)
        condition = max(32, self.rank // 4)
        self.point_encoder = nn.Sequential(
            nn.Linear(8, self.point_width), nn.LayerNorm(self.point_width), nn.SiLU(),
            nn.Linear(self.point_width, self.point_width), nn.SiLU(),
        )
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(self.state_dim), nn.Linear(self.state_dim, condition), nn.SiLU(),
        )
        self.task_embedding = nn.Embedding(self.tasks, condition)
        self.task_queries = nn.Parameter(
            torch.randn(self.tasks, self.queries, self.point_width) * 0.02
        )
        self.state_queries = nn.Linear(
            condition, self.queries * self.point_width, bias=False
        )
        fusion_dim = self.queries * (self.point_width + 3) + 2 * condition
        self.fuse = nn.Sequential(
            nn.Linear(fusion_dim, self.rank), nn.LayerNorm(self.rank), nn.SiLU(),
        )
        self.task_up = nn.Parameter(torch.zeros(self.tasks, self.rank))
        self.task_bias = nn.Parameter(torch.zeros(self.tasks))

    def forward(
        self, points: torch.Tensor, state: torch.Tensor, task_index: torch.Tensor
    ) -> torch.Tensor:
        if points.ndim != 3 or points.shape[2] != 8:
            raise ValueError("observation-progress points must have shape BxNx8")
        if tuple(state.shape) != (points.shape[0], self.state_dim):
            raise ValueError("observation-progress state shape mismatch")
        task_index = task_index.long().reshape(-1)
        if task_index.shape[0] != points.shape[0]:
            raise ValueError("observation-progress task-index batch mismatch")
        if torch.any(task_index < 0) or torch.any(task_index >= self.tasks):
            raise ValueError("observation-progress task index is outside its vocabulary")
        encoded = self.point_encoder(points)
        state_feature = self.state_encoder(state)
        queries = self.task_queries[task_index] + self.state_queries(state_feature).reshape(
            -1, self.queries, self.point_width
        )
        scores = torch.einsum("bqd,bnd->bqn", queries, encoded) / np.sqrt(
            float(self.point_width)
        )
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.einsum("bqn,bnd->bqd", weights, encoded)
        landmarks = torch.einsum("bqn,bnd->bqd", weights, points[:, :, :3])
        fused = self.fuse(torch.cat((
            pooled.flatten(1), landmarks.flatten(1), state_feature,
            self.task_embedding(task_index),
        ), dim=-1))
        return (
            torch.einsum("br,br->b", fused, self.task_up[task_index])
            + self.task_bias[task_index]
        )

    def selected_parameter_count(self) -> int:
        shared = sum(
            p.numel() for module in (
                self.point_encoder, self.state_encoder, self.state_queries, self.fuse
            ) for p in module.parameters()
        )
        per_task = (
            self.task_embedding.embedding_dim
            + self.queries * self.point_width
            + self.rank + 1
        )
        return shared + per_task


def advance_observation_progress(
    previous: float | None, observed: float, max_advance: float = 0.15
) -> float:
    """Monotonically latch observed phase while rejecting single-frame jumps."""
    if not np.isfinite(observed):
        raise ValueError("observed progress must be finite")
    if max_advance <= 0.0:
        raise ValueError("maximum progress advance must be positive")
    observed = float(np.clip(observed, 0.0, 1.0))
    if previous is None:
        return observed
    previous = float(np.clip(previous, 0.0, 1.0))
    return float(max(previous, min(observed, previous + float(max_advance))))
