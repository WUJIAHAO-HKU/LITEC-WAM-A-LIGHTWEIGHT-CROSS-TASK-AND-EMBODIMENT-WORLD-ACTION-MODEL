"""RLBench branch for Embodiment-Isolated SparseRoute-WAM.

The LIBERO world-model body remains immutable.  RLBench contributes only a
two-view residual adapter, an 8-D Panda-state adapter, task routing, and a
native-latent action head.  The native action is already the unified 7-D
``delta xyz + relative axis-angle + gripper`` contract; conversion back to
RLBench's absolute 8-D pose happens outside the learned model.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
import torch.nn.functional as F

from .embodiment_isolated_wam import LowRankResidualAdapter, NativeActionCodec
from .sparse_joint_wam import ActionFlowHead, SparseRouteWAM


class RLBenchIsolatedSparseRouteWAM(nn.Module):
    """One frozen shared WAM body with an isolated RLBench control branch."""

    def __init__(
        self,
        backbone: SparseRouteWAM,
        *,
        rlbench_tasks: int = 15,
        rlbench_state_dim: int = 8,
        latent_action_dim: int = 16,
        adapter_rank: int = 16,
        phase_classes: int = 5,
        spatial_grid_size: int = 0,
        spatial_encoder_kind: str = "flat",
        highres_query_grid_size: int = 0,
        task_action_rank: int = 0,
        isolated_action_rank: int = 0,
        isolated_action_max_delta: float = 2.0,
        action_tempo_hidden: int = 0,
        action_tempo_mean_xyz: tuple[float, float, float] | None = None,
        action_tempo_std_xyz: tuple[float, float, float] | None = None,
        action_residual_hidden: int = 0,
        action_residual_mean_xyz: tuple[float, float, float] | None = None,
        action_residual_std_xyz: tuple[float, float, float] | None = None,
        action_residual_max_m: float = 0.025,
        goal_direction_hidden: int = 0,
        goal_residual_hidden: int = 0,
        goal_residual_std_xyz: tuple[float, float, float] | None = None,
        goal_residual_max_m: float = 0.025,
        goal_task_route_rank: int = 0,
        goal_task_route_hidden: int = 64,
        goal_task_route_std_xyz: tuple[float, float, float] | None = None,
        goal_task_route_max_m: float = 0.04,
        goal_task_route_gripper: bool = False,
        goal_task_route_max_gripper_logit: float = 8.0,
    ) -> None:
        super().__init__()
        if not backbone.use_wrist:
            raise ValueError("RLBench EI-WAM requires a dual-view backbone")
        self.backbone = backbone
        self.rlbench_tasks = int(rlbench_tasks)
        self.rlbench_state_dim = int(rlbench_state_dim)
        self.latent_action_dim = int(latent_action_dim)
        self.adapter_rank = int(adapter_rank)
        self.phase_classes = int(phase_classes)
        self.spatial_grid_size = int(spatial_grid_size)
        self.spatial_encoder_kind = str(spatial_encoder_kind)
        self.highres_query_grid_size = int(highres_query_grid_size)
        self.task_action_rank = int(task_action_rank)
        self.isolated_action_rank = int(isolated_action_rank)
        self.isolated_action_max_delta = float(isolated_action_max_delta)
        self.action_tempo_hidden = int(action_tempo_hidden)
        self.action_residual_hidden = int(action_residual_hidden)
        self.action_residual_max_m = float(action_residual_max_m)
        self.goal_direction_hidden = int(goal_direction_hidden)
        self.goal_residual_hidden = int(goal_residual_hidden)
        self.goal_residual_max_m = float(goal_residual_max_m)
        self.goal_task_route_rank = int(goal_task_route_rank)
        self.goal_task_route_hidden = int(goal_task_route_hidden)
        self.goal_task_route_max_m = float(goal_task_route_max_m)
        self.goal_task_route_gripper = bool(goal_task_route_gripper)
        self.goal_task_route_max_gripper_logit = float(goal_task_route_max_gripper_logit)
        if self.spatial_grid_size < 0:
            raise ValueError("RLBench spatial grid size cannot be negative")
        if self.spatial_encoder_kind not in {
            "flat", "query_attention", "flat_plus_query"
        }:
            raise ValueError("unsupported RLBench spatial encoder kind")
        if self.spatial_grid_size == 0 and self.spatial_encoder_kind != "flat":
            raise ValueError("query-attention spatial encoding requires a positive grid size")
        if self.highres_query_grid_size and (
            self.spatial_encoder_kind != "flat_plus_query"
            or self.highres_query_grid_size <= self.spatial_grid_size
        ):
            raise ValueError("high-resolution query requires a larger grid and flat_plus_query base")
        if self.task_action_rank < 0:
            raise ValueError("task action rank cannot be negative")
        if self.isolated_action_rank < 0 or self.isolated_action_max_delta <= 0:
            raise ValueError("invalid task-isolated action residual")
        if self.action_tempo_hidden < 0:
            raise ValueError("action tempo hidden width cannot be negative")
        if self.action_tempo_hidden and (
            action_tempo_mean_xyz is None or action_tempo_std_xyz is None
        ):
            raise ValueError("learned action tempo requires frozen train normalization")
        if self.action_residual_hidden < 0 or self.action_residual_max_m <= 0:
            raise ValueError("invalid action residual architecture")
        if self.action_residual_hidden and (
            action_residual_mean_xyz is None or action_residual_std_xyz is None
        ):
            raise ValueError("learned action residual requires frozen train normalization")
        if min(self.goal_direction_hidden, self.goal_residual_hidden) < 0:
            raise ValueError("goal branch widths cannot be negative")
        if self.goal_residual_hidden and (
            not self.goal_direction_hidden or goal_residual_std_xyz is None
            or self.goal_residual_max_m <= 0
        ):
            raise ValueError("goal residual requires probe and frozen train normalization")
        if self.goal_task_route_rank < 0 or self.goal_task_route_hidden <= 0 or self.goal_task_route_max_m <= 0:
            raise ValueError("invalid goal task-route architecture")
        if self.goal_task_route_rank and (
            not self.goal_direction_hidden or goal_task_route_std_xyz is None
        ):
            raise ValueError("goal task route requires a probe and frozen train normalization")
        if self.goal_task_route_gripper and (
            self.goal_task_route_rank <= 0 or self.goal_task_route_max_gripper_logit <= 0
        ):
            raise ValueError("goal task gripper route requires a positive rank and logit bound")
        self.hidden = int(backbone.hidden)
        self.horizon = int(backbone.horizon)
        self.action_dim = 7
        self.rlbench_flow_loss_weight = 1.0
        self.rlbench_anchor_loss_weight = 0.5
        self.rlbench_first_step_loss_weight = 1.0
        self.rlbench_first_gripper_loss_weight = 2.0
        # Backward-compatible default: existing checkpoints retain their exact loss.
        self.rlbench_all_step_gripper_loss_weight = 0.0
        self.rlbench_action_tempo_prior_weight = 0.0
        self.rlbench_action_residual_prior_weight = 0.0
        self.rlbench_goal_residual_prior_weight = 0.0
        self.rlbench_goal_task_route_prior_weight = 0.0
        self.freeze_backbone()

        hidden = self.hidden
        self.rlbench_view_adapter = LowRankResidualAdapter(hidden * 2, hidden, adapter_rank)
        self.rlbench_view_norm = nn.LayerNorm(hidden)
        self.rlbench_state_adapter = nn.Sequential(
            nn.Linear(backbone.context_frames * rlbench_state_dim, adapter_rank * 4),
            nn.SiLU(),
            nn.Linear(adapter_rank * 4, hidden),
            nn.LayerNorm(hidden),
        )
        self.rlbench_task_embedding = nn.Embedding(rlbench_tasks, hidden)
        self.rlbench_context_adapter = LowRankResidualAdapter(hidden * 3, hidden, adapter_rank)
        self.rlbench_context_norm = nn.LayerNorm(hidden)
        if self.spatial_grid_size > 0:
            spatial_bottleneck = max(adapter_rank * 8, 64)
            if self.spatial_encoder_kind in {"flat", "flat_plus_query"}:
                spatial_width = (
                    backbone.context_frames * 2 * 3
                    * self.spatial_grid_size * self.spatial_grid_size
                )
                self.rlbench_spatial_adapter = nn.Sequential(
                    nn.Linear(spatial_width, spatial_bottleneck),
                    nn.SiLU(),
                    nn.Linear(spatial_bottleneck, hidden),
                    nn.LayerNorm(hidden),
                )
                self.rlbench_spatial_gate = nn.Parameter(torch.tensor(0.1))
                self.rlbench_spatial_norm = nn.LayerNorm(hidden)
            if self.spatial_encoder_kind in {"query_attention", "flat_plus_query"}:
                spatial_channels = 64
                self.rlbench_spatial_query_stem = nn.Sequential(
                    nn.Conv2d(3, 32, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(32, spatial_channels, kernel_size=3, stride=2, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(
                        spatial_channels, spatial_channels,
                        kernel_size=3, stride=2, padding=1,
                    ),
                    nn.SiLU(),
                )
                self.rlbench_spatial_query_token = nn.Linear(
                    spatial_channels + 2, spatial_bottleneck
                )
                self.rlbench_spatial_query_condition = nn.Linear(
                    hidden * 2, spatial_bottleneck
                )
                self.rlbench_spatial_query_time_embedding = nn.Embedding(
                    backbone.context_frames, spatial_bottleneck
                )
                self.rlbench_spatial_query_view_embedding = nn.Embedding(
                    2, spatial_bottleneck
                )
                self.rlbench_spatial_query_output = nn.Sequential(
                    nn.Linear(spatial_bottleneck, hidden),
                    nn.LayerNorm(hidden),
                )
                query_gate_start = 0.0 if self.spatial_encoder_kind == "flat_plus_query" else 0.1
                self.rlbench_spatial_query_gate = nn.Parameter(
                    torch.tensor(query_gate_start)
                )
                if self.spatial_encoder_kind == "query_attention":
                    self.rlbench_spatial_query_norm = nn.LayerNorm(hidden)
                if self.highres_query_grid_size > 0:
                    self.rlbench_highres_query_stem = copy.deepcopy(
                        self.rlbench_spatial_query_stem
                    )
                    self.rlbench_highres_query_token = copy.deepcopy(
                        self.rlbench_spatial_query_token
                    )
                    self.rlbench_highres_query_condition = copy.deepcopy(
                        self.rlbench_spatial_query_condition
                    )
                    self.rlbench_highres_query_time_embedding = copy.deepcopy(
                        self.rlbench_spatial_query_time_embedding
                    )
                    self.rlbench_highres_query_view_embedding = copy.deepcopy(
                        self.rlbench_spatial_query_view_embedding
                    )
                    self.rlbench_highres_query_output = copy.deepcopy(
                        self.rlbench_spatial_query_output
                    )
                    self.rlbench_highres_query_gate = nn.Parameter(torch.tensor(0.0))

        self.rlbench_action_codec = NativeActionCodec(self.action_dim, latent_action_dim)
        self.rlbench_action_flow = ActionFlowHead(hidden, self.horizon, latent_action_dim)
        self.rlbench_action_anchor = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.horizon * latent_action_dim),
        )
        if self.task_action_rank > 0:
            self.rlbench_task_action_down = nn.Linear(
                hidden, self.task_action_rank, bias=False
            )
            self.rlbench_task_action_up = nn.Parameter(
                torch.zeros(
                    rlbench_tasks,
                    self.task_action_rank,
                    self.horizon * latent_action_dim,
                )
            )
        if self.isolated_action_rank > 0:
            self.rlbench_isolated_action_down = nn.Parameter(torch.empty(
                rlbench_tasks, hidden + self.action_dim, self.isolated_action_rank,
            ))
            nn.init.normal_(
                self.rlbench_isolated_action_down,
                std=(hidden + self.action_dim) ** -0.5,
            )
            self.rlbench_isolated_action_up = nn.Parameter(torch.zeros(
                rlbench_tasks, self.isolated_action_rank,
                self.horizon * self.action_dim,
            ))
        if self.action_tempo_hidden > 0:
            action_std = torch.as_tensor(action_tempo_std_xyz, dtype=torch.float32)
            if action_std.shape != (3,) or bool(torch.any(action_std <= 0)):
                raise ValueError("invalid action-tempo train standard deviation")
            action_mean = torch.as_tensor(action_tempo_mean_xyz, dtype=torch.float32)
            if action_mean.shape != (3,) or not bool(torch.isfinite(action_mean).all()):
                raise ValueError("invalid action-tempo train mean")
            self.register_buffer("rlbench_action_tempo_mean_xyz", action_mean)
            self.register_buffer("rlbench_action_tempo_std_xyz", action_std)
            self.rlbench_action_tempo = nn.Sequential(
                nn.Linear(hidden + 3, self.action_tempo_hidden),
                nn.SiLU(),
                nn.Linear(self.action_tempo_hidden, 1),
            )
            nn.init.zeros_(self.rlbench_action_tempo[-1].weight)
            initial_fraction = (1.0 - 0.05) / 1.15
            nn.init.constant_(
                self.rlbench_action_tempo[-1].bias,
                math.log(initial_fraction / (1.0 - initial_fraction)),
            )
        if self.action_residual_hidden > 0:
            residual_std = torch.as_tensor(action_residual_std_xyz, dtype=torch.float32)
            residual_mean = torch.as_tensor(action_residual_mean_xyz, dtype=torch.float32)
            if (
                residual_std.shape != (3,)
                or not bool(torch.isfinite(residual_std).all())
                or bool(torch.any(residual_std <= 0))
                or residual_mean.shape != (3,)
                or not bool(torch.isfinite(residual_mean).all())
            ):
                raise ValueError("invalid action-residual train normalization")
            self.register_buffer("rlbench_action_residual_mean_xyz", residual_mean)
            self.register_buffer("rlbench_action_residual_std_xyz", residual_std)
            self.rlbench_action_residual = nn.Sequential(
                nn.Linear(hidden + 3, self.action_residual_hidden),
                nn.SiLU(),
                nn.Linear(self.action_residual_hidden, 3),
            )
            nn.init.zeros_(self.rlbench_action_residual[-1].weight)
            nn.init.zeros_(self.rlbench_action_residual[-1].bias)
        if self.goal_direction_hidden > 0:
            self.rlbench_goal_direction_probe = nn.Sequential(
                nn.Linear(hidden, self.goal_direction_hidden),
                nn.SiLU(),
                nn.Linear(self.goal_direction_hidden, 3),
            )
        if self.goal_residual_hidden > 0:
            goal_std = torch.as_tensor(goal_residual_std_xyz, dtype=torch.float32)
            if goal_std.shape != (3,) or not bool(torch.isfinite(goal_std).all()) or bool(torch.any(goal_std <= 0)):
                raise ValueError("invalid goal-residual train standard deviation")
            self.register_buffer("rlbench_goal_residual_std_xyz", goal_std)
            self.rlbench_goal_action_residual = nn.Sequential(
                nn.Linear(hidden + 6, self.goal_residual_hidden),
                nn.SiLU(),
                nn.Linear(self.goal_residual_hidden, 3),
            )
            nn.init.zeros_(self.rlbench_goal_action_residual[-1].weight)
            nn.init.zeros_(self.rlbench_goal_action_residual[-1].bias)
        if self.goal_task_route_rank > 0:
            route_std = torch.as_tensor(goal_task_route_std_xyz, dtype=torch.float32)
            if route_std.shape != (3,) or not bool(torch.isfinite(route_std).all()) or bool(torch.any(route_std <= 0)):
                raise ValueError("invalid goal task-route train standard deviation")
            self.register_buffer("rlbench_goal_task_route_std_xyz", route_std)
            self.rlbench_goal_task_route_feature = nn.Sequential(
                nn.Linear(hidden + 6, self.goal_task_route_hidden),
                nn.SiLU(),
                nn.Linear(self.goal_task_route_hidden, self.goal_task_route_rank),
                nn.SiLU(),
            )
            self.rlbench_goal_task_route_up = nn.Parameter(torch.zeros(
                rlbench_tasks, self.goal_task_route_rank, 3,
            ))
            if self.goal_task_route_gripper:
                self.rlbench_goal_task_route_gripper_up = nn.Parameter(torch.zeros(
                    rlbench_tasks, self.goal_task_route_rank,
                ))
        self.rlbench_latent_action_projection = nn.Sequential(
            nn.Linear(latent_action_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.rlbench_world_adapter = LowRankResidualAdapter(hidden, hidden, adapter_rank)
        self.rlbench_phase_head = nn.Linear(hidden, phase_classes)
        self.rlbench_gripper_head = nn.Linear(hidden, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        # Frozen GRU weights still need the training execution path so gradients
        # can pass from its inputs through cuDNN.
        self.backbone.temporal.train(mode)
        return self

    def freeze_backbone(self) -> None:
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

    def trainable_parameters(self):
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: value.detach().cpu()
            for name, value in self.state_dict().items()
            if name.startswith("rlbench_")
        }

    def load_adapter_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool = True):
        expected = {name for name in self.state_dict() if name.startswith("rlbench_")}
        supplied = set(state_dict)
        missing = sorted(expected - supplied)
        unexpected = sorted(supplied - expected)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"RLBench EI adapter mismatch; missing={missing}, unexpected={unexpected}"
            )
        own = self.state_dict()
        own.update(state_dict)
        return self.load_state_dict(own, strict=True)

    def attach_local_waypoint_probe(self, checkpoint: dict) -> int:
        """Freeze a train-only 16-step waypoint probe for the sparse action route."""
        if (self.goal_task_route_rank <= 0 or
                checkpoint.get("schema") != "sparseroute-wam.rlbench-local-waypoint-probe.v1" or
                int(checkpoint.get("horizon", 0)) != 16):
            raise ValueError("invalid local waypoint probe or missing sparse goal route")
        state = checkpoint["state_dict"]
        width = int(state["1.weight"].shape[0])
        if (int(state["1.weight"].shape[1]) != self.hidden or
                tuple(state["3.weight"].shape) != (3, width)):
            raise ValueError("local waypoint probe shape does not match EI-WAM")
        probe = nn.Sequential(nn.LayerNorm(self.hidden), nn.Linear(self.hidden, width),
                              nn.SiLU(), nn.Linear(width, 3)).to(next(self.parameters()).device)
        probe.load_state_dict(state, strict=True)
        if not all(torch.isfinite(value).all() for value in probe.state_dict().values()):
            raise ValueError("nonfinite local waypoint probe weights")
        probe.eval()
        for parameter in probe.parameters():
            parameter.requires_grad_(False)
        self.local_waypoint_probe = probe
        return sum(parameter.numel() for parameter in probe.parameters())

    def forward_libero(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.backbone(batch)

    def _encode_views(self, context_rgb: torch.Tensor, context_wrist: torch.Tensor) -> torch.Tensor:
        if context_rgb.shape != context_wrist.shape or context_rgb.ndim != 5:
            raise ValueError("RLBench requires matching front/wrist BxTxCxHxW views")
        batch, time = context_rgb.shape[:2]
        front = self.backbone.visual(context_rgb.reshape(batch * time, *context_rgb.shape[2:]))
        wrist = self.backbone.visual(context_wrist.reshape(batch * time, *context_wrist.shape[2:]))
        joined = torch.cat((front, wrist), dim=-1)
        fused = self.rlbench_view_norm(
            (front + wrist) * 0.5 + self.rlbench_view_adapter(joined)
        ).reshape(batch, time, self.hidden)
        _, recurrent = self.backbone.temporal(fused)
        return recurrent[-1]

    def _encode_cached_views(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[2:] != (2, self.hidden):
            raise ValueError("cached RLBench views must have shape BxTx2xH")
        batch, time = features.shape[:2]
        flattened = features.reshape(batch * time, 2, self.hidden)
        joined = flattened.reshape(batch * time, self.hidden * 2)
        fused = self.rlbench_view_norm(
            flattened.mean(dim=1) + self.rlbench_view_adapter(joined)
        ).reshape(batch, time, self.hidden)
        _, recurrent = self.backbone.temporal(fused)
        return recurrent[-1]

    def encode_rlbench_context(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        visual = (
            self._encode_cached_views(batch["context_visual"])
            if "context_visual" in batch
            else self._encode_views(batch["context_rgb"], batch["context_wrist"])
        )
        state = batch["robot_state"]
        expected = (visual.shape[0], self.backbone.context_frames, self.rlbench_state_dim)
        if state.shape != expected:
            raise ValueError(f"RLBench state shape {tuple(state.shape)} != {expected}")
        state_feature = self.rlbench_state_adapter(state.flatten(1))
        task_index = batch["task_index"].long().reshape(-1)
        if task_index.shape[0] != visual.shape[0]:
            raise ValueError("RLBench task index batch mismatch")
        task_feature = self.rlbench_task_embedding(task_index)
        joined = torch.cat((visual, state_feature, task_feature), dim=-1)
        context = (visual + state_feature + task_feature) / 3.0
        context = self.rlbench_context_norm(context + self.rlbench_context_adapter(joined))
        if self.spatial_grid_size > 0:
            spatial = batch.get("context_spatial")
            expected_spatial = (
                visual.shape[0], self.backbone.context_frames, 2, 3,
                self.spatial_grid_size, self.spatial_grid_size,
            )
            if spatial is None or tuple(spatial.shape) != expected_spatial:
                shape = None if spatial is None else tuple(spatial.shape)
                raise ValueError(f"RLBench spatial grid shape {shape} != {expected_spatial}")
            if self.spatial_encoder_kind in {"flat", "flat_plus_query"}:
                spatial_feature = self.rlbench_spatial_adapter(spatial.flatten(1))
                context = self.rlbench_spatial_norm(
                    context + torch.tanh(self.rlbench_spatial_gate) * spatial_feature
                )
            if self.spatial_encoder_kind in {"query_attention", "flat_plus_query"}:
                query_spatial_feature = self._encode_query_spatial(
                    spatial, state_feature, task_feature
                )
                query_residual = (
                    torch.tanh(self.rlbench_spatial_query_gate)
                    * query_spatial_feature
                )
                context = (
                    self.rlbench_spatial_query_norm(context + query_residual)
                    if self.spatial_encoder_kind == "query_attention"
                    else context + query_residual
                )
            if self.highres_query_grid_size > 0:
                highres = batch.get("context_highres_spatial")
                expected_highres = (
                    visual.shape[0], self.backbone.context_frames, 2, 3,
                    self.highres_query_grid_size, self.highres_query_grid_size,
                )
                if highres is None or tuple(highres.shape) != expected_highres:
                    raise ValueError("RLBench high-resolution spatial grid shape mismatch")
                highres_feature = self._encode_query_spatial(
                    highres, state_feature, task_feature, highres=True
                )
                context = context + torch.tanh(self.rlbench_highres_query_gate) * highres_feature
        return context

    def _encode_query_spatial(
        self,
        spatial: torch.Tensor,
        state_feature: torch.Tensor,
        task_feature: torch.Tensor,
        highres: bool = False,
    ) -> torch.Tensor:
        """Pool coordinate-preserving image tokens with a task/state query."""
        prefix = "rlbench_highres_query_" if highres else "rlbench_spatial_query_"
        stem = getattr(self, prefix + "stem")
        token_projection = getattr(self, prefix + "token")
        condition = getattr(self, prefix + "condition")
        time_embedding = getattr(self, prefix + "time_embedding")
        view_embedding = getattr(self, prefix + "view_embedding")
        output = getattr(self, prefix + "output")
        batch, time, views, channels, height, width = spatial.shape
        encoded = stem(
            spatial.reshape(batch * time * views, channels, height, width)
        )
        _, token_channels, token_height, token_width = encoded.shape
        y = torch.linspace(-1.0, 1.0, token_height, device=encoded.device, dtype=encoded.dtype)
        x = torch.linspace(-1.0, 1.0, token_width, device=encoded.device, dtype=encoded.dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        coordinates = torch.stack((grid_x, grid_y), dim=-1).reshape(1, -1, 2)
        tokens = encoded.permute(0, 2, 3, 1).reshape(
            batch * time * views, -1, token_channels
        )
        tokens = token_projection(
            torch.cat((tokens, coordinates.expand(tokens.shape[0], -1, -1)), dim=-1)
        )
        tokens = tokens.reshape(batch, time, views, token_height * token_width, -1)
        time_ids = torch.arange(time, device=spatial.device)
        view_ids = torch.arange(views, device=spatial.device)
        tokens = (
            tokens
            + time_embedding(time_ids)[None, :, None, None, :]
            + view_embedding(view_ids)[None, None, :, None, :]
        ).flatten(1, 3)
        query = condition(
            torch.cat((state_feature, task_feature), dim=-1)
        )
        scale = float(query.shape[-1]) ** -0.5
        attention = torch.softmax(
            torch.einsum("bnd,bd->bn", tokens, query) * scale, dim=-1
        )
        pooled = torch.einsum("bn,bnd->bd", attention, tokens)
        return output(pooled)

    def predict_rlbench_world(
        self, context: torch.Tensor, latent_actions: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if latent_actions.shape[1:] != (self.horizon, self.latent_action_dim):
            raise ValueError("RLBench latent action shape mismatch")
        value = (
            context[:, None]
            + self.rlbench_latent_action_projection(latent_actions)
            + self.backbone.step_embedding[None]
        )
        value, routes, balance, route_logits = self.backbone.dynamics(value)
        value = value + self.rlbench_world_adapter(value)
        return {
            "future_latent": value,
            "phase_logits": self.rlbench_phase_head(value),
            "gripper_prediction": self.rlbench_gripper_head(value).squeeze(-1),
            "routes": routes,
            "route_logits": route_logits,
            "route_balance": balance,
        }

    def _anchor_latent(
        self,
        context: torch.Tensor,
        task_index: torch.Tensor,
        task_action_scale: float = 1.0,
    ) -> torch.Tensor:
        if not 0.0 <= float(task_action_scale) <= 1.0:
            raise ValueError("task-action scale must be in [0, 1]")
        anchor = self.rlbench_action_anchor(context)
        if self.task_action_rank > 0:
            task_index = task_index.long().reshape(-1)
            low_rank = self.rlbench_task_action_down(context)
            task_up = self.rlbench_task_action_up[task_index]
            anchor = anchor + float(task_action_scale) * torch.einsum(
                "br,brd->bd", low_rank, task_up
            )
        return anchor.reshape(context.shape[0], self.horizon, self.latent_action_dim)

    def _apply_action_tempo(
        self, context: torch.Tensor, native: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Learn an observation-conditioned physical XYZ step size.

        The gain is applied *after* undoing frozen training normalization;
        multiplying normalized actions would leave a nonzero physical mean.
        """
        if self.action_tempo_hidden == 0:
            gain = context.new_ones((context.shape[0], 1, 1))
            return native, gain
        if native.ndim != 3 or native.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("invalid native action sequence for tempo gate")
        gate_input = torch.cat((context, native[:, 0, :3]), dim=-1)
        gain = 0.05 + 1.15 * torch.sigmoid(
            self.rlbench_action_tempo(gate_input)
        ).reshape(-1, 1, 1)
        mean = self.rlbench_action_tempo_mean_xyz.to(dtype=native.dtype).reshape(1, 1, 3)
        std = self.rlbench_action_tempo_std_xyz.to(dtype=native.dtype).reshape(1, 1, 3)
        physical_xyz = native[..., :3] * std + mean
        scaled_xyz = (physical_xyz * gain - mean) / std
        return torch.cat((scaled_xyz, native[..., 3:]), dim=-1), gain

    def _apply_action_residual(
        self, context: torch.Tensor, native: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Correct only the next executed XYZ step using learned train-state data."""
        if self.action_residual_hidden == 0:
            return native, context.new_zeros((context.shape[0], 3))
        if native.ndim != 3 or native.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("invalid native action sequence for residual")
        gate_input = torch.cat((context, native[:, 0, :3]), dim=-1)
        residual_m = self.action_residual_max_m * torch.tanh(
            self.rlbench_action_residual(gate_input)
        )
        std = self.rlbench_action_residual_std_xyz.to(dtype=native.dtype)
        first_xyz = native[:, 0, :3] + residual_m / std
        first = torch.cat((first_xyz, native[:, 0, 3:]), dim=-1).unsqueeze(1)
        return torch.cat((first, native[:, 1:]), dim=1), residual_m

    def _apply_goal_residual(
        self, context: torch.Tensor, native: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use a learned task-terminal direction to refine the next physical XYZ action."""
        if self.goal_residual_hidden == 0:
            return native, context.new_zeros((context.shape[0], 3))
        if native.ndim != 3 or native.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("invalid native action sequence for goal residual")
        direction = F.normalize(
            self.rlbench_goal_direction_probe(context), dim=-1, eps=1e-6
        )
        residual_input = torch.cat((context, native[:, 0, :3], direction), dim=-1)
        residual_m = self.goal_residual_max_m * torch.tanh(
            self.rlbench_goal_action_residual(residual_input)
        )
        std = self.rlbench_goal_residual_std_xyz.to(dtype=native.dtype)
        first_xyz = native[:, 0, :3] + residual_m / std
        first = torch.cat((first_xyz, native[:, 0, 3:]), dim=-1).unsqueeze(1)
        return torch.cat((first, native[:, 1:]), dim=1), residual_m

    def _apply_goal_task_route(
        self, context: torch.Tensor, native: torch.Tensor, task_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Learn a task-indexed low-rank physical correction, zero for unseen routes."""
        if self.goal_task_route_rank == 0:
            return native, context.new_zeros((context.shape[0], 3)), context.new_zeros(context.shape[0])
        if native.ndim != 3 or native.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("invalid native action sequence for goal task route")
        task_index = task_index.long().reshape(-1)
        if task_index.shape[0] != context.shape[0]:
            raise ValueError("goal task-route index batch mismatch")
        local_waypoint = getattr(self, "local_waypoint_probe", None)
        direction = F.normalize(
            local_waypoint(context.float()) if local_waypoint is not None
            else self.rlbench_goal_direction_probe(context),
            dim=-1, eps=1e-6,
        )
        feature = self.rlbench_goal_task_route_feature(
            torch.cat((context, native[:, 0, :3], direction), dim=-1)
        )
        up = self.rlbench_goal_task_route_up[task_index]
        residual_m = self.goal_task_route_max_m * torch.tanh(
            torch.einsum("br,brd->bd", feature, up)
        )
        gripper_logit = (
            self.goal_task_route_max_gripper_logit * torch.tanh(
                torch.einsum("br,br->b", feature,
                             self.rlbench_goal_task_route_gripper_up[task_index])
            ) if self.goal_task_route_gripper else context.new_zeros(context.shape[0])
        )
        # Optional train-only learned distribution gate.  It uses only the
        # policy-visible frozen context and is absent from ordinary checkpoints.
        # Zero confidence exactly restores the pre-route WAM action.
        onpolicy_gate = getattr(self, "onpolicy_route_gate", None)
        if onpolicy_gate is not None:
            confidence = torch.sigmoid(onpolicy_gate(context.float())).reshape(-1)
            residual_m = residual_m * confidence.unsqueeze(-1)
            gripper_logit = gripper_logit * confidence
        std = self.rlbench_goal_task_route_std_xyz.to(dtype=native.dtype)
        first_xyz = native[:, 0, :3] + residual_m / std
        first_gripper = native[:, 0, 6:7] + gripper_logit.unsqueeze(-1)
        first = torch.cat((first_xyz, native[:, 0, 3:6], first_gripper), dim=-1).unsqueeze(1)
        return torch.cat((first, native[:, 1:]), dim=1), residual_m, gripper_logit

    def _apply_isolated_action_residual(
        self, context: torch.Tensor, native: torch.Tensor,
        task_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bounded trainable action correction with disjoint task parameter rows."""
        if self.isolated_action_rank == 0:
            return native, torch.zeros_like(native)
        if native.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("invalid native action sequence for isolated residual")
        task_index = task_index.long().reshape(-1)
        feature = torch.cat((context, native[:, 0]), dim=-1)
        low_rank = torch.einsum(
            "bd,bdr->br", feature, self.rlbench_isolated_action_down[task_index]
        )
        delta = self.isolated_action_max_delta * torch.tanh(
            torch.einsum(
                "br,brd->bd", low_rank,
                self.rlbench_isolated_action_up[task_index],
            ).reshape(-1, self.horizon, self.action_dim)
        )
        return native + delta, delta

    def encode_future_rlbench(self, future_rgb: torch.Tensor) -> torch.Tensor:
        batch, time = future_rgb.shape[:2]
        if time != self.horizon:
            raise ValueError("RLBench future RGB horizon mismatch")
        with torch.no_grad():
            return self.backbone.visual(
                future_rgb.reshape(batch * time, *future_rgb.shape[2:])
            ).reshape(batch, time, self.hidden)

    def rlbench_losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        context = self.encode_rlbench_context(batch)
        native_actions = batch["future_actions"]
        if native_actions.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError("RLBench action shape mismatch")
        latent_actions = self.rlbench_action_codec.encode(native_actions)
        flow = self.rlbench_action_flow.training_loss(context, latent_actions)
        anchor_latent = self._anchor_latent(context, batch["task_index"])
        anchor = F.smooth_l1_loss(anchor_latent, latent_actions)
        decoded_anchor, tempo_gain = self._apply_action_tempo(
            context, self.rlbench_action_codec.decode(anchor_latent)
        )
        decoded_anchor, residual_m = self._apply_action_residual(
            context, decoded_anchor
        )
        decoded_anchor, goal_residual_m = self._apply_goal_residual(
            context, decoded_anchor
        )
        decoded_anchor, goal_route_m, goal_gripper_logit = self._apply_goal_task_route(
            context, decoded_anchor, batch["task_index"]
        )
        decoded_anchor, isolated_action_delta = self._apply_isolated_action_residual(
            context, decoded_anchor, batch["task_index"]
        )
        first_step = F.smooth_l1_loss(decoded_anchor[:, 0], native_actions[:, 0])
        isolated_all_step = (
            F.smooth_l1_loss(decoded_anchor[..., :6], native_actions[..., :6])
            if self.isolated_action_rank > 0 else first_step.new_zeros(())
        )
        first_gripper = F.binary_cross_entropy_with_logits(
            decoded_anchor[:, 0, 6], native_actions[:, 0, 6]
        )
        all_step_gripper = F.binary_cross_entropy_with_logits(
            decoded_anchor[..., 6], native_actions[..., 6]
        )
        reconstruction = self.rlbench_action_codec.reconstruction_loss(native_actions)
        world = self.predict_rlbench_world(context, latent_actions)
        target_latent = (
            batch["future_visual"].detach()
            if "future_visual" in batch
            else self.encode_future_rlbench(batch["future_rgb"])
        )
        latent_regression = F.smooth_l1_loss(world["future_latent"], target_latent)
        latent_cosine = 1.0 - F.cosine_similarity(
            world["future_latent"], target_latent, dim=-1
        ).mean()
        phase = F.cross_entropy(
            world["phase_logits"].reshape(-1, self.phase_classes),
            batch["phase_labels"].reshape(-1),
        )
        gripper = F.binary_cross_entropy_with_logits(
            world["gripper_prediction"], native_actions[..., 6]
        )
        original_mask = (
            (batch["episode_index"].reshape(-1) < 1000).float()
            if (self.action_tempo_hidden or self.action_residual_hidden
                or self.goal_residual_hidden or self.goal_task_route_rank)
            and "episode_index" in batch
            else context.new_ones(context.shape[0])
        )
        tempo_prior = (
            ((tempo_gain.reshape(-1) - 1.0).square() * original_mask).sum()
            / original_mask.sum().clamp_min(1.0)
        )
        residual_prior = (
            ((residual_m / self.action_residual_max_m).square().sum(dim=-1)
             * original_mask).sum()
            / original_mask.sum().clamp_min(1.0)
        )
        goal_residual_prior = (
            ((goal_residual_m / self.goal_residual_max_m).square().sum(dim=-1)
             * original_mask).sum() / original_mask.sum().clamp_min(1.0)
        )
        goal_route_prior = (
            (((goal_route_m / self.goal_task_route_max_m).square().sum(dim=-1)
              + (goal_gripper_logit / self.goal_task_route_max_gripper_logit).square())
             * original_mask).sum() / original_mask.sum().clamp_min(1.0)
        )
        total = (
            self.rlbench_flow_loss_weight * flow
            + self.rlbench_anchor_loss_weight * anchor
            + self.rlbench_first_step_loss_weight * first_step
            + 0.25 * isolated_all_step
            + self.rlbench_first_gripper_loss_weight * first_gripper
            + self.rlbench_all_step_gripper_loss_weight * all_step_gripper
            + 0.20 * reconstruction
            + 0.40 * latent_regression
            + 0.20 * latent_cosine
            + 0.10 * phase
            + 0.10 * gripper
            + self.rlbench_action_tempo_prior_weight * tempo_prior
            + self.rlbench_action_residual_prior_weight * residual_prior
            + self.rlbench_goal_residual_prior_weight * goal_residual_prior
            + self.rlbench_goal_task_route_prior_weight * goal_route_prior
        )
        return {
            "total": total,
            "flow": flow,
            "anchor": anchor,
            "first_step": first_step,
            "isolated_all_step": isolated_all_step,
            "first_gripper": first_gripper,
            "all_step_gripper": all_step_gripper,
            "reconstruction": reconstruction,
            "world_latent": latent_regression,
            "world_cosine": latent_cosine,
            "phase": phase,
            "gripper": gripper,
            "tempo_prior": tempo_prior,
            "tempo_mean_gain": tempo_gain.mean(),
            "residual_prior": residual_prior,
            "residual_mean_norm_m": residual_m.norm(dim=-1).mean(),
            "goal_residual_prior": goal_residual_prior,
            "goal_residual_mean_norm_m": goal_residual_m.norm(dim=-1).mean(),
            "goal_task_route_prior": goal_route_prior,
            "goal_task_route_mean_norm_m": goal_route_m.norm(dim=-1).mean(),
            "goal_task_route_gripper_mean_abs_logit": goal_gripper_logit.abs().mean(),
            "isolated_action_mean_abs": isolated_action_delta.abs().mean(),
            "context": context,
        }

    @torch.no_grad()
    def sample_rlbench_actions(
        self,
        batch: dict[str, torch.Tensor],
        steps: int = 12,
        anchor_weight: float = 0.5,
        task_action_scale: float = 1.0,
    ) -> torch.Tensor:
        if not 0.0 <= anchor_weight <= 1.0:
            raise ValueError("anchor weight must be in [0, 1]")
        context = self.encode_rlbench_context(batch)
        anchor = self._anchor_latent(
            context, batch["task_index"], task_action_scale=task_action_scale
        )
        if anchor_weight == 1.0:
            decoded, _ = self._apply_action_tempo(
                context, self.rlbench_action_codec.decode(anchor)
            )
            decoded, _ = self._apply_action_residual(context, decoded)
            decoded, _ = self._apply_goal_residual(context, decoded)
            decoded, _, _ = self._apply_goal_task_route(context, decoded, batch["task_index"])
            decoded, _ = self._apply_isolated_action_residual(
                context, decoded, batch["task_index"]
            )
            return decoded
        sampled = self.rlbench_action_flow.sample(context, steps=steps)
        latent = sampled if anchor_weight == 0.0 else (
            sampled * (1.0 - anchor_weight) + anchor * anchor_weight
        )
        decoded, _ = self._apply_action_tempo(
            context, self.rlbench_action_codec.decode(latent)
        )
        decoded, _ = self._apply_action_residual(context, decoded)
        decoded, _ = self._apply_goal_residual(context, decoded)
        decoded, _, _ = self._apply_goal_task_route(context, decoded, batch["task_index"])
        decoded, _ = self._apply_isolated_action_residual(
            context, decoded, batch["task_index"]
        )
        return decoded

    def parameter_counts(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        backbone = sum(parameter.numel() for parameter in self.backbone.parameters())
        trainable = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        return {"total": total, "backbone": backbone, "trainable_rlbench": trainable}
