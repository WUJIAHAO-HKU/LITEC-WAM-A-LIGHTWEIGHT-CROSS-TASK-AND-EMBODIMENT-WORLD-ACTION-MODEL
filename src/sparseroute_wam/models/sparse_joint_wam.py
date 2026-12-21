"""First executable joint action-generation/world-prediction baseline."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class ConvEncoder(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        channels = [3, 48, 96, 192, hidden]
        layers: list[nn.Module] = []
        for left, right in zip(channels, channels[1:]):
            layers += [nn.Conv2d(left, right, 4, 2, 1), nn.GroupNorm(8, right), nn.SiLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images).mean(dim=(-2, -1))


class ActionFlowHead(nn.Module):
    def __init__(self, hidden: int, horizon: int, action_dim: int) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        flat = horizon * action_dim
        self.net = nn.Sequential(
            nn.Linear(hidden + flat + 1, hidden * 2),
            nn.SiLU(),
            nn.Linear(hidden * 2, hidden * 2),
            nn.SiLU(),
            nn.Linear(hidden * 2, flat),
        )

    def velocity(self, context: torch.Tensor, noisy: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        batch = context.shape[0]
        value = torch.cat((context, noisy.reshape(batch, -1), tau[:, None]), dim=-1)
        return self.net(value).reshape(batch, self.horizon, self.action_dim)

    def training_loss(self, context: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(actions)
        tau = torch.rand(actions.shape[0], device=actions.device, dtype=actions.dtype)
        mixed = noise * (1.0 - tau[:, None, None]) + actions * tau[:, None, None]
        target = actions - noise
        return F.mse_loss(self.velocity(context, mixed, tau), target)

    @torch.no_grad()
    def sample(self, context: torch.Tensor, steps: int = 12) -> torch.Tensor:
        action = torch.randn(
            context.shape[0], self.horizon, self.action_dim,
            device=context.device, dtype=context.dtype,
        )
        dt = 1.0 / steps
        for step in range(steps):
            tau = torch.full(
                (context.shape[0],), step / steps,
                device=context.device, dtype=context.dtype,
            )
            action = action + dt * self.velocity(context, action, tau)
        return action


class SparseDynamics(nn.Module):
    def __init__(
        self,
        hidden: int,
        experts: int,
        top_k: int,
        capacity_factor: float = 3.0,
        dispatch_mode: str = "dense_reference",
    ) -> None:
        super().__init__()
        if top_k < 1 or top_k > experts:
            raise ValueError("top_k must be within expert count")
        self.top_k = top_k
        self.expert_count = experts
        self.capacity_factor = float(capacity_factor)
        if self.capacity_factor < 1.0:
            raise ValueError("capacity factor must be at least one")
        if dispatch_mode not in {"dense_reference", "grouped_sparse"}:
            raise ValueError("unsupported expert dispatch mode")
        self.dispatch_mode = dispatch_mode
        self.router = nn.Linear(hidden, experts)
        self.expert_w1 = nn.Parameter(torch.empty(experts, hidden * 2, hidden))
        self.expert_b1 = nn.Parameter(torch.empty(experts, hidden * 2))
        self.expert_w2 = nn.Parameter(torch.empty(experts, hidden, hidden * 2))
        self.expert_b2 = nn.Parameter(torch.empty(experts, hidden))
        for expert_index in range(experts):
            nn.init.kaiming_uniform_(self.expert_w1[expert_index], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.expert_w2[expert_index], a=math.sqrt(5))
            bound1 = 1.0 / math.sqrt(hidden)
            bound2 = 1.0 / math.sqrt(hidden * 2)
            nn.init.uniform_(self.expert_b1[expert_index], -bound1, bound1)
            nn.init.uniform_(self.expert_b2[expert_index], -bound2, bound2)

    def forward(
        self, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.router(value)
        top_values, top_indices = logits.topk(self.top_k, dim=-1)
        weights = top_values.softmax(dim=-1)
        if self.dispatch_mode == "dense_reference":
            expanded = value[..., None, :].expand(
                *value.shape[:-1], self.expert_count, value.shape[-1]
            )
            hidden = F.silu(
                torch.einsum("...eh,eoh->...eo", expanded, self.expert_w1)
                + self.expert_b1
            )
            outputs = (
                torch.einsum("...eh,eoh->...eo", hidden, self.expert_w2)
                + self.expert_b2
            )
            gather_index = top_indices[..., None].expand(
                *top_indices.shape, value.shape[-1]
            )
            selected = outputs.gather(-2, gather_index)
            mixed = (selected * weights[..., None]).sum(dim=-2)
            route_probs = logits.softmax(dim=-1)
            balance = (
                route_probs.mean(dim=tuple(range(route_probs.ndim - 1))) ** 2
            ).sum()
            return value + mixed, top_indices, balance, logits
        flat_value = value.reshape(-1, value.shape[-1])
        flat_indices = top_indices.reshape(-1, self.top_k)
        flat_weights = weights.reshape(-1, self.top_k)
        token_count = flat_value.shape[0]
        token_indices = torch.arange(token_count, device=value.device).repeat_interleave(
            self.top_k
        )
        expert_indices = flat_indices.reshape(-1)
        assignment_weights = flat_weights.reshape(-1)
        order = expert_indices.argsort()
        sorted_experts = expert_indices.index_select(0, order)
        sorted_tokens = token_indices.index_select(0, order)
        sorted_weights = assignment_weights.index_select(0, order)
        counts = torch.bincount(sorted_experts, minlength=self.expert_count)
        offsets = counts.cumsum(0) - counts
        within_expert = torch.arange(
            sorted_experts.numel(), device=value.device
        ) - offsets.index_select(0, sorted_experts)
        # A static capacity avoids a GPU->CPU synchronization in every routed
        # layer. Overflow fails through indexed dispatch; tokens are never
        # silently dropped. Phase supervision keeps the frozen capacity valid.
        maximum_tokens = min(
            token_count,
            math.ceil(
                token_count
                * self.top_k
                * self.capacity_factor
                / self.expert_count
            ),
        )
        padded = torch.zeros(
            self.expert_count,
            maximum_tokens,
            value.shape[-1],
            device=value.device,
            dtype=value.dtype,
        ).index_put(
            (sorted_experts, within_expert),
            flat_value.index_select(0, sorted_tokens),
        )
        hidden = F.silu(
            torch.bmm(padded, self.expert_w1.transpose(1, 2))
            + self.expert_b1[:, None, :]
        )
        expert_output = (
            torch.bmm(hidden, self.expert_w2.transpose(1, 2))
            + self.expert_b2[:, None, :]
        )
        sorted_contribution = (
            expert_output[sorted_experts, within_expert] * sorted_weights[:, None]
        )
        mixed_flat = torch.zeros_like(flat_value).index_add(
            0, sorted_tokens, sorted_contribution
        )
        mixed = mixed_flat.reshape_as(value)
        route_probs = logits.softmax(dim=-1)
        balance = (route_probs.mean(dim=tuple(range(route_probs.ndim - 1))) ** 2).sum()
        return value + mixed, top_indices, balance, logits


class FrameDecoder(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.project = nn.Linear(hidden, hidden * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(hidden, 192, 4, 2, 1), nn.GroupNorm(8, 192), nn.SiLU(),
            nn.ConvTranspose2d(192, 96, 4, 2, 1), nn.GroupNorm(8, 96), nn.SiLU(),
            nn.ConvTranspose2d(96, 48, 4, 2, 1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.ConvTranspose2d(48, 24, 4, 2, 1), nn.GroupNorm(8, 24), nn.SiLU(),
            nn.Conv2d(24, 3, 3, 1, 1), nn.Tanh(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        shape = value.shape
        flat = value.reshape(-1, shape[-1])
        image = self.project(flat).reshape(-1, shape[-1], 4, 4)
        image = self.net(image)
        return image.reshape(*shape[:-1], 3, 64, 64)


class SparseRouteWAM(nn.Module):
    def __init__(
        self,
        *,
        context_frames: int = 5,
        horizon: int = 8,
        state_dim: int = 9,
        action_dim: int = 7,
        language_dim: int = 64,
        language_mode: str = "hash",
        language_vocab_size: int | None = None,
        language_token_dim: int = 128,
        use_wrist: bool = False,
        hidden: int = 256,
        experts: int = 4,
        top_k: int = 2,
        capacity_factor: float = 3.0,
        dispatch_mode: str = "dense_reference",
        action_route_conditioning: bool = False,
        gripper_classifier: bool = False,
        action_history_conditioning: bool = False,
    ) -> None:
        super().__init__()
        self.context_frames = context_frames
        self.horizon = horizon
        self.hidden = hidden
        self.language_mode = language_mode
        self.use_wrist = bool(use_wrist)
        self.action_route_conditioning = bool(action_route_conditioning)
        self.gripper_classifier = bool(gripper_classifier)
        self.action_history_conditioning = bool(action_history_conditioning)
        self.action_dim = int(action_dim)
        self.visual = ConvEncoder(hidden)
        self.view_fusion = (
            nn.Sequential(
                nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden), nn.SiLU()
            )
            if self.use_wrist
            else None
        )
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.state_encoder = nn.Sequential(
            nn.Linear(context_frames * state_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        if language_mode == "hash":
            self.language_encoder = nn.Sequential(
                nn.Linear(language_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
            )
            self.language_embedding = None
        elif language_mode == "tokens":
            if language_vocab_size is None or language_vocab_size < 2:
                raise ValueError("token language mode requires a valid vocabulary")
            self.language_embedding = nn.Embedding(
                language_vocab_size, language_token_dim, padding_idx=0
            )
            self.language_encoder = nn.Sequential(
                nn.Linear(language_token_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
            )
        else:
            raise ValueError(f"unsupported language mode: {language_mode}")
        self.context_fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.LayerNorm(hidden), nn.SiLU()
        )
        self.action_history_encoder = (
            nn.Sequential(
                nn.Linear(context_frames * action_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
            if self.action_history_conditioning
            else None
        )
        self.action_flow = ActionFlowHead(hidden, horizon, action_dim)
        self.action_route_head = (
            nn.Linear(hidden, horizon * experts)
            if self.action_route_conditioning
            else None
        )
        self.action_route_projection = (
            nn.Sequential(
                nn.Linear(horizon * experts, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            if self.action_route_conditioning
            else None
        )
        gripper_hidden = max(hidden // 4, 32)
        self.gripper_head = (
            nn.Sequential(
                nn.Linear(hidden, gripper_hidden),
                nn.SiLU(),
                nn.Linear(gripper_hidden, horizon),
            )
            if self.gripper_classifier
            else None
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.step_embedding = nn.Parameter(torch.randn(horizon, hidden) / math.sqrt(hidden))
        self.dynamics = SparseDynamics(
            hidden, experts, top_k, capacity_factor, dispatch_mode
        )
        self.frame_decoder = FrameDecoder(hidden)
        self.event_head = nn.Linear(hidden, 3)

    def encode_context(
        self,
        context_rgb: torch.Tensor,
        robot_state: torch.Tensor,
        language_features: torch.Tensor | None = None,
        language_tokens: torch.Tensor | None = None,
        language_mask: torch.Tensor | None = None,
        context_wrist: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, time = context_rgb.shape[:2]
        visual = self.visual(context_rgb.reshape(batch * time, *context_rgb.shape[2:]))
        if self.use_wrist:
            if context_wrist is None or context_wrist.shape != context_rgb.shape:
                raise ValueError("dual-view mode requires wrist frames matching head frames")
            wrist = self.visual(
                context_wrist.reshape(batch * time, *context_wrist.shape[2:])
            )
            if self.view_fusion is None:
                raise RuntimeError("dual-view fusion is unavailable")
            visual = self.view_fusion(torch.cat((visual, wrist), dim=-1))
        visual = visual.reshape(batch, time, -1)
        _, recurrent = self.temporal(visual)
        state = self.state_encoder(robot_state.reshape(batch, -1))
        if self.language_mode == "hash":
            if language_features is None:
                raise ValueError("hash language mode requires language_features")
            language_input = language_features
        else:
            if language_tokens is None or language_mask is None or self.language_embedding is None:
                raise ValueError("token language mode requires tokens and mask")
            embedded = self.language_embedding(language_tokens)
            weights = language_mask.to(embedded.dtype)[..., None]
            language_input = (embedded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        language = self.language_encoder(language_input)
        context = self.context_fusion(torch.cat((recurrent[-1], state, language), dim=-1))
        if self.action_history_conditioning:
            if self.action_history_encoder is None or action_history is None:
                raise ValueError("action-history mode requires action_history")
            if action_history.shape != (batch, self.context_frames, self.action_dim):
                raise ValueError("action history shape mismatch")
            context = context + self.action_history_encoder(action_history.reshape(batch, -1))
        return context

    def predict_world(
        self, context: torch.Tensor, actions: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        value = context[:, None, :] + self.action_encoder(actions) + self.step_embedding[None]
        value, routes, balance, route_logits = self.dynamics(value)
        output = {
            "future_rgb": self.frame_decoder(value),
            "event_logits": self.event_head(value),
            "routes": routes,
            "route_balance": balance,
            "route_logits": route_logits,
        }
        policy_routes = self.policy_route_logits(context)
        if policy_routes is not None:
            output["policy_route_logits"] = policy_routes
        return output

    def policy_route_logits(self, context: torch.Tensor) -> torch.Tensor | None:
        if self.action_route_head is None:
            return None
        return self.action_route_head(context).reshape(
            context.shape[0], self.horizon, self.dynamics.expert_count
        )

    def action_context(self, context: torch.Tensor) -> torch.Tensor:
        logits = self.policy_route_logits(context)
        if logits is None:
            return context
        if self.action_route_projection is None:
            raise RuntimeError("action route projection is unavailable")
        routed = self.action_route_projection(logits.softmax(dim=-1).flatten(1))
        return context + routed

    def action_training_loss(
        self, context: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        return self.action_flow.training_loss(self.action_context(context), actions)

    def gripper_logits(self, context: torch.Tensor) -> torch.Tensor | None:
        if self.gripper_head is None:
            return None
        return self.gripper_head(self.action_context(context))

    def gripper_training_loss(
        self, context: torch.Tensor, raw_actions: torch.Tensor
    ) -> torch.Tensor:
        logits = self.gripper_logits(context)
        if logits is None:
            return context.new_zeros(())
        if raw_actions.shape[1:] != (self.horizon, self.action_flow.action_dim):
            raise ValueError("gripper supervision requires exact action shape")
        # LIBERO uses -1 for open and +1 for close.  Keep this binary event
        # outside the continuous flow objective so the rare transition timing
        # is not hidden by the six Cartesian dimensions.
        close_target = (raw_actions[..., 6] > 0).to(logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, close_target)

    @torch.no_grad()
    def sample_actions(self, context: torch.Tensor, steps: int = 12) -> torch.Tensor:
        routed_context = self.action_context(context)
        actions = self.action_flow.sample(routed_context, steps=steps)
        if self.gripper_head is not None:
            logits = self.gripper_head(routed_context)
            actions = actions.clone()
            actions[..., 6] = torch.where(
                logits > 0,
                torch.ones_like(logits),
                -torch.ones_like(logits),
            )
        return actions

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        context = self.encode_context(
            batch["context_rgb"],
            batch["robot_state"],
            batch.get("language_features"),
            batch.get("language_tokens"),
            batch.get("language_mask"),
            batch.get("context_wrist"),
            batch.get("action_history"),
        )
        actions = batch["future_actions"]
        output = self.predict_world(context, actions)
        output["action_flow_loss"] = self.action_training_loss(context, actions)
        output["context"] = context
        return output

    def parameter_counts(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        expert = sum(
            parameter.numel()
            for name, parameter in self.dynamics.named_parameters()
            if name.startswith("expert_")
        )
        active_expert = expert * self.dynamics.top_k // self.dynamics.expert_count
        return {"total": total, "estimated_active": total - expert + active_expert}

    def load_compatible_state_dict(
        self, state_dict: dict[str, torch.Tensor], strict: bool = True
    ):
        """Load either fused experts or the Phase-1/2 ModuleList layout."""

        state = dict(state_dict)
        legacy_key = "dynamics.experts.0.0.weight"
        if legacy_key in state:
            experts = self.dynamics.expert_count
            state["dynamics.expert_w1"] = torch.stack(
                [state.pop(f"dynamics.experts.{index}.0.weight") for index in range(experts)]
            )
            state["dynamics.expert_b1"] = torch.stack(
                [state.pop(f"dynamics.experts.{index}.0.bias") for index in range(experts)]
            )
            state["dynamics.expert_w2"] = torch.stack(
                [state.pop(f"dynamics.experts.{index}.2.weight") for index in range(experts)]
            )
            state["dynamics.expert_b2"] = torch.stack(
                [state.pop(f"dynamics.experts.{index}.2.bias") for index in range(experts)]
            )
        return self.load_state_dict(state, strict=strict)
