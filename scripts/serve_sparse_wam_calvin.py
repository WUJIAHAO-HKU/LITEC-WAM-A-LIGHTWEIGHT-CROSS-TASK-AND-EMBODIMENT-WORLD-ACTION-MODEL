#!/usr/bin/env python3
"""Serve a SparseRoute-WAM checkpoint to the official CALVIN evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sparseroute_wam.data import InstructionTokenizer
from sparseroute_wam.models import SparseRouteWAM
from sparseroute_wam.utils import GPUMemoryGuard


BRIDGE_DIR = Path(os.environ["WAM_CALVIN_BRIDGE_DIR"]).resolve()
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))
from protocol import recv_message, send_message  # noqa: E402


def quaternion_xyzw_to_euler(value: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in value)
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return np.asarray([roll, pitch, yaw], dtype=np.float32)


class CalvinWAMPolicy:
    def __init__(self, checkpoint_path: Path, manifest_path: Path, device: torch.device, flow_steps: int) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = checkpoint["model_config"]
        if int(config.get("state_dim", -1)) != 15 or not bool(config.get("use_wrist", False)):
            raise ValueError("CALVIN server requires a dual-view state_dim=15 checkpoint")
        self.model = SparseRouteWAM(
            context_frames=int(config["context_frames"]), horizon=int(config["horizon"]),
            state_dim=15, action_dim=int(config["action_dim"]), hidden=int(config["hidden"]),
            experts=int(config["experts"]), top_k=int(config["top_k"]),
            capacity_factor=float(config.get("capacity_factor", 3.0)),
            dispatch_mode=str(config.get("dispatch_mode", "dense_reference")),
            language_mode=str(config.get("language_mode", "tokens")),
            language_vocab_size=config.get("language_vocab_size"), use_wrist=True,
            action_route_conditioning=bool(config.get("action_route_conditioning", False)),
        ).to(device)
        incompatible = self.model.load_compatible_state_dict(checkpoint["model"], strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError("checkpoint strict load failed")
        self.model.eval()
        self.device = device
        self.flow_steps = int(flow_steps)
        self.context_frames = int(config["context_frames"])
        self.tokenizer = InstructionTokenizer.from_dict(manifest["language_contract"])
        stats = manifest["action_stats"]["train"]
        self.mean = np.asarray(stats["continuous_mean"], dtype=np.float32)
        self.std = np.asarray(stats["continuous_std"], dtype=np.float32)
        self.minimum = np.asarray(stats["continuous_min"], dtype=np.float32)
        self.maximum = np.asarray(stats["continuous_max"], dtype=np.float32)
        self.head: deque[torch.Tensor] = deque(maxlen=self.context_frames)
        self.wrist: deque[torch.Tensor] = deque(maxlen=self.context_frames)
        self.state: deque[torch.Tensor] = deque(maxlen=self.context_frames)
        self.instruction = ""
        self.task_id = ""
        self.last_gripper_action = 1.0
        self.action_calls = 0
        self.checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    def reset(self, instruction: str, task_id: str) -> dict:
        self.head.clear(); self.wrist.clear(); self.state.clear()
        self.instruction = str(instruction); self.task_id = str(task_id)
        self.last_gripper_action = 1.0; self.action_calls = 0
        seed_payload = f"{self.task_id}|{self.instruction}".encode()
        seed = int.from_bytes(hashlib.sha256(seed_payload).digest()[:4], "little")
        torch.manual_seed(seed)
        if self.device.type == "cuda": torch.cuda.manual_seed_all(seed)
        return {"ok": True, "seed": seed}

    def _image(self, array: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.array(array, copy=True, order="C")).to(self.device)
        tensor = tensor.permute(2, 0, 1).float() / 127.5 - 1.0
        if tensor.shape[-2:] != (64, 64):
            tensor = F.interpolate(tensor[None], size=(64, 64), mode="bilinear", align_corners=False)[0]
        return tensor

    def act(self, payload: dict, images: dict[str, np.ndarray]) -> dict:
        if "focus" not in images or "wrist" not in images:
            raise ValueError("CALVIN dual-view policy requires focus and wrist images")
        joints = np.asarray(payload.get("joint"), dtype=np.float32)
        ee_pose = np.asarray(payload.get("ee_pose"), dtype=np.float32)
        width = float(payload.get("gripper"))
        if joints.shape != (7,) or ee_pose.shape != (7,) or not np.isfinite(width):
            raise ValueError("invalid CALVIN proprioception")
        robot = np.concatenate(
            (ee_pose[:3], quaternion_xyzw_to_euler(ee_pose[3:]), [width], joints, [self.last_gripper_action])
        ).astype(np.float32)
        self.head.append(self._image(images["focus"]))
        self.wrist.append(self._image(images["wrist"]))
        self.state.append(torch.from_numpy(robot).to(self.device))
        head = list(self.head); wrist = list(self.wrist); state = list(self.state)
        while len(head) < self.context_frames:
            head.insert(0, head[0]); wrist.insert(0, wrist[0]); state.insert(0, state[0])
        instruction = str(payload.get("instruction") or self.instruction)
        ids, mask = self.tokenizer.encode(instruction)
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            context = self.model.encode_context(
                torch.stack(head)[None], torch.stack(state)[None], None,
                torch.from_numpy(ids)[None].to(self.device),
                torch.from_numpy(mask)[None].to(self.device),
                torch.stack(wrist)[None],
            )
            normalized = self.model.sample_actions(context, steps=self.flow_steps)[0, 0].float().cpu().numpy()
        action = normalized.copy()
        action[:6] = np.clip(normalized[:6] * self.std + self.mean, self.minimum, self.maximum)
        action[6] = -1.0 if normalized[6] < 0.0 else 1.0
        self.last_gripper_action = float(action[6])
        self.action_calls += 1
        return {"ok": True, "action": action.tolist(), "action_call": self.action_calls}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=12750)
    parser.add_argument("--flow-steps", type=int, default=8)
    parser.add_argument("--memory-cap-gib", type=float, default=50.0)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = GPUMemoryGuard(
        cap_gib=args.memory_cap_gib,
        warning_gib=min(48.0, args.memory_cap_gib - 1.0),
    )
    guard.configure()
    policy = CalvinWAMPolicy(args.checkpoint.resolve(), args.manifest.resolve(), device, args.flow_steps)
    memory = guard.check("server_ready")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port)); server.listen(1)
    print(json.dumps({
        "ok": True, "ready": True, "benchmark": "calvin", "action_dim": 7,
        "checkpoint_sha256": policy.checkpoint_sha256, "flow_steps": args.flow_steps,
        "memory": memory,
    }), flush=True)
    while True:
        connection, _ = server.accept()
        with connection:
            while True:
                try: payload, images = recv_message(connection)
                except ConnectionError: break
                try:
                    command = payload.get("cmd")
                    if command == "ping":
                        response = {
                            "ok": True, "ready": True, "benchmark": "calvin", "action_dim": 7,
                            "checkpoint_sha256": policy.checkpoint_sha256,
                            "flow_steps": args.flow_steps, "model_dir": str(args.checkpoint.resolve()),
                        }
                    elif command == "reset":
                        response = policy.reset(payload.get("instruction", ""), payload.get("task_id", ""))
                    elif command == "act": response = policy.act(payload, images)
                    else: response = {"ok": False, "error": f"unknown command: {command}"}
                except Exception as exc:
                    response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                send_message(connection, response)


if __name__ == "__main__":
    main()
