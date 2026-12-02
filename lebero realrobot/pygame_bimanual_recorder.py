"""中文 Pygame 双臂示教录制与动作回放控制台。

真实硬件示例：
  python pygame_bimanual_recorder.py --config config.json --execute

无硬件界面测试：
  python pygame_bimanual_recorder.py --config config.json --demo

录制模式：空格键请求停止运动并关闭两只从臂扭矩；关闭窗口也执行同样操作。
推理观测模式：--observe-inference，只读保存画面，不控制机械臂；关闭窗口不会停止推理。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pygame

from bimanual_recording import (
    CAMERA_ROLES,
    JOINTS,
    SIDES,
    BimanualHardware,
    CameraFrame,
    CameraHub,
    FakeBimanualHardware,
    TrajectoryWriter,
    list_recordings,
    load_trajectory,
    pose_distance,
    smoothstep,
    utc_now,
    validate_pose,
)


WINDOW = (1500, 920)
BACKGROUND = (241, 245, 249)
PANEL = (255, 255, 255)
INK = (28, 42, 56)
MUTED = (94, 109, 124)
BLUE = (42, 111, 219)
GREEN = (30, 153, 99)
RED = (214, 67, 67)
ORANGE = (224, 135, 45)
BORDER = (205, 214, 224)


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return pygame.font.Font(str(path), size)
    return pygame.font.SysFont("Microsoft YaHei UI", size, bold=bold)


@dataclass
class Button:
    rect: pygame.Rect
    label: str
    action: Callable[[], None]
    color: tuple[int, int, int] = BLUE
    enabled: Callable[[], bool] = lambda: True

    def draw(self, screen: pygame.Surface, font: pygame.font.Font, mouse: tuple[int, int]) -> None:
        active = self.enabled()
        color = self.color if active else (176, 184, 193)
        if active and self.rect.collidepoint(mouse):
            color = tuple(max(0, channel - 18) for channel in color)
        pygame.draw.rect(screen, color, self.rect, border_radius=8)
        text = font.render(self.label, True, (255, 255, 255))
        screen.blit(text, text.get_rect(center=self.rect.center))

    def click(self, position: tuple[int, int]) -> bool:
        if self.enabled() and self.rect.collidepoint(position):
            self.action()
            return True
        return False


class SyntheticCameraHub:
    def __init__(self, mapping: dict[str, int], width: int, height: int, fps: int) -> None:
        self.mapping = dict(mapping)
        self.width, self.height = width, height
        self.sequence = 0

    def start(self) -> None:
        return

    def snapshots(self, max_age_s: float | None = None) -> dict[str, CameraFrame]:
        self.sequence += 1
        now = time.monotonic()
        result = {}
        colors = {"front": (190, 220, 245), "left_wrist": (205, 238, 214), "right_wrist": (245, 221, 195)}
        for role in CAMERA_ROLES:
            frame = np.full((self.height, self.width, 3), colors[role], dtype=np.uint8)
            cv2.putText(frame, role, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 40, 50), 3)
            cv2.putText(frame, f"frame {self.sequence}", (30, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 40, 50), 2)
            result[role] = CameraFrame(frame, now, self.sequence)
        return result

    def swap_wrists(self) -> None:
        self.mapping["left_wrist"], self.mapping["right_wrist"] = self.mapping["right_wrist"], self.mapping["left_wrist"]

    def stop(self) -> None:
        return


class RecorderController:
    def __init__(
        self,
        hardware: Any,
        cameras: Any,
        data_root: Path,
        initial_pose_path: Path,
        settings_path: Path,
        record_fps: int,
        home_speed: float,
    ) -> None:
        self.hardware = hardware
        self.cameras = cameras
        self.data_root = Path(data_root)
        self.initial_pose_path = Path(initial_pose_path)
        self.settings_path = Path(settings_path)
        self.record_fps = int(record_fps)
        self.home_speed = float(home_speed)
        self.state = "未连接"
        self.status = "先检查三路相机画面，再连接硬件。"
        self.error = ""
        self.initial_pose: dict[str, dict[str, float]] | None = None
        self.writer: TrajectoryWriter | None = None
        self.record_started = 0.0
        self.last_record_sample = 0.0
        self.pending: tuple[str, Any] | None = None
        self.motion: dict[str, Any] | None = None
        self.replay: dict[str, Any] | None = None
        self.selected_folder: Path | None = None
        self.recordings: list[dict[str, Any]] = []
        self.latest_frames: dict[str, CameraFrame] = {}
        self.camera_errors: dict[str, str] = {}
        self.refresh_recordings()
        if self.initial_pose_path.is_file():
            self.initial_pose = validate_pose(json.loads(self.initial_pose_path.read_text(encoding="utf-8"))["pose"])

    @property
    def busy(self) -> bool:
        return self.state in {"回初始位", "录制中", "回放中"}

    def connect(self) -> None:
        if self.hardware.connected:
            return
        try:
            pose = self.hardware.connect()
            if self.initial_pose is None:
                self._save_initial(pose)
                self.status = "首次连接：已将当前双从臂位置保存为初始位。"
            else:
                self.status = "双主臂、双从臂已连接；电机尚未开启。"
            self.state = "就绪"
            self.error = ""
        except Exception as exc:
            self._fail(exc)

    def _save_initial(self, pose: dict[str, dict[str, float]]) -> None:
        pose = validate_pose(pose)
        payload = {"schema": "eiwam.bimanual-initial-pose.v1", "saved_at": utc_now(), "pose": pose}
        self.initial_pose_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.initial_pose = pose

    def set_current_as_initial(self) -> None:
        if self.busy or not self.hardware.connected:
            return
        try:
            self._save_initial(self.hardware.read_followers())
            self.status = "已把双从臂当前姿态更新为初始位。"
        except Exception as exc:
            self._fail(exc)

    def return_home(self, then: tuple[str, Any] | None = None) -> None:
        if not self.hardware.connected or self.initial_pose is None:
            self.status = "请先连接硬件并保存初始位。"
            return
        if self.state == "录制中":
            self.finish_recording()
        try:
            start = self.hardware.arm_followers()
            maximum = pose_distance(start, self.initial_pose)
            duration = max(0.5, maximum / max(1.0, self.home_speed))
            self.motion = {"start": start, "target": self.initial_pose, "began": time.monotonic(), "duration": duration}
            self.pending = then
            self.state = "回初始位"
            self.status = f"双从臂正在回初始位，预计 {duration:.1f} 秒。"
        except Exception as exc:
            self._fail(exc)

    def _start_record_now(self, name: str) -> None:
        self.hardware.start_teleop()
        metadata = {
            "schema": "eiwam.bimanual-trajectory.v1",
            "record_fps": self.record_fps,
            "joints": list(JOINTS),
            "sides": list(SIDES),
            "camera_mapping": dict(self.cameras.mapping),
            "initial_pose": self.initial_pose,
            "storage": "best-effort synchronized JPEGs; missing streams are marked per sample",
            "camera_policy": "best_effort",
        }
        self.writer = TrajectoryWriter(self.data_root, name, metadata, fps=self.record_fps)
        self.record_started = time.monotonic()
        self.last_record_sample = self.record_started - 1.0 / self.record_fps
        self.state = "录制中"
        missing = sorted(self.camera_errors)
        suffix = "" if not missing else f"；缺失相机不阻塞：{', '.join(missing)}"
        self.status = "录制中：使用双主臂示教；点击“完成录制”保存" + suffix + "。"

    def start_recording(self, name: str) -> None:
        if not self.hardware.connected or self.busy:
            return
        self.return_home(("record", name))

    def finish_recording(self) -> None:
        if self.state != "录制中" or self.writer is None:
            return
        duration = max(0.0, time.monotonic() - self.record_started)
        try:
            self.hardware.stop_teleop()
            folder = self.writer.close(completed=True, duration_s=duration)
            self.writer = None
            self.state = "就绪"
            self.status = f"已保存 {folder.name}：{duration:.1f} 秒。"
            self.refresh_recordings(select=folder)
        except Exception as exc:
            self.writer = None
            self._fail(exc)

    def start_replay(self) -> None:
        if self.selected_folder is None or self.busy or not self.hardware.connected:
            return
        try:
            metadata, samples = load_trajectory(self.selected_folder)
            self.return_home(("replay", {"metadata": metadata, "samples": samples, "folder": self.selected_folder}))
        except Exception as exc:
            self._fail(exc)

    def _start_replay_now(self, payload: dict[str, Any]) -> None:
        self.hardware.arm_followers()
        self.replay = {**payload, "began": time.monotonic(), "index": 0}
        self.state = "回放中"
        self.status = f"正在回放：{payload['folder'].name}"

    def stop_motion(self, *, release_torque: bool = True) -> None:
        if self.writer is not None:
            try:
                duration = max(0.0, time.monotonic() - self.record_started)
                self.writer.close(completed=False, duration_s=duration, note="stopped")
            except Exception:
                pass
            self.writer = None
        try:
            self.hardware.stop_teleop()
            if release_torque:
                self.hardware.disable_followers()
        finally:
            self.motion = None
            self.replay = None
            self.pending = None
            self.state = "就绪" if self.hardware.connected else "未连接"
            self.status = "运动已停止；双从臂扭矩已关闭。" if release_torque else "运动已停止。"

    def release_torque(self) -> None:
        self.stop_motion(release_torque=True)

    def refresh_recordings(self, select: Path | None = None) -> None:
        self.recordings = list_recordings(self.data_root)
        if select is not None:
            self.selected_folder = Path(select)
        elif self.selected_folder and not self.selected_folder.exists():
            self.selected_folder = None

    def select_recording(self, index: int) -> None:
        if 0 <= index < len(self.recordings):
            self.selected_folder = Path(self.recordings[index]["folder"])
            self.status = f"已选择：{self.selected_folder.name}"

    def swap_wrists(self) -> None:
        if self.state == "录制中":
            return
        self.cameras.swap_wrists()
        self.settings_path.write_text(
            json.dumps({"camera_mapping": self.cameras.mapping}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.status = f"已交换并保存腕部映射：左={self.cameras.mapping['left_wrist']}，右={self.cameras.mapping['right_wrist']}。"

    def _tick_home(self, now: float) -> None:
        assert self.motion is not None and self.initial_pose is not None
        ratio = (now - self.motion["began"]) / self.motion["duration"]
        blend = smoothstep(ratio)
        goals = {
            side: {
                joint: self.motion["start"][side][joint]
                + blend * (self.motion["target"][side][joint] - self.motion["start"][side][joint])
                for joint in JOINTS
            }
            for side in SIDES
        }
        self.hardware.write_goals(goals)
        if ratio >= 1.0:
            self.hardware.write_goals(self.initial_pose)
            pending = self.pending
            self.pending = None
            self.motion = None
            self.state = "就绪"
            self.status = "双从臂已回到初始位。"
            if pending:
                if pending[0] == "record":
                    self._start_record_now(str(pending[1]))
                elif pending[0] == "replay":
                    self._start_replay_now(pending[1])

    def _tick_record(self, now: float) -> None:
        if now - self.last_record_sample < 1.0 / self.record_fps:
            return
        assert self.writer is not None
        # Snapshot observations BEFORE reading followers and issuing this row's action.
        # Previous code took images after teleop, but labelled them with loop-start time.
        camera_snapshot_started = time.monotonic()
        if hasattr(self.cameras, "snapshots_partial"):
            frames, camera_errors = self.cameras.snapshots_partial(max_age_s=0.5)
        else:
            try:
                frames = self.cameras.snapshots(max_age_s=0.5)
                camera_errors = {}
            except Exception as exc:
                frames = {}
                camera_errors = {"unavailable": str(exc)}
        camera_snapshot_completed = time.monotonic()
        teleop_started = time.monotonic()
        sample = self.hardware.teleop_step()
        anchor = sample.get("follower_read_completed_monotonic", teleop_started)
        # A broken camera timestamp must not block the motor/other-camera recording.
        frames = dict(frames)
        camera_errors = dict(camera_errors)
        for role, frame in list(frames.items()):
            if frame.captured_monotonic > anchor:
                del frames[role]
                camera_errors[role] = "Frame timestamp is later than the pre-command state anchor"
        sample["t"] = anchor - self.record_started
        sample["sampled_monotonic"] = anchor
        sample["record_loop_started_monotonic"] = now
        sample["camera_snapshot_started_monotonic"] = camera_snapshot_started
        sample["camera_snapshot_completed_monotonic"] = camera_snapshot_completed
        sample["timestamp_semantics"] = (
            "pre_command_follower_read_completed_v2" if "follower_read_completed_monotonic" in sample
            else "pre_teleop_fallback_v2"
        )
        sample["camera_errors"] = camera_errors
        self.writer.add(sample, frames)
        self.last_record_sample = now
        for event in sample.get("events", []):
            self.status = f"录制中：{event}"

    def _tick_replay(self, now: float) -> None:
        assert self.replay is not None
        samples = self.replay["samples"]
        elapsed = now - self.replay["began"]
        index = self.replay["index"]
        while index + 1 < len(samples) and float(samples[index + 1]["t"]) <= elapsed:
            index += 1
        self.replay["index"] = index
        self.hardware.write_goals(validate_pose(samples[index]["follower_actual"]))
        if elapsed >= float(samples[-1]["t"]):
            name = self.replay["folder"].name
            self.replay = None
            self.state = "就绪"
            self.status = f"回放完成：{name}；当前保持末帧姿态。"

    def tick(self) -> None:
        if hasattr(self.cameras, "snapshots_partial"):
            frames, errors = self.cameras.snapshots_partial()
            self.latest_frames.update(frames)
            self.camera_errors = errors
            if errors:
                self.error = "相机：" + "；".join(f"{role}: {message}" for role, message in errors.items())
            elif self.error.startswith("相机："):
                self.error = ""
        else:
            try:
                self.latest_frames = self.cameras.snapshots()
                self.camera_errors = {}
            except Exception as exc:
                self.error = f"相机：{exc}"
        now = time.monotonic()
        try:
            if self.state == "回初始位":
                self._tick_home(now)
            elif self.state == "录制中":
                self._tick_record(now)
            elif self.state == "回放中":
                self._tick_replay(now)
        except Exception as exc:
            self._fail(exc)

    def _fail(self, exc: Exception) -> None:
        self.error = str(exc)
        try:
            self.stop_motion(release_torque=True)
        except Exception:
            pass
        self.state = "错误"
        self.status = "发生错误，已请求关闭双从臂扭矩。"

    def close(self) -> None:
        try:
            self.stop_motion(release_torque=True)
        finally:
            self.hardware.close()
            self.cameras.stop()


class App:
    def __init__(self, controller: RecorderController, recovery_config: Path | None = None) -> None:
        pygame.init()
        pygame.display.set_caption("EI-WAM 双臂示教录制与回放")
        self.screen = pygame.display.set_mode(WINDOW)
        self.clock = pygame.time.Clock()
        self.controller = controller
        self.title_font = load_font(28, bold=True)
        self.font = load_font(18)
        self.small = load_font(15)
        self.name_text = ""
        self.name_active = False
        self.list_offset = 0
        self.recovery_config = recovery_config
        self.recovery_process = None
        self.recovery_started = 0.
        self.recovery_message = ''
        self.buttons = self._buttons()
        for button in self.buttons:
            prior_enabled = button.enabled
            button.enabled = lambda check=prior_enabled: self.recovery_process is None and check()
        self.buttons.append(Button(pygame.Rect(820, 590, 275, 46), '故障复核并解锁',
                                   self._start_recovery, ORANGE, self._recovery_available))

    def _recovery_available(self) -> bool:
        return (self.recovery_config is not None and self.recovery_process is None
                and not self.controller.hardware.connected and not self.controller.busy)

    def _start_recovery(self) -> None:
        if not self._recovery_available():
            return
        try:
            self.recovery_process = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name('robot_fault_recovery.py')),
                 '--config', str(self.recovery_config.resolve())],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.recovery_started = time.monotonic()
            self.controller.error = '正在只读复核双从臂扭矩；不发送运动指令。'
            self.recovery_message = self.controller.error
        except OSError as exc:
            self.controller.error = '无法启动复核：' + str(exc)
            self.recovery_message = self.controller.error

    def _poll_recovery(self) -> None:
        child = self.recovery_process
        if child is None:
            return
        if child.poll() is None:
            if time.monotonic() - self.recovery_started <= 15:
                return
            child.kill()
            child.communicate()
            self.recovery_process = None
            self.controller.error = '复核超时；未确认解锁，请检查串口和电源。'
            self.recovery_message = self.controller.error
            return
        output, _ = child.communicate()
        self.recovery_process = None
        try:
            result = json.loads(output)
            if child.returncode != 0:
                self.controller.error = '未解锁：' + result.get('error', '复核失败')
            else:
                self.controller.error = ('复核通过，本次故障已解锁；未启动运动。'
                                         if result.get('unlocked') else '当前没有故障锁，无需解锁。')
        except ValueError:
            self.controller.error = '复核结果不可读；不能确认解锁，请检查故障状态。'
        self.recovery_message = self.controller.error

    def _buttons(self) -> list[Button]:
        x, y, w, h, gap = 25, 590, 185, 46, 12
        if getattr(self.controller, 'observation_only', False):
            return [Button(pygame.Rect(x, y, 370, h), '推理观测模式（不控制硬件）',
                           lambda: None, BLUE, lambda: False)]
        return [
            Button(pygame.Rect(x, y, w, h), "连接硬件", self.controller.connect, BLUE, lambda: not self.controller.hardware.connected),
            Button(pygame.Rect(x + (w + gap), y, w, h), "双臂回初始位", self.controller.return_home, GREEN, lambda: self.controller.hardware.connected and not self.controller.busy),
            Button(pygame.Rect(x + 2 * (w + gap), y, w, h), "开始录制", lambda: self.controller.start_recording(self.name_text), RED, lambda: self.controller.hardware.connected and not self.controller.busy),
            Button(pygame.Rect(x + 3 * (w + gap), y, w, h), "完成录制", self.controller.finish_recording, ORANGE, lambda: self.controller.state == "录制中"),
            Button(pygame.Rect(x, y + h + gap, w, h), "回放选中轨迹", self.controller.start_replay, BLUE, lambda: self.controller.selected_folder is not None and self.controller.hardware.connected and not self.controller.busy),
            Button(pygame.Rect(x + (w + gap), y + h + gap, w, h), "设置当前为初始位", self.controller.set_current_as_initial, ORANGE, lambda: self.controller.hardware.connected and not self.controller.busy),
            Button(pygame.Rect(x + 2 * (w + gap), y + h + gap, w, h), "交换左右腕相机", self.controller.swap_wrists, BLUE, lambda: self.controller.state != "录制中"),
            Button(pygame.Rect(x + 3 * (w + gap), y + h + gap, w, h), "停止并关闭扭矩", self.controller.release_torque, RED),
        ]

    @staticmethod
    def _frame_surface(frame: np.ndarray, size: tuple[int, int]) -> pygame.Surface:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        return pygame.image.frombuffer(rgb.tobytes(), size, "RGB")

    def _draw_camera(self, role: str, rect: pygame.Rect, label: str) -> None:
        pygame.draw.rect(self.screen, PANEL, rect, border_radius=10)
        pygame.draw.rect(self.screen, BORDER, rect, 1, border_radius=10)
        frame_rect = pygame.Rect(rect.x + 8, rect.y + 36, rect.w - 16, rect.h - 44)
        sample = self.controller.latest_frames.get(role)
        if sample is not None:
            if getattr(self.controller, 'observation_only', False):
                height, width = sample.frame.shape[:2]
                scale = min(frame_rect.w / width, frame_rect.h / height)
                size = (max(1, int(width * scale)), max(1, int(height * scale)))
                target = pygame.Rect(0, 0, *size)
                target.center = frame_rect.center
                self.screen.blit(self._frame_surface(sample.frame, size), target)
            else:
                self.screen.blit(self._frame_surface(sample.frame, frame_rect.size), frame_rect)
        else:
            pygame.draw.rect(self.screen, (220, 226, 232), frame_rect)
            detail = self.controller.camera_errors.get(role, "等待相机画面")
            if len(detail) > 42:
                detail = detail[:39] + "..."
            message = self.font.render(detail, True, RED if role in self.controller.camera_errors else MUTED)
            self.screen.blit(message, message.get_rect(center=frame_rect.center))
        focus_score = getattr(sample, "focus_score", None) if sample is not None else None
        focus_text = "" if focus_score is None else f"  清晰度 {focus_score:.0f}"
        focus_threshold = float(getattr(self.controller.cameras, "minimum_focus_scores", {}).get(role, 0.0))
        title_color = RED if focus_score is not None and focus_threshold > 0 and focus_score < focus_threshold else INK
        title = self.font.render(
            f"{label}  (index {self.controller.cameras.mapping[role]}){focus_text}",
            True,
            title_color,
        )
        self.screen.blit(title, (rect.x + 12, rect.y + 7))

    def _draw(self) -> None:
        self.screen.fill(BACKGROUND)
        self.screen.blit(self.title_font.render("EI-WAM 双臂示教录制与动作回放", True, INK), (24, 18))
        state_color = RED if self.controller.state in {"录制中", "错误"} else GREEN
        state = self.font.render(f"状态：{self.controller.state}", True, state_color)
        self.screen.blit(state, (1180, 24))
        camera_y = 65
        camera_w, camera_h = 455, 500
        observing = getattr(self.controller, 'observation_only', False)
        if observing:
            self._draw_camera('front', pygame.Rect(25, camera_y, 1389, camera_h),
                              '全局相机 / ' + self.controller.frame_status)
        else:
            self._draw_camera("front", pygame.Rect(25, camera_y, camera_w, camera_h), "全局相机")
            self._draw_camera("left_wrist", pygame.Rect(492, camera_y, camera_w, camera_h), "左腕相机")
            self._draw_camera("right_wrist", pygame.Rect(959, camera_y, camera_w, camera_h), "右腕相机")

        name_rect = pygame.Rect(1110, 590, 304, 46)
        pygame.draw.rect(self.screen, PANEL, name_rect, border_radius=8)
        pygame.draw.rect(self.screen, BLUE if self.name_active else BORDER, name_rect, 2, border_radius=8)
        value = self.name_text or "轨迹名称（留空自动命名）"
        self.screen.blit(self.font.render(value, True, INK if self.name_text else MUTED), (name_rect.x + 12, name_rect.y + 11))

        mouse = pygame.mouse.get_pos()
        for button in self.buttons:
            button.draw(self.screen, self.font, mouse)

        status_rect = pygame.Rect(25, 705, 760, 180)
        pygame.draw.rect(self.screen, PANEL, status_rect, border_radius=10)
        pygame.draw.rect(self.screen, BORDER, status_rect, 1, border_radius=10)
        lines = [
            self.controller.status,
            f"录制目录：{self.controller.data_root}",
            "快捷键：H回初始位  R开始录制  F完成录制  P回放  空格急停/关扭矩",
            "录制保证：每个控制采样对应全局、左腕、右腕三张独立JPEG。",
        ]
        if observing:
            lines = [self.controller.status, '从推理录制目录读取；写入时间不等于相机曝光时间。',
                     '停止推理：在推理终端按 Ctrl+C；关闭本窗口不会停止机械臂。',
                     '超过 1 秒未更新会隐藏旧图；录制、回放、回初始位在本模式禁用。']
        if self.recovery_message:
            lines[1] = '故障恢复：' + self.recovery_message
        if self.controller.error:
            lines.append("错误：" + self.controller.error)
        for index, line in enumerate(lines):
            color = RED if line.startswith("错误") else (INK if index == 0 else MUTED)
            self.screen.blit(self.small.render(line[:108], True, color), (status_rect.x + 14, status_rect.y + 14 + 30 * index))

        list_rect = pygame.Rect(805, 650, 609, 235)
        pygame.draw.rect(self.screen, PANEL, list_rect, border_radius=10)
        pygame.draw.rect(self.screen, BORDER, list_rect, 1, border_radius=10)
        self.screen.blit(self.font.render("已保存轨迹（点击选择）", True, INK), (list_rect.x + 12, list_rect.y + 10))
        visible = self.controller.recordings[self.list_offset : self.list_offset + 6]
        for row, item in enumerate(visible):
            index = row + self.list_offset
            rect = pygame.Rect(list_rect.x + 8, list_rect.y + 42 + row * 30, list_rect.w - 16, 27)
            selected = self.controller.selected_folder == Path(item["folder"])
            pygame.draw.rect(self.screen, (220, 235, 252) if selected else (248, 250, 252), rect, border_radius=5)
            label = f"{index + 1:02d}  {item.get('name', Path(item['folder']).name)}   {item.get('duration_s', 0):.1f}s   {item.get('sample_count', 0)}帧"
            self.screen.blit(self.small.render(label, True, INK), (rect.x + 8, rect.y + 4))
        pygame.display.flip()

    def _list_click(self, pos: tuple[int, int]) -> bool:
        list_rect = pygame.Rect(805, 650, 609, 235)
        if not list_rect.collidepoint(pos):
            return False
        row = (pos[1] - (list_rect.y + 42)) // 30
        index = self.list_offset + row
        if 0 <= row < 6:
            self.controller.select_recording(index)
            return True
        return False

    def run(self) -> None:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self.name_active = pygame.Rect(1110, 590, 304, 46).collidepoint(event.pos)
                    if not any(button.click(event.pos) for button in self.buttons):
                        self._list_click(event.pos)
                elif event.type == pygame.MOUSEWHEEL:
                    maximum = max(0, len(self.controller.recordings) - 6)
                    self.list_offset = max(0, min(maximum, self.list_offset - event.y))
                elif event.type == pygame.KEYDOWN:
                    if self.recovery_process is not None or getattr(self.controller, 'observation_only', False):
                        continue
                    if self.name_active:
                        if event.key == pygame.K_BACKSPACE:
                            self.name_text = self.name_text[:-1]
                        elif event.key in (pygame.K_RETURN, pygame.K_ESCAPE):
                            self.name_active = False
                        elif event.unicode.isprintable() and len(self.name_text) < 64:
                            self.name_text += event.unicode
                    elif event.key == pygame.K_SPACE:
                        self.controller.release_torque()
                    elif event.key == pygame.K_h:
                        self.controller.return_home()
                    elif event.key == pygame.K_r:
                        self.controller.start_recording(self.name_text)
                    elif event.key == pygame.K_f:
                        self.controller.finish_recording()
                    elif event.key == pygame.K_p:
                        self.controller.start_replay()
            self.controller.tick()
            self._poll_recovery()
            self._draw()
            self.clock.tick(30)
        if self.recovery_process is not None:
            self.recovery_process.kill()
            self.recovery_process.communicate()
        self.controller.close()
        pygame.quit()


def camera_mapping(config: dict[str, Any], settings_path: Path, args: argparse.Namespace) -> dict[str, int]:
    mapping: dict[str, Any] = {}
    mapping.update({key: value for key, value in config.get("cameras", {}).items() if value is not None})
    if settings_path.is_file():
        try:
            mapping.update(json.loads(settings_path.read_text(encoding="utf-8")).get("camera_mapping", {}))
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    overrides = {
        "front": args.front_camera,
        "left_wrist": args.left_wrist_camera,
        "right_wrist": args.right_wrist_camera,
    }
    mapping.update({key: value for key, value in overrides.items() if value is not None})
    # OpenCV indices can change after a USB reconnect.  These defaults match
    # the latest verified enumeration; config/settings/CLI remain authoritative.
    defaults = {"front": 2, "left_wrist": 3, "right_wrist": 1}
    for role, index in defaults.items():
        mapping.setdefault(role, index)
    mapping = {role: int(mapping[role]) for role in CAMERA_ROLES}
    if len(set(mapping.values())) != 3:
        raise ValueError(f"Camera indices must be distinct: {mapping}")
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path('config.json'))
    parser.add_argument('--observe-inference', nargs='?', const='latest',
                        help='Read-only global-camera view: latest or an inference output directory')
    parser.add_argument('--inference-root', type=Path,
                        default=Path(__file__).resolve().parent / 'probe_output')
    parser.add_argument("--data-dir", type=Path, default=Path("recordings"))
    parser.add_argument("--initial-pose", type=Path, default=Path("initial_pose.json"))
    parser.add_argument("--settings", type=Path, default=Path("recorder_settings.json"))
    parser.add_argument("--record-fps", type=int, default=15)
    parser.add_argument("--home-speed", type=float, default=25.0, help="Normalized units per second")
    parser.add_argument("--front-camera", type=int)
    parser.add_argument("--left-wrist-camera", type=int)
    parser.add_argument("--right-wrist-camera", type=int)
    parser.add_argument("--execute", action="store_true", help="Enable real hardware connection and motion")
    parser.add_argument("--demo", action="store_true", help="Run with synthetic cameras and fake motors")
    args = parser.parse_args()
    if args.observe_inference is not None:
        if args.execute or args.demo:
            parser.error('--observe-inference cannot be combined with --execute or --demo')
        from inference_recording_observer import InferenceObservationController
        cv2.setNumThreads(1)
        run = None if args.observe_inference == 'latest' else args.observe_inference
        App(InferenceObservationController(args.inference_root, run), args.config).run()
        return
    if args.execute == args.demo:
        parser.error("Choose exactly one of --execute or --demo")
    if not 5 <= args.record_fps <= 30:
        parser.error("--record-fps must be in [5, 30]")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    mapping = camera_mapping(config, args.settings, args)
    if args.demo:
        hardware = FakeBimanualHardware()
        cameras = SyntheticCameraHub(mapping, int(config.get("width", 640)), int(config.get("height", 480)), args.record_fps)
    else:
        hardware = BimanualHardware(config)
        cameras = CameraHub(
            mapping,
            int(config.get("width", 640)),
            int(config.get("height", 480)),
            int(config.get("fps", 30)),
            profiles=config.get("camera_profiles", {}),
        )
    cameras.start()
    controller = RecorderController(
        hardware,
        cameras,
        args.data_dir,
        args.initial_pose,
        args.settings,
        args.record_fps,
        args.home_speed,
    )
    App(controller, args.config if args.execute else None).run()


if __name__ == "__main__":
    main()
