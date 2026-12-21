import json
import math
import tempfile
import time
import unittest
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np

from bimanual_recording import (
    CAMERA_ROLES,
    CameraFrame,
    TrajectoryWriter,
    list_recordings,
    load_trajectory,
    pose_distance,
    safe_name,
    smoothstep,
    validate_pose,
)
from safe_relative_joint import JOINTS
from pygame_bimanual_recorder import RecorderController


class TestCameraHub:
    def __init__(self, mapping: dict, width: int, height: int, fps: int) -> None:
        self.mapping = dict(mapping)
        self.width, self.height = width, height
        self.sequence = 0

    def start(self) -> None:
        return

    def snapshots(self, max_age_s=None) -> dict:
        self.sequence += 1
        now = time.monotonic()
        colors = {"front": (190, 220, 245), "left_wrist": (205, 238, 214), "right_wrist": (245, 221, 195)}
        result = {}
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


class TestHardware:
    def __init__(self) -> None:
        self.connected = False
        self.followers_armed = False
        self.pose = {side: {joint: 50.0 if joint == "gripper" else 0.0 for joint in JOINTS} for side in ("left", "right")}
        self._start = time.monotonic()

    def connect(self):
        self.connected = True
        return self.read_followers()

    def read_followers(self):
        return validate_pose(json.loads(json.dumps(self.pose)))

    def read_leaders(self):
        elapsed = time.monotonic() - self._start
        result = self.read_followers()
        result["left"]["shoulder_pan"] = 15.0 * math.sin(elapsed)
        result["right"]["shoulder_pan"] = -15.0 * math.sin(elapsed)
        return result

    def arm_followers(self):
        self.followers_armed = True
        return self.read_followers()

    def write_goals(self, goals) -> None:
        self.followers_armed = True
        self.pose = validate_pose(goals)

    def start_teleop(self) -> None:
        self.arm_followers()

    def teleop_step(self):
        leaders = self.read_leaders()
        self.pose = leaders
        return leaders

    def stop_teleop(self) -> None:
        return

    def disable_followers(self) -> None:
        self.followers_armed = False

    def close(self) -> None:
        self.disable_followers()
        self.connected = False


def pose(offset: float = 0.0):
    return {
        side: {joint: (50.0 if joint == "gripper" else 0.0) + offset for joint in JOINTS}
        for side in ("left", "right")
    }


class BimanualRecordingTest(unittest.TestCase):
    def test_record_snapshots_precede_command_and_use_state_time(self):
        calls=[];saved=[]
        class Cameras:
            def snapshots_partial(self,**kwargs):
                calls.append('camera')
                return {'front':CameraFrame(np.zeros((4,4,3),dtype=np.uint8),10.,1)},{}
        class Hardware:
            def teleop_step(self):
                calls.append('teleop')
                return dict(follower_actual=pose(),follower_goal=pose(),events=[],follower_read_completed_monotonic=10.1)
        controller=SimpleNamespace(last_record_sample=0.,record_fps=10,record_started=9.,
            cameras=Cameras(),hardware=Hardware(),writer=SimpleNamespace(add=lambda s,f:saved.append((s,f))))
        RecorderController._tick_record(controller,10.)
        self.assertEqual(calls,['camera','teleop'])
        self.assertEqual(saved[0][0]['sampled_monotonic'],10.1)
        self.assertAlmostEqual(saved[0][0]['t'],1.1)
        self.assertIn('front',saved[0][1])

    def test_future_camera_frame_dropped_without_blocking_other_data(self):
        saved=[];frame=np.zeros((4,4,3),dtype=np.uint8)
        cameras=SimpleNamespace(snapshots_partial=lambda **kwargs:({'front':CameraFrame(frame,11.,1),
            'right_wrist':CameraFrame(frame,9.9,1)},{}))
        hardware=SimpleNamespace(teleop_step=lambda:dict(follower_actual=pose(),follower_goal=pose(),events=[],
            follower_read_completed_monotonic=10.1))
        controller=SimpleNamespace(last_record_sample=0.,record_fps=10,record_started=9.,cameras=cameras,
            hardware=hardware,writer=SimpleNamespace(add=lambda s,f:saved.append((s,f))))
        RecorderController._tick_record(controller,10.)
        self.assertNotIn('front',saved[0][1]);self.assertIn('right_wrist',saved[0][1])
        self.assertIn('front',saved[0][0]['camera_errors'])
        self.assertEqual(saved[0][0]['follower_goal'],pose())

    def test_helpers(self):
        self.assertEqual(safe_name("  pick tissue #1  "), "pick_tissue__1")
        self.assertEqual(smoothstep(-1), 0)
        self.assertEqual(smoothstep(2), 1)
        self.assertAlmostEqual(smoothstep(0.5), 0.5)
        self.assertAlmostEqual(pose_distance(pose(0), pose(3)), 3)

    def test_writer_roundtrip_keeps_every_camera_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            writer = TrajectoryWriter(root, "episode one", {"task": "test"}, fps=10)
            for index in range(3):
                sample = {
                    "t": index * 0.1,
                    "leader_actual": pose(index),
                    "follower_actual": pose(index),
                    "follower_goal": pose(index),
                    "events": [],
                }
                frames = {
                    role: CameraFrame(
                        np.full((24, 32, 3), 20 + index, dtype=np.uint8),
                        captured_monotonic=100.0 + index,
                        sequence=index + 1,
                    )
                    for role in CAMERA_ROLES
                }
                writer.add(sample, frames)
            folder = writer.close(completed=True, duration_s=0.2)
            metadata, samples = load_trajectory(folder)
            self.assertTrue(metadata["complete"])
            self.assertEqual(metadata["sample_count"], 3)
            self.assertEqual(len(samples), 3)
            for index, sample in enumerate(samples):
                for role in CAMERA_ROLES:
                    image = folder / sample["images"][role]
                    self.assertTrue(image.is_file())
                    self.assertIsNotNone(cv2.imdecode(np.frombuffer(image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR))
                    self.assertEqual(sample["camera"][role]["sequence"], index + 1)
            catalog = list_recordings(root)
            self.assertEqual(len(catalog), 1)
            self.assertEqual(catalog[0]["sample_count"], 3)

    def test_incomplete_recording_is_not_listed_or_replayed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            writer = TrajectoryWriter(root, "stopped", {"task": "test"}, fps=10)
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            writer.add(
                {"t": 0.0, "follower_actual": pose(), "follower_goal": pose()},
                {role: CameraFrame(frame, 1.0, 1) for role in CAMERA_ROLES},
            )
            folder = writer.close(completed=False, duration_s=0.0)
            self.assertEqual(list_recordings(root), [])
            with self.assertRaises(ValueError):
                load_trajectory(folder)

    def test_missing_camera_does_not_block_recording_or_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            writer = TrajectoryWriter(root, "partial cameras", {"task": "test"}, fps=10)
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            for index in range(2):
                writer.add(
                    {
                        "t": index * 0.1,
                        "follower_actual": pose(),
                        "follower_goal": pose(),
                        "camera_errors": {"front": "offline"},
                    },
                    {
                        "left_wrist": CameraFrame(frame, 1.0 + index, index + 1),
                        "right_wrist": CameraFrame(frame, 1.0 + index, index + 1),
                    },
                )
            folder = writer.close(completed=True, duration_s=0.1)
            metadata, samples = load_trajectory(folder)
            self.assertEqual(metadata["camera_frame_counts"]["front"], 0)
            self.assertIn("front", metadata["camera_incomplete_roles"])
            self.assertEqual(samples[0]["missing_cameras"], ["front"])
            self.assertNotIn("front", samples[0]["images"])

    def test_controller_records_and_replays(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hardware = TestHardware()
            cameras = TestCameraHub({"front": 1, "left_wrist": 2, "right_wrist": 3}, 64, 48, 10)
            cameras.start()
            controller = RecorderController(
                hardware,
                cameras,
                root / "recordings",
                root / "initial_pose.json",
                root / "settings.json",
                record_fps=10,
                home_speed=1000,
            )
            try:
                controller.connect()
                controller.start_recording("demo")
                deadline = time.monotonic() + 1.1
                while time.monotonic() < deadline:
                    controller.tick()
                    time.sleep(0.02)
                self.assertEqual(controller.state, "录制中")
                controller.finish_recording()
                self.assertEqual(len(controller.recordings), 1)
                self.assertGreaterEqual(controller.recordings[0]["sample_count"], 3)
                controller.select_recording(0)
                controller.start_replay()
                deadline = time.monotonic() + 2.0
                while controller.busy and time.monotonic() < deadline:
                    controller.tick()
                    time.sleep(0.02)
                self.assertEqual(controller.state, "就绪")
                self.assertIn("回放完成", controller.status)
            finally:
                controller.close()


if __name__ == "__main__":
    unittest.main()
