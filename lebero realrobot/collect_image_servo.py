"""Bounded, single-arm, non-contact LOCAL image calibration; never grasps.

Default is camera/encoder preview only. --execute additionally waits for `start`
on stdin before enabling the five arm motors at their current measured targets.
The gripper and the other arm are never enabled. A new camera session invalidates
the fitted mapping for control. Preserve raw calibration images, not task scores.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import time
import uuid

import cv2
import numpy as np

from image_servo_calibration import ARM_JOINTS, fit_calibration


def schedule():
    train = [(v, 0.) for v in (1.2, -1.2, .8, -.8)]
    train += [(0., v) for v in (1.2, -1.2, .8, -.8)]
    validation = [(1., 0.), (-1., 0.), (0., 1.), (0., -1.)]
    return [(s, p) for s, ps in (("train", train), ("validation", validation)) for p in ps]


class PatchLocator:
    """Track one stationary textured landmark, never a full-object pose."""
    def __init__(self, image, roi):
        x, y, w, h = roi
        if min(w, h) < 16 or min(x, y) < 0 or x+w > image.shape[1] or y+h > image.shape[0]:
            raise ValueError("Invalid landmark ROI")
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.patch = self.gray[y:y+h, x:x+w].copy()
        if self.patch.std() < 8:
            raise ValueError("Untextured landmark")
        self.roi = (x, y, w, h)
        mask = np.zeros_like(self.gray)
        mask[y:y+h, x:x+w] = 255
        self.points = cv2.goodFeaturesToTrack(self.gray, 100, .02, 4, mask=mask)
        if self.points is None or len(self.points) < 12:
            raise ValueError("Insufficient landmark corners")

    def locate(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if gray.shape != self.gray.shape:
            raise RuntimeError("Camera resolution changed")
        x, y, w, h = self.roi
        # Always match to the initial image, avoiding incremental drift. Permit
        # camera-induced rotation; reject occlusion by forward/backward tracking,
        # RANSAC support, reprojection error and a warped appearance check.
        new, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, winSize=(21,21), maxLevel=3)
        if new is None:
            raise RuntimeError("Landmark flow failed")
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, new, None, winSize=(21,21), maxLevel=3)
        if back is None:
            raise RuntimeError("Landmark reverse flow failed")
        keep = (status.ravel() != 0) & (reverse.ravel() != 0)
        keep &= np.linalg.norm(back[:,0]-self.points[:,0], axis=1) < .8
        keep &= np.linalg.norm(new[:,0]-self.points[:,0], axis=1) < 45
        if keep.sum() < max(10, .7*len(keep)):
            raise RuntimeError("Landmark lost: insufficient consistent corners")
        old, new = self.points[keep,0], new[keep,0]
        matrix, inliers = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC, ransacReprojThreshold=1.2)
        if matrix is None or inliers.sum() < max(10, .8*len(old)):
            raise RuntimeError("Landmark lost: inconsistent geometry")
        scale = np.linalg.norm(matrix[0,:2])
        if not .9 <= scale <= 1.1 or abs(np.degrees(np.arctan2(matrix[1,0],matrix[0,0]))) > 10:
            raise RuntimeError("Landmark transform outside local motion")
        aligned = cv2.warpAffine(gray, matrix, self.gray.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        patch = aligned[y:y+h, x:x+w]
        score = float(cv2.matchTemplate(patch, self.patch, cv2.TM_CCOEFF_NORMED)[0,0])
        if not np.isfinite(score) or score < .80:
            raise RuntimeError(f"Landmark appearance inconsistent: {score:.3f}")
        uv = matrix @ np.array([x+w/2, y+h/2, 1.])
        return uv.tolist(), score


def save_image(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Image encoding failed")
    path.write_bytes(encoded.tobytes())


def main():
    # Keep offline fitting/tracking tests independent of Windows motor runtime.
    from bimanual_recording import CameraWorker
    from safe_relative_joint import JOINTS, assert_unchanged_ports, check_bus
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--side", choices=("left", "right"), default="left")
    parser.add_argument("--joints", nargs=2, default=["shoulder_pan", "wrist_flex"])
    parser.add_argument("--roi", nargs=4, type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if len(set(args.joints)) != 2 or not set(args.joints) <= ARM_JOINTS:
        raise ValueError("Select two non-gripper joints")
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    cameras, bus, enabled = {}, None, []
    data = None
    shutdown = {}
    frame_counts = {"front": 0, "wrist": 0}
    last_seq = {"front": -1, "wrist": -1}
    stream = (args.output / "frames.jsonl").open("w", encoding="utf-8")
    for role in frame_counts:
        (args.output / role).mkdir()

    def observe():
        result = {role: worker.snapshot() for role, worker in cameras.items()}
        now = time.monotonic()
        for role, sample in result.items():
            if not 0 <= now-sample.captured_monotonic <= .6:
                raise RuntimeError(f"Stale {role} camera")
            if sample.sequence != last_seq[role]:
                name = f"{role}/{frame_counts[role]:06d}.png"
                save_image(args.output / name, sample.frame)
                stream.write(json.dumps({"image": name, "sequence": sample.sequence,
                    "captured_monotonic": sample.captured_monotonic})+"\n")
                stream.flush()
                last_seq[role] = sample.sequence
                frame_counts[role] += 1
        return result

    def read():
        values = {k: float(v) for k, v in bus.sync_read("Present_Position").items()}
        if set(values) != set(JOINTS) or not all(np.isfinite(list(values.values()))):
            raise RuntimeError("Incomplete joint feedback")
        return values

    try:
        for role, key in (("front", "front"), ("wrist", f"{args.side}_wrist")):
            profile = config["camera_profiles"][key]
            camera = CameraWorker(config["cameras"][key], profile["width"], profile["height"], profile["fps"])
            cameras[role] = camera
            camera.start()
            deadline = time.monotonic()+10
            while True:
                try:
                    if camera.snapshot().sequence >= 20:
                        break
                except RuntimeError:
                    pass
                if time.monotonic() > deadline:
                    raise RuntimeError(f"{role} startup timeout")
                time.sleep(.1)
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        assert_unchanged_ports(config, args.side)
        robot = SO101Follower(SO101FollowerConfig(port=config[f"follower_{args.side}"],
                     id=f"{config['follower_id']}_{args.side}", cameras={}))
        bus = robot.bus
        bus.connect()
        check_bus(bus, f"follower_{args.side}")
        center = read()
        if any(not -98 < center[k] < 98 for k in args.joints):
            raise RuntimeError("Selected joint lacks local movement margin")
        frames = observe()
        locator = PatchLocator(frames["wrist"].frame, args.roi)
        locator.locate(frames["wrist"].frame)
        print(json.dumps({"state": "PREVIEW_NO_TORQUE", "q": center,
              "output": str(args.output.resolve()), "roi": args.roi}), flush=True)
        if not args.execute:
            return
        if input("Type start after reviewing fresh preview; any other input aborts: ").strip() != "start":
            return
        # A long preview pause must not reuse the earlier encoder/landmark state.
        check_bus(bus, f"follower_{args.side}")
        current = read()
        if max(abs(current[k]-center[k]) for k in JOINTS) > .3:
            raise RuntimeError("Robot moved since preview")
        locator.locate(observe()["wrist"].frame)
        bus.sync_write("Goal_Position", {k: center[k] for k in ARM_JOINTS})
        for k in sorted(ARM_JOINTS):
            enabled.append(k)  # include attempted enables in cleanup
            bus.enable_torque(k)
        time.sleep(.3)
        after = read()
        if max(abs(after[k]-center[k]) for k in JOINTS) > .5:
            raise RuntimeError("Unexpected movement while holding starting posture")
        fixed = {k: center[k] for k in ARM_JOINTS-set(args.joints)}
        initial = observe()["wrist"]
        data = dict(camera_id=f"{args.side}_wrist:index{cameras['wrist'].index}",
                    camera_session=str(uuid.uuid4()), side=args.side, joint_names=args.joints,
                    joint_units="lerobot_normalized", image_size=list(initial.frame.shape[1::-1]),
                    center_q=[center[k] for k in args.joints], fixed_q=fixed, radius=1.6,
                    provenance="hardware_measured", train=[], validation=[],
                    started_at=datetime.now().astimezone().isoformat(), roi=args.roi)
        last_goal = {k: center[k] for k in ARM_JOINTS}

        def check_actual(actual):
            if any(abs(actual[k]-center[k]) > .3 for k in fixed):
                raise RuntimeError("Non-calibrated joint drift")
            if any(abs(actual[k]-center[k]) > 1.6 for k in args.joints):
                raise RuntimeError("Measured motion outside local bound")
            for k in ARM_JOINTS:
                if bus.read("Torque_Enable", k, normalize=False) != 1:
                    raise RuntimeError(f"Unexpected torque state: {k}")

        def go(offset):
            nonlocal last_goal
            target = {k: center[k] for k in ARM_JOINTS}
            target.update({k: center[k]+d for k, d in zip(args.joints, offset)})
            start = dict(last_goal)
            for i in range(1, 11):
                observe()
                actual = read()
                check_actual(actual)
                a = i/10
                blend = a*a*(3-2*a)
                goal = {k: start[k]+blend*(target[k]-start[k]) for k in ARM_JOINTS}
                if any(abs(goal[k]-actual[k]) > 2 for k in ARM_JOINTS):
                    raise RuntimeError("Tracking error")
                bus.sync_write("Goal_Position", goal)
                last_goal = goal
                time.sleep(.08)
            # Settling is measured, not assumed after a timeout.
            previous, stable = None, 0
            for _ in range(25):
                frames = observe()
                t0 = time.monotonic()
                actual = read()
                t1 = time.monotonic()
                check_actual(actual)
                steady = previous is not None and max(abs(actual[k]-previous[k]) for k in ARM_JOINTS) <= .15
                # A position servo can stop short. Fit the measured position,
                # never substitute the command. Large lag remains an abort;
                # lack of actual excitation is independently rejected by fit.
                tracking_error = max(abs(actual[k]-target[k]) for k in args.joints)
                stable = stable+1 if steady and tracking_error <= 1. else 0
                previous = actual
                if stable >= 5:
                    frame = frames["wrist"]
                    if abs((t0+t1)/2-frame.captured_monotonic) > .12:
                        raise RuntimeError("Image/joint synchronization failed")
                    uv, confidence = locator.locate(frame.frame)
                    return dict(q_actual=[actual[k] for k in args.joints], uv=uv,
                        sequence=frame.sequence, camera_time=frame.captured_monotonic,
                        joint_time=(t0+t1)/2, joint_read_duration_s=t1-t0, settled=True,
                        fixed_q_actual={k: actual[k] for k in fixed}, correlation=confidence,
                        target_error=tracking_error)
                time.sleep(.1)
            raise RuntimeError(f"Motion did not settle: actual={actual}, target={target}, stable={stable}")

        for i, (split, offset) in enumerate(schedule()):
            go((0., 0.))
            row = go(offset)
            row["perturbation_id"] = f"{split}_{i}"
            row["commanded_offset"] = list(offset)
            data[split].append(row)
            print(json.dumps({"sample": i, "split": split, **row}), flush=True)
            (args.output / "samples.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        go((0., 0.))
        result = fit_calibration(data)
        (args.output / "fit.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        print(json.dumps({"fit": asdict(result), "scope": "starting posture only; not grasp calibration"}), flush=True)
    except BaseException as exc:
        (args.output / "failure.json").write_text(json.dumps({"error": str(exc)}), encoding="utf-8")
        raise
    finally:
        if bus is not None and bus.is_connected:
            for k in enabled:
                for attempt in range(5):
                    try:
                        bus.write("Torque_Enable", k, 0, normalize=False)
                        if bus.read("Torque_Enable", k, normalize=False) != 0:
                            raise RuntimeError("Torque remained enabled")
                        break
                    except Exception as exc:
                        if attempt == 4:
                            shutdown[k] = str(exc)
                        time.sleep(.1)
            for k in JOINTS:
                try:
                    shutdown[k] = bus.read("Torque_Enable", k, normalize=False)
                except Exception as exc:
                    shutdown[k] = str(exc)
            print(json.dumps({"TORQUE_OFF_READBACK": shutdown}), flush=True)
            if any(v != 0 for v in shutdown.values()):
                print("CRITICAL_SHUTDOWN: torque disable not verified", flush=True)
            try:
                bus.disconnect(disable_torque=False)
            except Exception as exc:
                print(f"Serial close error: {exc}", flush=True)
        for camera in cameras.values():
            camera.stop()
        stream.close()
        (args.output / "shutdown.json").write_text(json.dumps(shutdown, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
