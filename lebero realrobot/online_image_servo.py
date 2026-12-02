"""Small local image corrections inside an already observed robot session."""
from dataclasses import asdict
import json
import time
import uuid
import numpy as np
from collect_image_servo import PatchLocator, schedule
from image_servo_calibration import ARM_JOINTS, fit_calibration


class OnlineImageServo:
    def __init__(self, side, worker, read_pose, target_pose, move, output):
        self.side, self.worker = side, worker
        self.read_pose, self.target_pose, self.move = read_pose, target_pose, move
        self.output = output
        self.session = str(uuid.uuid4())
        self.calibration = None
        self.locator = None

    def observe(self):
        start = time.monotonic()
        while time.monotonic()-start < 2:
            frame = self.worker.snapshot()
            if frame.captured_monotonic >= start:
                t0 = time.monotonic()
                pose = self.read_pose()[self.side]
                t1 = time.monotonic()
                if abs((t0+t1)/2-frame.captured_monotonic) <= .12:
                    return frame, pose, (t0+t1)/2
            time.sleep(.03)
        raise RuntimeError("No synchronized fresh camera/joint sample")

    def fit(self, roi):
        self.calibration = None
        frame, center, _ = self.observe()
        self.locator = PatchLocator(frame.frame, roi)
        names = ("shoulder_pan", "wrist_flex")
        if any(not -98 < center[k] < 98 for k in names):
            raise ValueError("Insufficient joint margin")
        fixed = {k:center[k] for k in ARM_JOINTS-set(names)}
        # Keep the existing holding commands, not the loaded encoder positions:
        # replacing a gravity-loaded elbow's goal by feedback causes drift.
        hardware = self.read_pose.__self__
        command_center = {side: {k:float(v) for k,v in bus.sync_read("Goal_Position").items()}
                          for side,(_,bus) in hardware.pairs.items()}
        data = dict(camera_id=f"{self.side}_wrist:index{self.worker.index}", camera_session=self.session,
                    side=self.side, joint_names=names, joint_units="lerobot_normalized",
                    image_size=list(frame.frame.shape[1::-1]), center_q=[center[k] for k in names],
                    fixed_q=fixed, radius=1.6, provenance="hardware_measured", train=[], validation=[])
        def sample(offset):
            target = {s:dict(p) for s,p in command_center.items()}
            for k,d in zip(names, offset):
                target[self.side][k] = command_center[self.side][k]+d
            self.move(target, 1.)
            previous, stable = None, 0
            for _ in range(20):
                f, actual, stamp = self.observe()
                if any(abs(actual[k]-fixed[k]) > .3 for k in fixed):
                    raise RuntimeError("Fixed joint drift; local mapping invalid")
                if any(abs(actual[k]-center[k]) > 1.6 for k in names):
                    raise RuntimeError("Outside local calibration bound")
                good = previous is not None and max(abs(actual[k]-previous[k]) for k in ARM_JOINTS) <= .15
                stable = stable+1 if good else 0
                previous = actual
                if stable >= 4:
                    uv, score = self.locator.locate(f.frame)
                    return dict(q_actual=[actual[k] for k in names], uv=uv, sequence=f.sequence,
                        camera_time=f.captured_monotonic, joint_time=stamp, settled=True,
                        fixed_q_actual={k:actual[k] for k in fixed}, correlation=score)
            raise RuntimeError("Calibration pose did not settle")
        for i,(split,offset) in enumerate(schedule()):
            sample((0,0))
            row = sample(offset)
            row["perturbation_id"] = f"{split}_{i}"
            data[split].append(row)
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / "samples.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        sample((0,0))
        result = fit_calibration(data)
        (self.output / "fit.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        if not result.verified:
            raise RuntimeError(f"Calibration rejected: {result.reasons}")
        self.calibration = result
        f, actual, _ = self.observe()
        return dict(fit=asdict(result), current_uv=self.locator.locate(f.frame)[0])

    def correct(self, desired_uv):
        cal = self.calibration
        if cal is None:
            raise RuntimeError("No verified mapping in this active session")
        frame, actual, _ = self.observe()
        uv, _ = self.locator.locate(frame.frame)
        error = np.asarray(desired_uv)-uv
        step = cal.correction(error_px=error, q=[actual[k] for k in cal.joint_names],
            fixed_q={k:actual[k] for k in cal.fixed_q}, camera_id=cal.camera_id,
            camera_session=self.session, side=self.side, image_size=frame.frame.shape[1::-1],
            frame_age_s=time.monotonic()-frame.captured_monotonic)
        target = self.target_pose()
        for k,d in zip(cal.joint_names,step):
            target[self.side][k] += float(d)
        self.move(target, 1.5)
        frame, _, _ = self.observe()
        after, _ = self.locator.locate(frame.frame)
        return dict(before_uv=uv, after_uv=after, desired_uv=list(desired_uv),
                    measured_error_before=float(np.linalg.norm(error)),
                    measured_error_after=float(np.linalg.norm(np.asarray(desired_uv)-after)))
