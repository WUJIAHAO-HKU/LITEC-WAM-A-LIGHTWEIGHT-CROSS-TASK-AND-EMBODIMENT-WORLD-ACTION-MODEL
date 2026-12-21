# Third-party code

## RoboChallengeInference

Upstream: https://github.com/RoboChallenge/RoboChallengeInference

- `external/RoboChallengeInference`: based on upstream commit `4f8f9304c87a932fa2a05dddb352231c77cf8ddb`.
- `external/RoboChallengeInference_table30_v2`: based on upstream commit `454c8b4850db8863ca02d0abbd369a74d681f2f0`.

Both directories retain upstream `LICENSE` files (CC BY-NC-SA 4.0). That license governs this third-party code and its adaptations; the root MIT license does not override it. Upstream authors retain their attribution and rights.

The first snapshot changes `local_stub_server/local_stub_rc_robot.py` and `local_stub_server/local_stub_settings.py`. The table30 snapshot also changes `demo.py` and `robot/job_worker.py`. These are project-local interface, local_stub configuration and worker adaptations. Git history, media, runtime records and backup files are omitted.

## Installed dependencies

PyTorch, NumPy, h5py, Pillow, OpenCV, LeRobot, LIBERO, RLBench and other optional dependencies retain their respective licenses. Installed environments, compiled vendor packages, datasets and weights are not redistributed here.
