from pathlib import Path

from sparseroute_wam.models.rlbench_trajectory_route import RLBenchTrajectoryRoute


task = "put_umbrella_in_umbrella_stand"
route = RLBenchTrajectoryRoute(
    Path("/root/blockdata/SparseRoute-WAM-Paper/data/rlbench_mt15_rgbd_pilot"),
    (task,),
    put_wrist_carry_servo=True,
)
stats = route._task_umbrella_release_stats(task)
print("episodes", stats.wrist_carry_episodes)
print("offset", stats.wrist_carry_to_stand_offset.tolist())
print("scale", stats.wrist_carry_to_stand_scale.tolist())
