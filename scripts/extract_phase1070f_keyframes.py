from pathlib import Path

import cv2


jobs = {
    "fail79": (
        Path(
            "results/phase1070f_rlbench_pick_same_route_first_probe/closed_loop_gate/"
            "pick_and_lift_seed730079/videos/pick_and_lift_v0_e0_fail.mp4"
        ),
        {18, 20, 21, 22, 25, 50, 70, 87, 88, 89, 100, 150, 155, 156},
    ),
    "success78": (
        Path(
            "results/phase1065b_rlbench_strict_composite_v33_resume/closed_loop_gate/"
            "pick_and_lift_seed730078/videos/pick_and_lift_v0_e0_success.mp4"
        ),
        {18, 20, 21, 22, 24, 26, 28, 30, 32, 34},
    ),
}
output = Path("results/phase1070f_keyframes")
output.mkdir(parents=True, exist_ok=True)
for prefix, (video, requested) in jobs.items():
    capture = cv2.VideoCapture(str(video))
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index in requested:
            cv2.imwrite(str(output / f"{prefix}_{index:03d}.png"), frame)
            cv2.imwrite(
                str(output / f"{prefix}_{index:03d}_nearest8x.png"),
                cv2.resize(frame, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST),
            )
        index += 1
    capture.release()
    print(f"{prefix}: frames={index}")
