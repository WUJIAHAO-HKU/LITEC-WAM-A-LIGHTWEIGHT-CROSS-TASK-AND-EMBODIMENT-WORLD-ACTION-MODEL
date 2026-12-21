"""Non-actuating SO-101 USB and camera inventory. Python >=3.10.

Optional dependencies: pyserial and opencv-python. This script never sends
motor packets. Captured frames are for manual camera-role identification.
"""

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path


def serial_ports(check_open: bool):
    try:
        from serial import Serial
        from serial.tools import list_ports
    except ImportError:
        return {"error": "pyserial missing; install with python -m pip install pyserial"}

    result = []
    for port in sorted(list_ports.comports(), key=lambda item: item.device):
        row = {
            "device": port.device,
            "description": port.description,
            "vid": port.vid,
            "pid": port.pid,
            "serial_number": port.serial_number,
        }
        if check_open:
            try:
                # No write, and no DTR/RTS assertion.
                connection = Serial(port=None, timeout=0.2)
                connection.dtr = False
                connection.rts = False
                connection.port = port.device
                connection.open()
                row["open_test"] = "ok"
                connection.close()
            except Exception as exc:
                row["open_test"] = f"failed: {exc}"
        result.append(row)
    return result


def camera_frames(max_index: int, output: Path):
    try:
        import cv2
    except ImportError:
        return {"error": "OpenCV missing; install with python -m pip install opencv-python"}

    output.mkdir(parents=True, exist_ok=True)
    result = []
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    for index in range(max_index + 1):
        capture = cv2.VideoCapture(index, backend)
        try:
            if not capture.isOpened():
                continue
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # Many UVC cameras emit dark startup frames while auto-exposure settles.
            ok, frame = False, None
            for _ in range(20):
                ok, frame = capture.read()
            if not ok or frame is None:
                result.append({"index": index, "read": "failed"})
                continue
            destination = output / f"opencv_{index}.png"
            encoded, data = cv2.imencode(".png", frame)
            if not encoded:
                raise RuntimeError(f"Could not save {destination}")
            destination.write_bytes(data.tobytes())
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            focus_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
            quality = "too_dark_to_use" if float(frame.mean()) < 15 else (
                "possibly_blurry" if focus_score < 250 else "visually_check"
            )
            result.append(
                {
                    "index": index,
                    "read": "ok",
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                    "mean_brightness": round(float(frame.mean()), 2),
                    "focus_score": focus_score,
                    "image_quality": quality,
                    "preview": str(destination),
                }
            )
        finally:
            capture.release()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("probe_output"))
    parser.add_argument("--camera-max-index", type=int, default=7)
    parser.add_argument("--check-port-open", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.camera_max_index <= 20:
        parser.error("camera-max-index must be between 0 and 20")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "serial": serial_ports(args.check_port_open),
        "cameras": camera_frames(args.camera_max_index, args.output),
        "warning": "A detected port is not yet identified as leader/follower; a camera index may change after reconnect.",
    }
    report_path = args.output / "hardware_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
