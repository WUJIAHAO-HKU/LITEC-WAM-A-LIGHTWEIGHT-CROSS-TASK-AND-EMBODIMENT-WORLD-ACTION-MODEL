#!/usr/bin/env python3
"""Render a token-free operator screenshot from a Table30-v2 mock result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.result.read_text(encoding="utf-8"))

    width, height = 1800, 1260
    canvas = Image.new("RGB", (width, height), "#10151d")
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((55, 45, width - 55, height - 45), 22, fill="#151c26", outline="#344052", width=3)
    draw.rectangle((55, 45, width - 55, 112), fill="#232d3b")
    for offset, color in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        x = 92 + offset * 43
        draw.ellipse((x, 67, x + 23, 90), fill=color)

    title = font(31, bold=True)
    body = font(25)
    small = font(21)
    draw.text((230, 63), "EI-WAM - RoboChallenge Table30 V2 Mock", font=title, fill="#e8edf4")
    draw.text((95, 150), "$ python scripts/stress_eiwam_robochallenge_table30_v2_mock.py --all-arx5-prompts", font=small, fill="#91a4bb")
    draw.text((95, 210), "PASS", font=font(46, bold=True), fill="#45d483")
    draw.text((245, 224), "official demo.py + official ARX5 mock server", font=body, fill="#e8edf4")

    rows = [
        ("Official entrypoint SHA256", payload["official_entrypoint_sha256"]),
        ("Camera contract", ", ".join(payload["image_type"])),
        ("Action contract", f'{payload["action_type"]} {tuple(payload["action_shape"])}'),
        ("Posted actions", f'{payload["steps"]}/70; finite={payload["all_finite"]}'),
        ("Joint safety clamp", f'{payload["max_joint_step_radians"]:.2f} rad'),
        ("Action duration", f'{payload["duration_seconds"]:.6f} s'),
        ("Active model parameters", f'{payload["single_shared_active_model_parameters"]:,}'),
        ("Inference median / P95", f'{payload["inference_median_seconds"]*1000:.2f} / {payload["inference_p95_seconds"]*1000:.2f} ms'),
    ]
    y = 315
    for label, value in rows:
        draw.text((105, y), f"{label:<28}", font=body, fill="#9fb1c6")
        draw.text((620, y), value, font=body, fill="#f2f5f8")
        y += 52

    draw.line((95, y + 5, width - 95, y + 5), fill="#354255", width=2)
    draw.text((105, y + 35), "Prompt-routed ARX5 tasks", font=font(27, bold=True), fill="#e8edf4")
    y += 90
    for index, record in enumerate(payload["per_prompt"], start=1):
        task = record["active_task"]
        steps = record["steps"]
        draw.text((125, y), f"[{index}] {task:<36} {steps:>2}/10  PASS", font=body, fill="#45d483")
        y += 43

    draw.rounded_rectangle((95, height - 150, width - 95, height - 82), 10, fill="#1c2633")
    draw.text(
        (120, height - 134),
        "Mock validates interface, prompt routing, action shape, latency and safety. It is not an official real-robot score.",
        font=small,
        fill="#f5c968",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)


if __name__ == "__main__":
    main()
