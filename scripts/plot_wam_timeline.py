#!/usr/bin/env python3
"""Render a source-backed history of world-action modeling as vector artwork."""

from __future__ import annotations

import argparse
import csv
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


YEARS = [2018, 2019, 2020, 2022, 2023, 2024, 2025, 2026]
LANES = [
    "Foundations",
    "Robot video/world models",
    "Unified WAM",
    "Scaling / planning / adaptation",
]
COLORS = {
    "Foundations": ("#E7EEF7", "#365F91"),
    "Robot video/world models": ("#E4F1ED", "#317566"),
    "Unified WAM": ("#F5E8EF", "#9B3D68"),
    "Scaling / planning / adaptation": ("#F7EEDC", "#9A6A23"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict[tuple[int, str], list[str]]:
    grouped: dict[tuple[int, str], list[str]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            grouped[(int(row["year"]), row["lane"])].append(row["method"])
    return grouped


def wrapped_items(items: list[str]) -> tuple[str, int]:
    lines: list[str] = []
    for name in items:
        wrapped = textwrap.wrap(name, width=23, break_long_words=False) or [name]
        lines.append(f"• {wrapped[0]}")
        lines.extend(f"  {part}" for part in wrapped[1:])
    return "\n".join(lines), len(lines)


def main() -> None:
    args = parse_args()
    grouped = load(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(12.2, 7.0))
    fig.patch.set_facecolor("#FBFBFA")
    ax.set_facecolor("#FBFBFA")
    ax.set_xlim(-1.45, len(YEARS) - 0.40)
    ax.set_ylim(-0.2, len(LANES) + 0.72)
    ax.axis("off")

    ax.text(
        -1.42, len(LANES) + 0.52,
        "From latent world models to executable world–action models",
        fontsize=17, fontweight="semibold", color="#20262C", ha="left", va="center",
    )
    ax.text(
        -1.42, len(LANES) + 0.24,
        "A source-backed timeline of representative foundations, robot world models, unified WAMs, and scaling directions",
        fontsize=8.3, color="#626B73", ha="left", va="center",
    )

    year_y = len(LANES) - 0.02
    ax.annotate(
        "", xy=(len(YEARS) - 0.48, year_y), xytext=(-0.05, year_y),
        arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": "#6E767D"},
    )
    for x, year in enumerate(YEARS):
        ax.scatter(x, year_y, s=30, color="#586069", edgecolor="white", linewidth=0.6, zorder=4)
        ax.text(x, year_y + 0.13, str(year), ha="center", va="bottom", fontsize=9.5,
                fontweight="bold", color="#30363B")

    for lane_idx, lane in enumerate(LANES):
        y = len(LANES) - 1 - lane_idx
        fill, edge = COLORS[lane]
        ax.add_patch(
            FancyBboxPatch(
                (-1.42, y + 0.07), 1.20, 0.76,
                boxstyle="round,pad=0.025,rounding_size=0.05",
                linewidth=0.7, edgecolor=edge, facecolor=fill,
            )
        )
        ax.text(-0.82, y + 0.45, lane.replace(" / ", " /\n"), ha="center", va="center",
                fontsize=8.1, color=edge, fontweight="semibold", linespacing=1.15)
        ax.plot([-0.12, len(YEARS) - 0.48], [y + 0.45, y + 0.45],
                color="#E2E5E7", lw=0.6, zorder=0)

        for x, year in enumerate(YEARS):
            items = grouped.get((year, lane), [])
            if not items:
                continue
            item_text, line_count = wrapped_items(items)
            box_h = min(0.90, 0.16 + 0.095 * line_count)
            box_y = y + 0.45 - box_h / 2
            box_w = 0.88 if year != 2026 else 0.96
            highlight = "EI-WAM (ours)" in items
            box_edge = "#D1495B" if highlight else edge
            box_fill = "#FFF6F7" if highlight else fill
            ax.add_patch(
                FancyBboxPatch(
                    (x - box_w / 2, box_y), box_w, box_h,
                    boxstyle="round,pad=0.028,rounding_size=0.045",
                    linewidth=1.15 if highlight else 0.65,
                    edgecolor=box_edge, facecolor=box_fill, zorder=2,
                )
            )
            ax.text(
                x - box_w / 2 + 0.045, y + 0.45, item_text,
                ha="left", va="center", fontsize=5.05 if line_count > 7 else 5.75,
                color="#8E2637" if highlight else "#30363B",
                fontweight="semibold" if highlight else "normal",
                linespacing=1.12, zorder=3,
            )

    ax.text(
        -1.42, -0.05,
        "Scope: representative robot world-model and WAM lineage through 7 Sep 2026; adjacent enabling methods are explicitly separated. "
        "Dates denote first public appearance or canonical venue year. Full source URLs are stored in figures/wam_timeline.csv.",
        ha="left", va="bottom", fontsize=6.7, color="#606970",
    )

    stem = args.output_dir / "wam_history_timeline_2018_2026"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=420, bbox_inches="tight")
    print(f"wrote {stem}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
