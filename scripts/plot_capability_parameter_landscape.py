#!/usr/bin/env python3
"""Reproduce the EI-WAM capability--parameter landscape figure."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


FAMILY_STYLE = {
    "World-action model": {"marker": "o", "color": "#3F6C8E"},
    "World model": {"marker": "s", "color": "#7797A8"},
    "Policy": {"marker": "^", "color": "#90969D"},
}
EI_COLOR = "#C4553D"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    flags = (
        "world_prediction",
        "action_generation",
        "language_conditioning",
        "multitask_evidence",
        "cross_embodiment",
        "explicit_lookahead_or_recovery",
        "real_robot_evidence",
    )
    for row in rows:
        row["parameters_m"] = float(row["parameters_m"])
        row["capability_score"] = int(row["capability_score"])
        computed = sum(int(row[name]) for name in flags)
        if computed != row["capability_score"]:
            raise ValueError(f"capability score mismatch for {row['method']}")
    return rows


def parameter_formatter(value: float, _position: int) -> str:
    if value >= 1000:
        return f"{value / 1000:g}B"
    return f"{value:g}M"


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.5,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.83, bottom=0.22)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FCFCFB")

    offsets = {
        "BAKU": (-20, -2),
        "DINO-WM": (-42, 7),
        "Qantara": (8, -9),
        "Octo-Small": (-34, -12),
        "EI-WAM": (9, 8),
        "Octo-Base": (9, -10),
        "GR-1": (-37, 8),
        "V-JEPA 2-AC": (-49, -10),
        "Cosmos Policy": (-62, 7),
        "tau0-WM": (9, 7),
        "Qwen-VLA": (-52, 7),
        "OpenVLA": (9, -10),
        "DreamZero": (-55, 7),
        "RT-2-X": (-39, 6),
    }

    for row in rows:
        is_ours = row["method"] == "EI-WAM"
        style = FAMILY_STYLE[row["family"]]
        ax.scatter(
            row["capability_score"],
            row["parameters_m"],
            s=112 if is_ours else 52,
            marker="*" if is_ours else style["marker"],
            color=EI_COLOR if is_ours else style["color"],
            edgecolor="white",
            linewidth=0.75,
            zorder=5 if is_ours else 3,
        )
        dx, dy = offsets[row["method"]]
        weight = "bold" if is_ours else "normal"
        label = row["method"] + ("\n53.1M" if is_ours else "")
        ax.annotate(
            label,
            (row["capability_score"], row["parameters_m"]),
            xytext=(dx, dy),
            textcoords="offset points",
            color=EI_COLOR if is_ours else "#2F3438",
            fontsize=8.2,
            fontweight=weight,
            arrowprops=(
                {"arrowstyle": "-", "color": EI_COLOR, "lw": 0.8, "alpha": 0.75}
                if is_ours
                else None
            ),
            zorder=6,
        )

    # Non-parametric Pareto frontier: no plotted point has both broader capability
    # and fewer parameters. This is descriptive only; the x score is not performance.
    frontier = []
    best_capability = -1
    for row in sorted(rows, key=lambda item: item["parameters_m"]):
        if row["capability_score"] > best_capability:
            frontier.append(row)
            best_capability = row["capability_score"]
    ax.plot(
        [row["capability_score"] for row in frontier],
        [row["parameters_m"] for row in frontier],
        color="#B8BDC2",
        lw=1.0,
        ls=(0, (3, 3)),
        zorder=1,
    )

    ax.set_yscale("log")
    ax.set_xlim(2.55, 7.35)
    ax.set_ylim(7, 90000)
    ax.set_xticks(range(3, 8))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(parameter_formatter))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", axis="both", color="#D9DCDE", lw=0.65, alpha=0.72)
    ax.grid(which="minor", axis="y", color="#ECEEEF", lw=0.45, alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A7ADB2")
    ax.tick_params(colors="#444A4F", length=3)

    ax.set_xlabel("Reported capability breadth (0–7; rubric below)")
    ax.set_ylabel("Reported parameter count (log scale; lower is lighter)")
    ax.set_title("Capability breadth versus model scale in robot world/action models", loc="left", pad=12)
    ax.text(
        0.0,
        -0.20,
        "Rubric: W world prediction · A actions · L language · M multi-task evidence · E cross-embodiment\n"
        "C explicit lookahead/recovery · R real-robot evidence. Breadth is not task success; protocols are not directly comparable.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color="#545A5F",
        linespacing=1.3,
    )
    ax.annotate(
        "lighter",
        xy=(2.7, 8.5),
        xytext=(2.7, 24),
        color="#6B7075",
        fontsize=7.5,
        ha="center",
        arrowprops={"arrowstyle": "-|>", "color": "#8D9398", "lw": 0.8},
    )

    handles = [
        Line2D([0], [0], marker=style["marker"], color="none", label=family,
               markerfacecolor=style["color"], markeredgecolor="white", markersize=7)
        for family, style in FAMILY_STYLE.items()
    ]
    handles.append(
        Line2D([0], [0], marker="*", color="none", label="EI-WAM (ours)",
               markerfacecolor=EI_COLOR, markeredgecolor="white", markersize=11)
    )
    ax.legend(handles=handles, frameon=False, loc="lower left",
              bbox_to_anchor=(0.0, 1.01), ncol=4, borderaxespad=0.0,
              handletextpad=0.38, columnspacing=1.05)

    stem = args.output_dir / "eiwam_capability_parameter_landscape"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    print(f"wrote {stem}.pdf/.svg/.png from {args.input}")


if __name__ == "__main__":
    main()
