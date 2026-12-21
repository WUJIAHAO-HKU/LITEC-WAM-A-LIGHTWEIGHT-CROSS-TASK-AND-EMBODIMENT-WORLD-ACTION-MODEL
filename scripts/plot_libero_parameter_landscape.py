#!/usr/bin/env python3
"""Generate the single-column VLA/WAM LIBERO success--parameter Pareto figure."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["parameters_m"] = float(row["parameters_m"])
        row["libero_success_pct"] = float(row["libero_success_pct"])
        row["comparable_four_suite_average"] = bool(
            int(row["comparable_four_suite_average"])
        )
    return rows


def format_params(value: float, _position: int) -> str:
    if value >= 1000:
        return f"{value / 1000:g}B"
    return f"{value:g}M"


def pareto_frontier(rows: list[dict]) -> list[dict]:
    comparable = [r for r in rows if r["comparable_four_suite_average"]]
    ours = [r for r in rows if r["method"] == "EI-WAM"]
    candidates = comparable + ours
    frontier = []
    for row in candidates:
        dominated = any(
            other["parameters_m"] <= row["parameters_m"]
            and other["libero_success_pct"] >= row["libero_success_pct"]
            and (
                other["parameters_m"] < row["parameters_m"]
                or other["libero_success_pct"] > row["libero_success_pct"]
            )
            for other in candidates
        )
        if not dominated:
            frontier.append(row)
    return sorted(frontier, key=lambda r: r["parameters_m"])


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.3,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.5,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(3.5, 5.45))
    fig.subplots_adjust(left=0.19, right=0.97, top=0.90, bottom=0.34)
    ax.set_facecolor("#FCFCFB")

    palette = [
        "#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377",
        "#BBBBBB", "#332288", "#88CCEE", "#44AA99", "#117733", "#999933",
        "#DDCC77", "#CC6677", "#882255", "#AA4499", "#661100", "#6699CC",
        "#888888", "#117A65", "#D17C26", "#6C5CE7", "#2A9D8F", "#E76F51",
    ]
    colors = {row["method"]: palette[i] for i, row in enumerate(rows)}
    colors["EI-WAM"] = "#D1495B"

    frontier = pareto_frontier(rows)
    ax.plot(
        [r["libero_success_pct"] for r in frontier],
        [r["parameters_m"] for r in frontier],
        color="#D1495B",
        lw=1.25,
        ls=(0, (4, 2)),
        alpha=0.80,
        zorder=2,
    )

    for row in rows:
        ours = row["method"] == "EI-WAM"
        ax.scatter(
            row["libero_success_pct"],
            row["parameters_m"],
            s=84 if ours else 35,
            marker="o",
            facecolor=colors[row["method"]],
            edgecolor="#7A1F2B" if ours else "white",
            linewidth=1.5 if ours else 0.65,
            zorder=5 if ours else 4,
        )

    key_offsets = {
        "EI-WAM": (10, -3),
        "Octo": (8, -2),
        "X-VLA": (-8, -12),
        "Cosmos Policy": (-9, 10),
        "pi0.5 + SnapFlow": (-8, 13),
    }
    for name, offset in key_offsets.items():
        row = next(r for r in rows if r["method"] == name)
        ours = name == "EI-WAM"
        label = name if not ours else "EI-WAM (ours)\n53.1M · 86%*"
        ax.annotate(
            label,
            xy=(row["libero_success_pct"], row["parameters_m"]),
            xytext=offset,
            textcoords="offset points",
            ha="left" if offset[0] >= 0 else "right",
            va="center",
            fontsize=6.2,
            color=colors[name],
            fontweight="bold" if ours else "semibold",
            arrowprops={"arrowstyle": "-", "lw": 0.55, "color": colors[name]},
            zorder=6,
        )

    ax.set_yscale("log")
    ax.set_xlim(73.5, 100.0)
    ax.set_ylim(38, 11000)
    ax.set_xticks([75, 80, 85, 90, 95, 100])
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(format_params))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", color="#DDE0E2", lw=0.55, alpha=0.88)
    ax.grid(which="minor", axis="y", color="#EEF0F1", lw=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A8ADB1")
    ax.tick_params(length=2.4, colors="#434A4F")
    ax.set_xlabel("LIBERO success rate (%)  → stronger")
    ax.set_ylabel("Parameters (log scale)  ↓ lighter")
    ax.text(
        0.995,
        0.23,
        "Pareto-efficient\nregion",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="#D1495B",
        fontsize=6.1,
        fontweight="semibold",
    )
    fig.suptitle(
        "VLA/WAM performance–scale landscape",
        x=0.19,
        y=0.965,
        ha="left",
        fontsize=9.0,
        fontweight="semibold",
    )

    handles = [
        Line2D(
            [0], [0], marker="o", color="none",
            markerfacecolor=colors[r["method"]], markeredgecolor="white",
            label=r["method"], markersize=5.2,
        )
        for r in rows
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=3,
        borderaxespad=0,
        handletextpad=0.25,
        columnspacing=0.72,
        labelspacing=0.38,
        fontsize=5.45,
    )
    fig.text(
        0.19,
        0.025,
        "VLA/WAM only; unique-color circles. Dashed: Pareto frontier.\n"
        "*EI-WAM: fixed 50-state Spatial-0 development result; not yet\n"
        "a directly comparable four-suite average. Smallest model shown.",
        ha="left",
        va="bottom",
        fontsize=5.65,
        color="#555D63",
        linespacing=1.25,
    )

    stem = args.output_dir / "eiwam_vla_wam_libero_pareto_single_column"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    print(f"wrote {stem}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
