#!/usr/bin/env python
"""Regenerate the released figures from the CSV files in source_data/."""

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "source_data"
OUT = ROOT / "figures"


def read_csv(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(value):
    value = (value or "").strip()
    return float(value) if value else np.nan


def make_head_mid_tail():
    rows = read_csv("main_results.csv")
    methods = ["FedAvg", "CCVR full-32bit", "ASC scalar-4bit"]
    lookup = {(r["dataset"], r["method"]): r for r in rows}
    groups = ["head", "middle", "tail"]
    labels = ["Head", "Middle", "Tail"]
    colors = ["#4C78A8", "#F2A541", "#D1495B"]
    x = np.arange(len(methods))
    width = 0.24

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for j, (group, label, color) in enumerate(zip(groups, labels, colors)):
        vals = [as_float(lookup[("CIFAR-10", m)][f"{group}_mean"]) for m in methods]
        errs = [as_float(lookup[("CIFAR-10", m)][f"{group}_sd"]) for m in methods]
        ax.bar(x + (j - 1) * width, vals, width, yerr=errs, capsize=2,
               label=label, color=color, edgecolor="white", linewidth=0.6)

    for y, style in [(20, ":"), (33.3, "--"), (50, "-.")]:
        ax.axhline(y, color="#777777", linestyle=style, linewidth=0.8, zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(["FedAvg", "CCVR\nfull-32bit", "ASC\nscalar-4bit"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 80)
    ax.set_title("CIFAR-10 class-frequency groups", fontsize=10)
    ax.grid(axis="y", alpha=0.2, linestyle=":")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "head_mid_tail.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_granularity_frontier():
    ccvr = read_csv("ccvr_granularity.csv")
    asc = read_csv("asc_granularity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=False)

    for ax, dataset, title in zip(axes, ["CIFAR-10", "CIFAR-100"],
                                  ["CIFAR-10", "CIFAR-100"]):
        crows = [r for r in ccvr if r["dataset"] == dataset]
        crows.sort(key=lambda r: as_float(r["uplink_bytes"]))
        ax.errorbar(
            [as_float(r["uplink_bytes"]) for r in crows],
            [as_float(r["tail_mean"]) for r in crows],
            yerr=[as_float(r["tail_sd"]) for r in crows],
            marker="o", linestyle="-", color="#1f77b4", markersize=5.5,
            capsize=2, linewidth=1.4, elinewidth=0.8,
            label="CCVR granularity sweep",
        )
        ccvr_offsets = {
            ("CIFAR-10", "full-32bit"): ((0, -17), "center"),
            ("CIFAR-10", "full-4bit"): ((0, 10), "center"),
            ("CIFAR-10", "diagonal-4bit"): ((8, -14), "left"),
            ("CIFAR-10", "scalar-4bit"): ((0, -17), "center"),
            ("CIFAR-100", "full-32bit"): ((0, -17), "center"),
            ("CIFAR-100", "full-4bit"): ((0, 10), "center"),
            ("CIFAR-100", "diagonal-4bit"): ((8, 8), "left"),
            ("CIFAR-100", "scalar-4bit"): ((8, -13), "left"),
        }
        for r in crows:
            label = r["granularity"].replace("diagonal", "diag")
            offset, ha = ccvr_offsets[(dataset, r["granularity"])]
            ax.annotate(
                "CCVR " + label,
                (as_float(r["uplink_bytes"]), as_float(r["tail_mean"])),
                textcoords="offset points", xytext=offset, ha=ha,
                fontsize=6.8, color="#1f77b4",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78),
            )

        asc_offsets = {
            ("CIFAR-10", "scalar"): ((0, 11), "center"),
            ("CIFAR-10", "diagonal"): ((8, 9), "left"),
            ("CIFAR-100", "scalar"): ((8, -13), "left"),
            ("CIFAR-100", "diagonal"): ((8, 10), "left"),
        }
        for r, markerface, label in [
            (next(x for x in asc if x["dataset"] == dataset and x["granularity"] == "scalar"),
             "#d62728", "ASC scalar-4"),
            (next(x for x in asc if x["dataset"] == dataset and x["granularity"] == "diagonal"),
             "none", "ASC diag-4"),
        ]:
            offset, ha = asc_offsets[(dataset, r["granularity"])]
            ax.errorbar(
                [as_float(r["uplink_bytes"])], [as_float(r["tail_mean"])],
                yerr=[as_float(r["tail_sd"])], marker="*", linestyle="none",
                color="#d62728", markerfacecolor=markerface, markeredgecolor="#d62728",
                markeredgewidth=1.3, markersize=14, capsize=2, elinewidth=0.8,
                label=label,
            )
            ax.annotate(
                label,
                (as_float(r["uplink_bytes"]), as_float(r["tail_mean"])),
                textcoords="offset points", xytext=offset, ha=ha,
                fontsize=6.8, color="#d62728",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
            )

        ax.set_xscale("log")
        ax.set_xlabel("Calibration uplink per client per round (bytes, log scale)")
        ax.set_ylabel("Tail accuracy (%)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, linestyle=":")
        ax.margins(x=0.14, y=0.16)
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmin * 0.42, xmax * 1.15)

    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="lower center",
               ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(OUT / "granularity_frontier.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_head_mid_tail()
    make_granularity_frontier()
    print("wrote", OUT / "head_mid_tail.png")
    print("wrote", OUT / "granularity_frontier.png")
