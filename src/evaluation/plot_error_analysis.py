"""Generate plots for the E0 baseline error analysis."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    ROOT / "reports/error_analysis/E0_baseline"
)

PLOT_DIR = REPORT_DIR / "plots"

SMOKE_COLOR = "#64748b"
FIRE_COLOR = "#ea580c"


def save_plot(fig, filename):
    """Save a publication-ready figure."""

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def plot_class_metrics(class_df):
    """Compare precision and recall by class."""

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(class_df))
    width = 0.35

    precision = (
        class_df["precision_at_conf_025"] * 100
    )

    recall = (
        class_df["recall_at_conf_025"] * 100
    )

    bars_p = ax.bar(
        x - width / 2,
        precision,
        width,
        label="Precision",
        color="#64748b",
    )

    bars_r = ax.bar(
        x + width / 2,
        recall,
        width,
        label="Recall",
        color="#0d9488",
    )

    ax.bar_label(bars_p, fmt="%.1f%%", padding=3)
    ax.bar_label(bars_r, fmt="%.1f%%", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(class_df["class_name"])

    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 110)

    ax.set_title(
        "E0: Detection Performance by Class"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    save_plot(fig, "metrics_by_class.png")


def plot_recall_by_size(size_df):
    """Compare recall by object size and class."""

    fig, ax = plt.subplots(figsize=(9, 5))

    sizes = ["small", "medium", "large"]
    x = np.arange(len(sizes))
    width = 0.35

    for class_name, color, offset in [
        ("smoke", SMOKE_COLOR, -width / 2),
        ("fire", FIRE_COLOR, width / 2),
    ]:
        subset = (
            size_df[
                size_df["class_name"] == class_name
            ]
            .set_index("object_size")
            .reindex(sizes)
        )

        recall = (
            subset["recall_at_conf_025"] * 100
        )

        bars = ax.bar(
            x + offset,
            recall,
            width,
            label=class_name.capitalize(),
            color=color,
        )

        labels = [
            f"{value:.1f}%\n(n={count})"
            for value, count in zip(
                recall,
                subset["gt_count"],
            )
        ]

        ax.bar_label(
            bars,
            labels=labels,
            padding=3,
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Small", "Medium", "Large"]
    )

    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 115)

    ax.set_title(
        "E0: Recall by Class and Object Size"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    save_plot(fig, "recall_by_object_size.png")


def plot_error_types(
    error_counts,
    title,
    filename,
    color,
):
    """Visualize the distribution of error categories."""

    counts = pd.Series(
        error_counts,
        dtype=int,
    ).sort_values()

    total = counts.sum()

    labels = [
        name.replace("_", " ").capitalize()
        for name in counts.index
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.barh(
        labels,
        counts.values,
        color=color,
    )

    annotations = [
        f"{value} ({value / total:.1%})"
        for value in counts.values
    ]

    ax.bar_label(
        bars,
        labels=annotations,
        padding=5,
    )

    ax.set_xlim(0, counts.max() * 1.30)
    ax.set_xlabel("Number of errors")
    ax.set_title(title)

    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    save_plot(fig, filename)


def plot_false_alarms(summary):
    """Compare negative images with and without FP."""

    total = summary["negative_images"]
    with_fp = summary["negative_images_with_fp"]

    counts = [total - with_fp, with_fp]

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(
        ["Without false alarms", "With false alarms"],
        counts,
        color=["#64748b", "#d97706"],
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value} ({value / total:.1%})"
            for value in counts
        ],
        padding=4,
    )

    ax.set_ylim(0, max(counts) * 1.15)
    ax.set_ylabel("Number of images")

    ax.set_title(
        "E0: False Alarms on Negative Images"
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    save_plot(fig, "negative_image_false_alarms.png")


def main():
    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    class_df = pd.read_csv(
        REPORT_DIR / "metrics_by_class.csv"
    )

    size_df = pd.read_csv(
        REPORT_DIR / "metrics_by_object_size.csv"
    )

    with (
        REPORT_DIR / "error_summary.json"
    ).open(encoding="utf-8") as file:
        summary = json.load(file)

    if summary["analysis_type"] != "full_validation":
        raise ValueError(
            "Full validation results are required."
        )

    plot_class_metrics(class_df)

    plot_recall_by_size(size_df)

    plot_error_types(
        summary["fp_error_types"],
        "E0: False Positive Error Distribution",
        "false_positive_error_types.png",
        "#d97706",
    )

    plot_error_types(
        summary["fn_error_types"],
        "E0: False Negative Error Distribution",
        "false_negative_error_types.png",
        "#64748b",
    )

    plot_false_alarms(summary)

    print("\nAll error analysis plots generated.")


if __name__ == "__main__":
    main()