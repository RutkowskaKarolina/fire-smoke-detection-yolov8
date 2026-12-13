"""Visualize training and validation curves for YOLO experiments."""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

BASELINES = {
    "E0_baseline": "YOLOv8s",
    "baseline_yolov8n": "YOLOv8n",
}


def calculate_training_time(df):
    """Calculate recorded training time across resumed sessions."""

    times = df["time"].astype(float)

    resets = times.diff() < 0

    completed_sessions = times.shift(1)[resets].sum()

    total_seconds = completed_sessions + times.iloc[-1]

    return total_seconds / 3600


def plot_training_results(results_path, output_dir, model_name):
    """Generate training and validation plots from a results CSV."""

    if not results_path.is_file():
        raise FileNotFoundError(
            f"Training results not found: {results_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)
    df.columns = df.columns.str.strip()

    epochs = df["epoch"]

    if epochs.tolist() != list(range(1, len(df) + 1)):
        raise ValueError(
            "Training history contains missing or duplicated epochs."
        )

    # Validation metrics
    fig, ax = plt.subplots(figsize=(10, 6))

    metrics = {
        "metrics/mAP50(B)": "mAP@0.5",
        "metrics/mAP50-95(B)": "mAP@0.5:0.95",
        "metrics/precision(B)": "Precision",
        "metrics/recall(B)": "Recall",
    }

    for column, label in metrics.items():
        ax.plot(
            epochs,
            df[column],
            label=label,
        )

    ax.set_title(f"{model_name} - Validation Metrics")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Metric value")
    ax.set_xlim(1, max(2, epochs.max()))
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "validation_metrics.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Training and validation losses
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    losses = {
        "box_loss": "Box Loss",
        "cls_loss": "Classification Loss",
        "dfl_loss": "DFL Loss",
    }

    for ax, (column, title) in zip(axes, losses.items()):

        ax.plot(
            epochs,
            df[f"train/{column}"],
            label="Train",
        )

        ax.plot(
            epochs,
            df[f"val/{column}"],
            label="Validation",
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_xlim(1, max(2, epochs.max()))
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"{model_name} - Training and Validation Losses"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "training_validation_losses.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Training summary
    best_epoch = int(
        df.loc[df["metrics/mAP50-95(B)"].idxmax(), "epoch"]
    )

    print(f"\n=== {model_name} ===")
    print(f"Completed epochs: {len(df)}")
    print(f"Best epoch by mAP@0.5:0.95: {best_epoch}")
    print(
        f"Recorded training time: "
        f"{calculate_training_time(df):.4f} h"
    )
    print("Plots saved to:", output_dir)
    print("DONE")


def main():

    parser = argparse.ArgumentParser(
        description="Generate YOLO training visualizations."
    )

    parser.add_argument(
        "--experiment",
        choices=["all", *BASELINES.keys()],
        default="all",
        help="Baseline experiment to visualize.",
    )

    parser.add_argument(
        "--results",
        type=Path,
        help="Custom path to a training results CSV.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory for custom experiment plots.",
    )

    parser.add_argument(
        "--model-name",
        help="Model or experiment name for plot titles.",
    )

    args = parser.parse_args()

    # Custom experiment mode
    if args.results is not None:

        if args.output is None or args.model_name is None:
            parser.error(
                "--results requires --output and --model-name."
            )

        plot_training_results(
            args.results,
            args.output,
            args.model_name,
        )

        return

    if args.output is not None or args.model_name is not None:
        parser.error(
            "--output and --model-name require --results."
        )

    # Baseline experiment mode
    experiments = (
        BASELINES
        if args.experiment == "all"
        else {
            args.experiment: BASELINES[args.experiment]
        }
    )

    for experiment, model_name in experiments.items():

        folder = ROOT / "reports/baselines" / experiment

        plot_training_results(
            folder / "results.csv",
            folder,
            model_name,
        )


if __name__ == "__main__":
    main()