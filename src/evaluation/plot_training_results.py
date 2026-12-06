
"""Visualize training and validation curves for baseline E0."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

RESULTS_PATH = ROOT / "models/E0_baseline/results.csv"
OUTPUT_DIR = ROOT / "reports/baselines/E0_baseline"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS_PATH)
df.columns = df.columns.str.strip()

epochs = df["epoch"]

# Validation metrics
fig, ax = plt.subplots(figsize=(10, 5))

metrics = {
    "metrics/mAP50(B)": "mAP@0.5",
    "metrics/mAP50-95(B)": "mAP@0.5:0.95",
    "metrics/precision(B)": "Precision",
    "metrics/recall(B)": "Recall",
}

for column, label in metrics.items():
    ax.plot(epochs, df[column], label=label, linewidth=1.8)

ax.set_title("YOLOv8s E0 - Validation metrics")
ax.set_xlabel("Epoch")
ax.set_ylabel("Metric value")
ax.set_ylim(0, 1)
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "validation_metrics.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

# Training and validation losses
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

losses = {
    "box_loss": "Box loss",
    "cls_loss": "Classification loss",
    "dfl_loss": "DFL loss",
}

for ax, (column, title) in zip(axes, losses.items()):
    ax.plot(
        epochs,
        df[f"train/{column}"],
        label="Training",
    )
    ax.plot(
        epochs,
        df[f"val/{column}"],
        label="Validation",
    )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle("YOLOv8s E0 - Training and validation losses")
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "training_validation_losses.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

print(f"Completed epochs: {len(df)}")
print(f"Training time: {df['time'].iloc[-1] / 3600:.4f} h")
print("Plots saved to:", OUTPUT_DIR)
print("DONE")
