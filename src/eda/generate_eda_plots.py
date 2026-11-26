from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/eda"
OUTPUT = REPORT / "plots"

OUTPUT.mkdir(parents=True, exist_ok=True)

images = pd.read_csv(REPORT / "image_sizes.csv")
boxes = pd.read_csv(REPORT / "bbox_sizes.csv")

SPLITS = ["train", "val", "test"]
SPLIT_NAMES = ["Training", "Validation", "Test"]

SMOKE_COLOR = "#64748b"
FIRE_COLOR = "#ea580c"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.figsize": (8, 5),
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {filename}")


# 1. Dataset split sizes
counts = images["split"].value_counts().reindex(SPLITS)

plt.figure()
bars = plt.bar(
    SPLIT_NAMES,
    counts.values,
    color="#2563eb"
)

plt.bar_label(bars, padding=3)
plt.ylim(0, counts.max() * 1.12)
plt.ylabel("Number of images")
plt.title("Dataset split sizes")

save_plot("01_dataset_split.png")


# 2. Class distribution
class_counts = (
    boxes.groupby(["split", "class_id"])
    .size()
    .unstack(fill_value=0)
    .reindex(SPLITS)
)

ax = class_counts.plot(
    kind="bar",
    color=[SMOKE_COLOR, FIRE_COLOR],
    rot=0
)

ax.set_xticklabels(SPLIT_NAMES)
ax.set_xlabel("")
ax.set_ylabel("Number of objects")
ax.set_title("Object distribution by class")
ax.legend(["Smoke", "Fire"])

for container in ax.containers:
    ax.bar_label(container, padding=3, fontsize=9)

ax.set_ylim(0, class_counts.max().max() * 1.15)

save_plot("02_class_distribution.png")


# 3. Positive and negative images
positive = (
    boxes[["split", "image"]]
    .drop_duplicates()
    .groupby("split")
    .size()
    .reindex(SPLITS, fill_value=0)
)

negative = counts - positive

positive_pct = positive / counts * 100
negative_pct = negative / counts * 100

plt.figure()

plt.bar(
    SPLIT_NAMES,
    positive_pct,
    label="Positive images",
    color="#2563eb"
)

plt.bar(
    SPLIT_NAMES,
    negative_pct,
    bottom=positive_pct,
    label="Negative images",
    color="#94a3b8"
)

plt.ylabel("Percentage of images [%]")
plt.title("Distribution of positive and negative images")
plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.08),
    ncol=2
)
plt.ylim(0, 100)

save_plot("03_positive_negative_images.png")


# 4. Image resolutions
plt.figure()

plt.scatter(
    images["width"],
    images["height"],
    alpha=0.15,
    s=8,
    color="#2563eb"
)

plt.xlabel("Width [px]")
plt.ylabel("Height [px]")
plt.title("Image resolution distribution")
plt.grid(alpha=0.2)

save_plot("04_image_resolutions.png")


# 5. Image aspect ratios
plt.figure()

plt.hist(
    images["aspect_ratio"],
    bins=60,
    color="#2563eb",
    edgecolor="white"
)

plt.axvline(
    16 / 9,
    color="red",
    linestyle="--",
    label="16:9 aspect ratio"
)

plt.xlabel("Aspect ratio (width / height)")
plt.ylabel("Number of images")
plt.title("Image aspect ratio distribution")
plt.legend()

save_plot("05_aspect_ratios.png")


# 6. Bounding box area distribution
plt.figure()

bins = np.logspace(
    np.log10(boxes["normalized_area"].min() * 100),
    2,
    50
)

for cls, name, color in [
    (0, "Smoke", SMOKE_COLOR),
    (1, "Fire", FIRE_COLOR)
]:
    values = boxes.loc[
        boxes["class_id"] == cls,
        "normalized_area"
    ] * 100

    plt.hist(
        values,
        bins=bins,
        alpha=0.6,
        weights=np.ones(len(values)) / len(values) * 100,
        color=color,
        label=name
    )

plt.xscale("log")
plt.xlabel("Bounding box area [% of image]")
plt.ylabel("Percentage of objects within class [%]")
plt.title("Relative bounding box area distribution")
plt.legend()

save_plot("06_bbox_area_distribution.png")


# 7. Object size categories
boxes["size_category"] = pd.cut(
    boxes["normalized_area"],
    bins=[0, 0.01, 0.1, np.inf],
    labels=["Small", "Medium", "Large"],
    right=False
)

size_counts = pd.crosstab(
    boxes["class_id"],
    boxes["size_category"],
    normalize="index"
) * 100

size_counts.index = ["Smoke", "Fire"]

ax = size_counts.plot(
    kind="bar",
    stacked=True,
    color=["#2563eb", "#eab308", "#16a34a"],
    rot=0
)

ax.set_xlabel("Class")
ax.set_ylabel("Percentage of objects [%]")
ax.set_title("Object size comparison by class")
ax.set_ylim(0, 100)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3
)

for container in ax.containers:
    labels = [
        f"{bar.get_height():.1f}%"
        if bar.get_height() >= 5 else ""
        for bar in container
    ]

    ax.bar_label(
        container,
        labels=labels,
        label_type="center"
    )

save_plot("07_object_size_categories.png")


# 8. Bounding box width and height
plt.figure()

for cls, name, color in [
    (0, "Smoke", SMOKE_COLOR),
    (1, "Fire", FIRE_COLOR)
]:
    subset = boxes[boxes["class_id"] == cls]

    plt.scatter(
        subset["normalized_width"],
        subset["normalized_height"],
        alpha=0.15,
        s=8,
        color=color,
        label=name
    )

plt.xlabel("Normalized width")
plt.ylabel("Normalized height")
plt.title("Relationship between bounding box width and height")
plt.legend()
plt.grid(alpha=0.2)

save_plot("08_bbox_dimensions.png")


# 9. Correlation matrix
features = boxes[[
    "normalized_width",
    "normalized_height",
    "normalized_area"
]].copy()

features.columns = [
    "Width",
    "Height",
    "Area"
]

correlation = features.corr(method="pearson")

plt.figure(figsize=(6, 5))

plt.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Pearson correlation")

plt.xticks(range(3), correlation.columns)
plt.yticks(range(3), correlation.columns)

for i in range(3):
    for j in range(3):
        plt.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Correlation matrix of bounding box dimensions")

save_plot("09_bbox_correlations.png")

correlation.to_csv(REPORT / "bbox_correlations.csv")

print("\n=== CORRELATION MATRIX ===")
print(correlation.round(4))

print("\n=== EDA PLOTS COMPLETE ===")
print(f"Output directory: {OUTPUT}")