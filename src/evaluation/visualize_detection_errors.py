"""Visualize representative E0 detection errors."""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from matplotlib.patches import Rectangle
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/error_analysis/E0_baseline"

IMAGE_DIR = ROOT / "data/model_ready/val/images"

OUTPUT_DIR = REPORT_DIR / "visual_examples"

SEED = 42
SAMPLES_PER_CATEGORY = 5

COLORS = {
    "GT_TP": "#16a34a",
    "GT_FN": "#d97706",
    "PRED_TP": "#2563eb",
    "PRED_FP": "#dc2626",
}
def select_examples(image_df, gt_df, pred_df):
    """Select reproducible diagnostic image samples."""

    smoke_fn = gt_df[
        (gt_df["class_name"] == "smoke")
        & (gt_df["status"] == "FN")
    ]

    fire_fn = gt_df[
        (gt_df["class_name"] == "fire")
        & (gt_df["status"] == "FN")
    ]

    false_positives = pred_df[
        pred_df["status"] == "FP"
    ]

    negative_fp = image_df[
        (image_df["gt_count"] == 0)
        & (image_df["fp"] > 0)
    ]

    correct_smoke = gt_df[
        (gt_df["class_name"] == "smoke")
        & (gt_df["status"] == "TP")
    ]

    clean_images = image_df[
        (image_df["fp"] == 0)
        & (image_df["fn"] == 0)
    ]

    correct_smoke = correct_smoke[
        correct_smoke["image"].isin(
            clean_images["image"]
        )
    ]

    categories = {
        "small_smoke_fn": smoke_fn[
            smoke_fn["object_size"] == "small"
        ]["image"],

        "medium_smoke_fn": smoke_fn[
            smoke_fn["object_size"] == "medium"
        ]["image"],

        "large_smoke_fn": smoke_fn[
            smoke_fn["object_size"] == "large"
        ]["image"],

        "fire_fn": fire_fn["image"],

        "localization_fp": false_positives[
            false_positives["error_type"] == "localization"
        ]["image"],

        "duplicate_fp": false_positives[
            false_positives["error_type"] == "duplicate"
        ]["image"],

        "classification_fp": false_positives[
            false_positives["error_type"] == "classification"
        ]["image"],

        "negative_image_fp": negative_fp["image"],

        "correct_smoke": correct_smoke["image"],
    }

    rng = random.Random(SEED)

    selected = []
    used_images = set()

    for category, images in categories.items():

        candidates = sorted(
            set(images.dropna()) - used_images
        )

        sample_size = min(
            SAMPLES_PER_CATEGORY,
            len(candidates),
        )

        sampled_images = rng.sample(
            candidates,
            sample_size,
        )

        for image_name in sampled_images:

            selected.append({
                "category": category,
                "image": image_name,
                "available_candidates": len(candidates),
            })

            used_images.add(image_name)

        print(
            f"{category}: "
            f"{sample_size}/{len(candidates)} images"
        )

    return pd.DataFrame(selected)
def draw_boxes(ax, rows, source):
    """Draw ground-truth or prediction bounding boxes."""

    for _, row in rows.iterrows():

        x1 = float(row["x1"])
        y1 = float(row["y1"])
        x2 = float(row["x2"])
        y2 = float(row["y2"])

        status = row["status"]
        class_name = row["class_name"]

        color = COLORS[f"{source}_{status}"]

        rectangle = Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor=color,
            facecolor="none",
        )

        ax.add_patch(rectangle)

        label = f"{class_name} | {status}"

        if source == "PRED":
            confidence = float(row["confidence"])
            label += f" | {confidence:.2f}"

        if pd.notna(row["error_type"]):
            label += f" | {row['error_type']}"

        ax.text(
            x1,
            max(0, y1 - 4),
            label,
            color="white",
            fontsize=7,
            verticalalignment="bottom",
            bbox={
                "facecolor": color,
                "edgecolor": "none",
                "alpha": 0.85,
                "pad": 2,
            },
        )
def visualize_example(
    image_name,
    category,
    image_df,
    gt_df,
    pred_df,
    output_path,
):
    """Create a three-panel diagnostic visualization."""

    image_path = IMAGE_DIR / image_name

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    image_info = image_df.loc[
        image_df["image"] == image_name
    ].iloc[0]

    image_gt = gt_df[
        gt_df["image"] == image_name
    ]

    image_pred = pred_df[
        pred_df["image"] == image_name
    ]

    if image.size != (
        int(image_info["width"]),
        int(image_info["height"]),
    ):
        raise ValueError(
            f"Image dimensions mismatch: {image_name}"
        )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(21, 7),
    )

    titles = [
        "Original image",
        "Ground truth",
        "Model predictions",
    ]

    for ax, title in zip(axes, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=13)
        ax.axis("off")

    draw_boxes(
        axes[1],
        image_gt,
        source="GT",
    )

    draw_boxes(
        axes[2],
        image_pred,
        source="PRED",
    )

    fig.suptitle(
        f"{category.replace('_', ' ').title()}\n"
        f"{image_name} | "
        f"TP: {image_info['tp']} | "
        f"FP: {image_info['fp']} | "
        f"FN: {image_info['fn']}",
        fontsize=15,
    )

    fig.text(
        0.5,
        0.03,
        "Green: matched GT | "
        "Orange: unmatched GT (FN) | "
        "Blue: TP prediction | "
        "Red: FP prediction",
        ha="center",
        fontsize=11,
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.90]
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)
def main():
    """Generate diagnostic examples and review template."""

    image_df = pd.read_csv(
        REPORT_DIR / "image_level_errors.csv"
    )

    gt_df = pd.read_csv(
        REPORT_DIR / "ground_truth_analysis.csv"
    )

    pred_df = pd.read_csv(
        REPORT_DIR / "prediction_analysis.csv"
    )

    if len(image_df) != 3128:
        raise ValueError(
            "Expected 3128 validation images."
        )

    if len(gt_df) != 3820:
        raise ValueError(
            "Expected 3820 ground-truth objects."
        )

    if len(pred_df) != 3409:
        raise ValueError(
            "Expected 3409 predictions."
        )

    if OUTPUT_DIR.exists() and any(
        OUTPUT_DIR.iterdir()
    ):
        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT_DIR}"
        )

    selected_df = select_examples(
        image_df,
        gt_df,
        pred_df,
    )

    if selected_df["image"].duplicated().any():
        raise RuntimeError(
            "Duplicate images in selected sample."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    review_rows = []

    for idx, row in selected_df.iterrows():

        category = row["category"]
        image_name = row["image"]

        category_dir = OUTPUT_DIR / category

        category_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        filename = (
            f"{idx + 1:02d}_"
            f"{Path(image_name).stem}.png"
        )

        output_path = category_dir / filename

        visualize_example(
            image_name,
            category,
            image_df,
            gt_df,
            pred_df,
            output_path,
        )

        review_rows.append({
            "sample_id": idx + 1,
            "category": category,
            "image": image_name,
            "visualization": output_path.relative_to(
                OUTPUT_DIR
            ).as_posix(),
            "review_status": "pending",
            "low_contrast": "",
            "diffuse_smoke": "",
            "complex_background": "",
            "occlusion": "",
            "poor_image_quality": "",
            "annotation_quality": "",
            "possible_missing_annotation": "",
            "observed_error": "",
            "possible_cause": "",
            "augmentation_implication": "",
            "notes": "",
        })

        print(
            f"Generated {idx + 1}/{len(selected_df)}: "
            f"{category}/{filename}"
        )

    selected_df["seed"] = SEED

    selected_df.to_csv(
        OUTPUT_DIR / "selected_examples.csv",
        index=False,
    )

    pd.DataFrame(review_rows).to_csv(
        OUTPUT_DIR / "visual_review.csv",
        index=False,
    )

    print("\n=== VISUAL ANALYSIS SUMMARY ===")
    print(f"Selected images: {len(selected_df)}")
    print(
        f"Unique images: "
        f"{selected_df['image'].nunique()}"
    )
    print(f"Seed: {SEED}")
    print("Split: val")
    print("Test set used: False")
    print(f"Output: {OUTPUT_DIR}")
    print("Visualization completed successfully.")


if __name__ == "__main__":
    main()