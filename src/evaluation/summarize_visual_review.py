from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

VISUAL_DIR = (
    ROOT
    / "reports"
    / "error_analysis"
    / "E0_baseline"
    / "visual_examples"
)

REVIEW_PATH = VISUAL_DIR / "visual_review.csv"

REVIEW_FIELDS = [
    "low_contrast",
    "diffuse_smoke",
    "complex_background",
    "occlusion",
    "poor_image_quality",
    "annotation_quality",
    "possible_missing_annotation",
    "observed_error",
]


def main():
    df = pd.read_csv(REVIEW_PATH)

    if len(df) != 45:
        raise ValueError("Expected exactly 45 samples")

    if not df["review_status"].eq("reviewed").all():
        raise ValueError("Unreviewed samples found")

    if not df["image"].is_unique:
        raise ValueError("Repeated images found")

    overall_rows = []
    category_rows = []

    print("=== OVERALL VISUAL REVIEW ===")
    print(f"Reviewed samples: {len(df)}")
    print(f"Unique images: {df['image'].nunique()}")

    for field in REVIEW_FIELDS:
        counts = df[field].value_counts()

        print(f"\n--- {field} ---")
        print(counts.to_string())

        for value, count in counts.items():
            overall_rows.append({
                "feature": field,
                "value": str(value),
                "count": int(count),
                "percentage": round(
                    100 * count / len(df), 2
                ),
            })

    for category, group in df.groupby(
        "category", sort=False
    ):
        for field in REVIEW_FIELDS:
            counts = group[field].value_counts()

            for value, count in counts.items():
                category_rows.append({
                    "category": category,
                    "feature": field,
                    "value": str(value),
                    "count": int(count),
                    "category_size": len(group),
                    "percentage": round(
                        100 * count / len(group), 2
                    ),
                })

    overall_df = pd.DataFrame(overall_rows)
    category_df = pd.DataFrame(category_rows)

    overall_df.to_csv(
        VISUAL_DIR / "visual_review_overall.csv",
        index=False,
    )

    category_df.to_csv(
        VISUAL_DIR / "visual_review_by_category.csv",
        index=False,
    )

    summary = {
        "model": "E0_baseline",
        "split": "val",
        "test_set_used": False,
        "reviewed_samples": len(df),
        "unique_images": int(df["image"].nunique()),
        "sampling_strategy": "category-based purposive sampling",
        "representative_sample": False,
        "category_counts": {
            str(key): int(value)
            for key, value in
            df["category"].value_counts().items()
        },
        "observations": {
            field: {
                str(key): int(value)
                for key, value in
                df[field].value_counts().items()
            }
            for field in REVIEW_FIELDS
        },
        "limitations": [
            "The sample was selected by error category.",
            "The results are descriptive, not population estimates.",
            "Visual observations are subjective.",
            "Possible causes are hypotheses, not confirmed causes.",
            "Different images may show similar scenes.",
        ],
    }

    with open(
        VISUAL_DIR / "visual_review_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n=== SAVED FILES ===")
    print("visual_review_overall.csv")
    print("visual_review_by_category.csv")
    print("visual_review_summary.json")

    print("\nVisual review summary: COMPLETE")


if __name__ == "__main__":
    main()