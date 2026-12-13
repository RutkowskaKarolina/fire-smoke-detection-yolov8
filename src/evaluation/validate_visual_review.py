from pathlib import Path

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

DATASET_DIR = ROOT / "data" / "model_ready"

EXPECTED_CATEGORIES = {
    "small_smoke_fn",
    "medium_smoke_fn",
    "large_smoke_fn",
    "fire_fn",
    "localization_fp",
    "duplicate_fp",
    "classification_fp",
    "negative_image_fp",
    "correct_smoke",
}


def main():
    df = pd.read_csv(REVIEW_PATH)

    assert len(df) == 45, "Incorrect number of samples"
    assert df["sample_id"].is_unique, "Duplicate sample IDs"
    assert set(df["sample_id"]) == set(range(1, 46)), (
        "Incorrect sample IDs"
    )

    assert df["review_status"].eq("reviewed").all(), (
        "Unreviewed samples found"
    )

    assert not df.isna().any().any(), (
        "Missing values found"
    )

    assert not df.astype(str).apply(
        lambda col: col.str.strip().eq("")
    ).any().any(), "Empty values found"

    print("Sample count: PASS")
    print("Sample IDs: PASS")
    print("Review status: PASS")
    print("Missing values: PASS")

    category_counts = df["category"].value_counts()

    print("\n=== CATEGORY DISTRIBUTION ===")
    print(category_counts.to_string())

    assert set(category_counts.index) == EXPECTED_CATEGORIES, (
        "Unexpected categories"
    )

    assert category_counts.eq(5).all(), (
        "Incorrect number of samples per category"
    )

    print("\nCategory distribution: PASS")

    print("\n=== DATASET MEMBERSHIP ===")

    for split in ["train", "val", "test"]:
        image_dir = DATASET_DIR / split / "images"

        assert image_dir.is_dir(), (
            f"Missing dataset directory: {image_dir}"
        )

        membership = df["image"].apply(
            lambda name: (image_dir / name).is_file()
        )

        count = int(membership.sum())

        print(f"{split}: {count}/45")

        expected = 45 if split == "val" else 0

        assert count == expected, (
            f"Unexpected membership in {split}"
        )

    print("\nDataset membership: PASS")

    missing_visualizations = [
        name
        for name in df["visualization"]
        if not (VISUAL_DIR / name).is_file()
    ]

    assert not missing_visualizations, (
        f"Missing visualizations: {missing_visualizations}"
    )

    print("Visualization files: PASS")

    print("\n=== SAMPLE DIVERSITY ===")
    print(f"Total samples: {len(df)}")
    print(f"Unique images: {df['image'].nunique()}")
    print(
        f"Repeated image entries: "
        f"{len(df) - df['image'].nunique()}"
    )

    print("\n=== FINAL RESULT ===")
    print("Visual review validation: PASS")


if __name__ == "__main__":
    main()