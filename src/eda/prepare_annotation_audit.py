from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    ROOT / "reports/eda/final_dataset_manifest.csv"
)

VISUAL_REVIEW_PATH = (
    ROOT
    / "reports/error_analysis/E0_baseline"
    / "visual_examples/visual_review.csv"
)

OUTPUT_DIR = ROOT / "reports/eda/annotation_audit"

SEED = 42
SAMPLES_PER_CATEGORY = 5

SPLITS = ["train", "val"]

CATEGORIES = [
    "smoke_only",
    "fire_only",
    "smoke_and_fire",
    "negative",
]


def get_label_category(label_path):
    if not label_path.is_file():
        raise FileNotFoundError(label_path)

    classes = set()

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Invalid annotation: {label_path}"
            )

        class_id = int(parts[0])

        if class_id not in {0, 1}:
            raise ValueError(
                f"Invalid class ID: {label_path}"
            )

        classes.add(class_id)

    if classes == {0}:
        return "smoke_only"

    if classes == {1}:
        return "fire_only"

    if classes == {0, 1}:
        return "smoke_and_fire"

    return "negative"


def main():
    manifest = pd.read_csv(MANIFEST_PATH)

    visual_review = pd.read_csv(VISUAL_REVIEW_PATH)

    previously_reviewed = set(
        visual_review["image"]
    )

    candidates = manifest[
        manifest["new_split"].isin(SPLITS)
    ].copy()

    candidates["image_name"] = candidates[
        "target_image"
    ].apply(lambda path: Path(path).name)

    candidates = candidates[
        ~candidates["image_name"].isin(
            previously_reviewed
        )
    ].copy()

    print("=== ANNOTATION AUDIT PREPARATION ===")
    print(f"Seed: {SEED}")
    print(
        f"Eligible images: {len(candidates)}"
    )

    print("\nReading annotation categories...")

    candidates["category"] = candidates[
        "target_label"
    ].apply(
        lambda path: get_label_category(ROOT / path)
    )

    print("\n=== AVAILABLE CANDIDATES ===")

    print(
        pd.crosstab(
            candidates["new_split"],
            candidates["category"],
        ).to_string()
    )

    shuffled = candidates.sort_values(
        "target_image"
    ).sample(
        frac=1,
        random_state=SEED,
    )

    selected_rows = []
    used_groups = set()

    for split in SPLITS:
        for category in CATEGORIES:

            pool = shuffled[
                (shuffled["new_split"] == split)
                & (shuffled["category"] == category)
            ]

            selected_count = 0

            for _, row in pool.iterrows():

                group_id = row["group_id"]

                if group_id in used_groups:
                    continue

                if not (ROOT / row["target_image"]).is_file():
                    raise FileNotFoundError(
                        row["target_image"]
                    )

                selected_rows.append(row.to_dict())

                used_groups.add(group_id)
                selected_count += 1

                if selected_count == SAMPLES_PER_CATEGORY:
                    break

            if selected_count != SAMPLES_PER_CATEGORY:
                raise RuntimeError(
                    f"Insufficient samples: "
                    f"{split}/{category}"
                )

    audit = pd.DataFrame(selected_rows)

    audit.insert(
        0,
        "sample_id",
        range(1, len(audit) + 1),
    )

    audit = audit[
        [
            "sample_id",
            "new_split",
            "category",
            "group_id",
            "target_image",
            "target_label",
        ]
    ]

    audit["review_status"] = "pending"
    audit["class_correctness"] = "pending"
    audit["bbox_quality"] = "pending"
    audit["possible_missing_annotation"] = "pending"
    audit["possible_redundant_annotation"] = "pending"
    audit["annotation_ambiguity"] = "pending"
    audit["negative_image_correctness"] = "pending"
    audit["notes"] = "pending"

    assert len(audit) == 40
    assert audit["group_id"].is_unique
    assert audit["target_image"].is_unique
    assert not audit["new_split"].eq("test").any()

    assert audit.groupby(
        ["new_split", "category"]
    ).size().eq(SAMPLES_PER_CATEGORY).all()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "annotation_audit.csv"
    )

    if output_path.exists():
        raise FileExistsError(
            f"Audit already exists: {output_path}"
        )

    audit.to_csv(output_path, index=False)

    print("\n=== SELECTED SAMPLES ===")

    print(
        pd.crosstab(
            audit["new_split"],
            audit["category"],
        ).to_string()
    )

    print("\n=== VALIDATION ===")
    print(f"Total samples: {len(audit)}")
    print(
        f"Unique images: "
        f"{audit['target_image'].nunique()}"
    )
    print(
        f"Unique groups: "
        f"{audit['group_id'].nunique()}"
    )
    print("Test images: 0")
    print("Previously reviewed images: 0")

    print(f"\nSaved: {output_path}")
    print("Annotation audit preparation: PASS")


if __name__ == "__main__":
    main()