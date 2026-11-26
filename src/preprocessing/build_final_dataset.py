from pathlib import Path
from collections import Counter
import csv
import shutil

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "data" / "processed"
TARGET = ROOT / "data" / "model_ready"

GROUPS_FILE = ROOT / "reports/eda/image_groups.csv"
SPLIT_FILE = ROOT / "reports/eda/group_split.csv"
MANIFEST = ROOT / "reports/eda/final_dataset_manifest.csv"

SPLITS = ("train", "val", "test")

EXPECTED = {
    "train": 14042,
    "val": 3128,
    "test": 4357,
}

if TARGET.exists():
    raise FileExistsError(
        f"Target already exists: {TARGET}"
    )

# Load group assignments
group_assignments = {}

with SPLIT_FILE.open(
    "r", encoding="utf-8", newline=""
) as file:
    for row in csv.DictReader(file):
        group_id = int(row["group_id"])
        new_split = row["new_split"]

        assert group_id not in group_assignments
        assert new_split in SPLITS

        group_assignments[group_id] = new_split

# Prepare and validate copying plan
plan = []
counts = Counter()
destinations = set()
source_images = set()

with GROUPS_FILE.open(
    "r", encoding="utf-8", newline=""
) as file:
    for row in csv.DictReader(file):

        group_id = int(row["group_id"])
        original_split = row["original_split"]
        new_split = group_assignments[group_id]

        image = Path(row["image_path"])

        if not image.is_absolute():
            image = ROOT / image

        image = image.resolve()

        label = (
            image.parent.parent
            / "labels"
            / f"{image.stem}.txt"
        )

        if not image.is_file():
            raise FileNotFoundError(image)

        if not label.is_file():
            raise FileNotFoundError(label)

        assert image not in source_images
        source_images.add(image)

        # Preserve original split in filenames
        # to prevent filename collisions
        new_stem = f"{original_split}_{image.stem}"

        target_image = (
            TARGET / new_split / "images"
            / f"{new_stem}{image.suffix.lower()}"
        )

        target_label = (
            TARGET / new_split / "labels"
            / f"{new_stem}.txt"
        )

        for destination in (target_image, target_label):
            if destination in destinations:
                raise ValueError(
                    f"Filename collision: {destination}"
                )
            destinations.add(destination)

        plan.append((
            group_id,
            original_split,
            new_split,
            image,
            label,
            target_image,
            target_label,
        ))

        counts[new_split] += 1

assert dict(counts) == EXPECTED
assert len(plan) == 21527

print("Copying plan validated.")

# Check available disk space
required_bytes = sum(
    image.stat().st_size + label.stat().st_size
    for _, _, _, image, label, _, _ in plan
)

free_bytes = shutil.disk_usage(TARGET.parent).free

if free_bytes < required_bytes + 100 * 1024**2:
    raise OSError("Not enough free disk space.")

# Create directory structure
for split in SPLITS:
    (TARGET / split / "images").mkdir(
        parents=True, exist_ok=True
    )
    (TARGET / split / "labels").mkdir(
        parents=True, exist_ok=True
    )

# Copy images and labels
for index, item in enumerate(plan, start=1):

    (
        group_id,
        original_split,
        new_split,
        image,
        label,
        target_image,
        target_label,
    ) = item

    shutil.copy2(image, target_image)
    shutil.copy2(label, target_label)

    if index % 1000 == 0:
        print(f"Copied {index}/{len(plan)} images")

# Save dataset configuration
yaml_content = (
    f'path: "{TARGET.as_posix()}"\n'
    "train: train/images\n"
    "val: val/images\n"
    "test: test/images\n"
    "\n"
    "nc: 2\n"
    "names:\n"
    "  0: smoke\n"
    "  1: fire\n"
)

(TARGET / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)

# Save reproducibility manifest
with MANIFEST.open(
    "w", encoding="utf-8", newline=""
) as file:
    writer = csv.writer(file)

    writer.writerow([
        "group_id",
        "original_split",
        "new_split",
        "source_image",
        "source_label",
        "target_image",
        "target_label",
    ])

    for item in plan:
        group_id, old_split, new_split, *paths = item

        writer.writerow([
            group_id,
            old_split,
            new_split,
            *[
                path.relative_to(ROOT).as_posix()
                for path in paths
            ],
        ])

print("\n=== FINAL DATASET ===")

for split in SPLITS:
    images = list(
        (TARGET / split / "images").iterdir()
    )

    labels = list(
        (TARGET / split / "labels").glob("*.txt")
    )

    assert len(images) == EXPECTED[split]
    assert len(labels) == EXPECTED[split]

    print(
        f"{split}: {len(images)} images, "
        f"{len(labels)} labels"
    )

print(f"\nTotal images: {len(plan)}")
print(f"Dataset: {TARGET}")
print(f"Manifest: {MANIFEST}")
print("\nPASS: Final dataset created.")