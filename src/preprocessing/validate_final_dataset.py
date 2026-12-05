from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import math

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/model_ready"
MANIFEST = ROOT / "reports/eda/final_dataset_manifest.csv"
REPAIR_REPORT = ROOT / "reports/preprocessing/jpeg_repair_report.csv"

SPLITS = ("train", "val", "test")

EXPECTED = {
    "train": 14042,
    "val": 3128,
    "test": 4357,
}

errors = []
group_splits = defaultdict(set)
counts = Counter()
objects = Counter()
negative_images = Counter()
image_hash_splits = defaultdict(set)
expected_files = set()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Load documented JPEG repairs
repair_records = {}
verified_repairs = set()

if REPAIR_REPORT.is_file():
    with REPAIR_REPORT.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        for row in csv.DictReader(file):
            if row["status"] in (
                "repaired",
                "repaired_during_sanity_check"
            ):
                key = Path(row["image"]).as_posix()

                if key in repair_records:
                    raise ValueError(f"Duplicate repair record: {key}")

                repair_records[key] = row

print(f"Documented JPEG repairs: {len(repair_records)}")


with MANIFEST.open(
    "r", encoding="utf-8", newline=""
) as file:
    rows = list(csv.DictReader(file))

for index, row in enumerate(rows, start=1):

    split = row["new_split"]
    group_id = int(row["group_id"])

    source_image = ROOT / row["source_image"]
    source_label = ROOT / row["source_label"]

    image = ROOT / row["target_image"]
    label = ROOT / row["target_label"]

    group_splits[group_id].add(split)
    counts[split] += 1

    for path in (image, label):
        if path in expected_files:
            errors.append(f"Repeated destination: {path}")
        expected_files.add(path)

    if not image.is_file() or not label.is_file():
        errors.append(f"Missing pair: {image}")
        continue

    if (
        image.parent != DATASET / split / "images"
        or label.parent != DATASET / split / "labels"
        or image.stem != label.stem
    ):
        errors.append(f"Incorrect image-label pair: {image}")

    # Verify image integrity
    image_hash = sha256(image)
    source_hash = sha256(source_image)
    image_key = image.relative_to(ROOT).as_posix()

    repair = repair_records.get(image_key)

    if repair is not None:
        if (
                repair["split"] == split
                and split in ("train", "val")
                and source_hash in (
                repair["sha256_before"],
                repair["sha256_after"]
        )
                and repair["sha256_after"] == image_hash
        ):
            verified_repairs.add(image_key)
        else:
            errors.append(f"JPEG repair hash mismatch: {image}")

    elif image_hash != source_hash:
        errors.append(f"Undocumented image change: {image}")

    image_hash_splits[image_hash].add(split)

    # Verify label integrity
    if label.read_bytes() != source_label.read_bytes():
        errors.append(f"Label changed: {label}")

    lines = [
        line for line in
        label.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not lines:
        negative_images[split] += 1

    for line_no, line in enumerate(lines, start=1):

        try:
            values = line.split()

            if len(values) != 5:
                raise ValueError("Incorrect label format")

            cls = int(values[0])
            x, y, w, h = map(float, values[1:])

            valid = (
                cls in (0, 1)
                and all(
                    math.isfinite(v)
                    for v in (x, y, w, h)
                )
                and 0 <= x <= 1
                and 0 <= y <= 1
                and 0 < w <= 1
                and 0 < h <= 1
                and x - w / 2 >= -1e-6
                and x + w / 2 <= 1 + 1e-6
                and y - h / 2 >= -1e-6
                and y + h / 2 <= 1 + 1e-6
            )

            if not valid:
                raise ValueError("Invalid bounding box")

            objects[(split, cls)] += 1

        except ValueError as error:
            errors.append(
                f"{label}:{line_no}: {error}"
            )

    if index % 1000 == 0:
        print(f"Validated {index}/{len(rows)} images")


# Check actual files against manifest
actual_files = set()

for split in SPLITS:
    for folder in ("images", "labels"):
        actual_files.update(
            p for p in
            (DATASET / split / folder).rglob("*")
            if p.is_file()
        )

for path in actual_files - expected_files:
    errors.append(f"Unexpected file: {path}")

for path in expected_files - actual_files:
    errors.append(f"Missing file: {path}")

# Check that all documented repairs were verified
for key in repair_records.keys() - verified_repairs:
    errors.append(f"Unverified JPEG repair: {key}")

print(f"Verified JPEG repairs: {len(verified_repairs)}")

# Check split integrity
leaking_groups = sum(
    len(splits) > 1
    for splits in group_splits.values()
)

leaking_hashes = sum(
    len(splits) > 1
    for splits in image_hash_splits.values()
)

if leaking_groups:
    errors.append("Groups crossing splits")

if leaking_hashes:
    errors.append("Identical images crossing splits")

if dict(counts) != EXPECTED:
    errors.append("Incorrect split sizes")

if len(group_splits) != 12205:
    errors.append("Incorrect number of groups")

if sum(objects.values()) != 26539:
    errors.append("Incorrect total number of objects")

if sum(negative_images.values()) != 9838:
    errors.append("Incorrect number of negative images")


print("\n=== FINAL DATASET VALIDATION ===")

for split in SPLITS:
    print(f"\n--- {split.upper()} ---")
    print(f"Images: {counts[split]}")
    print(f"Negative images: {negative_images[split]}")
    print(f"Smoke objects: {objects[(split, 0)]}")
    print(f"Fire objects: {objects[(split, 1)]}")

print(f"\nTotal images: {sum(counts.values())}")
print(f"Total objects: {sum(objects.values())}")
print(f"Negative images: {sum(negative_images.values())}")
print(f"Total groups: {len(group_splits)}")
print(f"Cross-split groups: {leaking_groups}")
print(f"Cross-split exact hashes: {leaking_hashes}")
print(f"Total errors: {len(errors)}")

if errors:
    for error in errors[:20]:
        print(error)

    raise SystemExit("FAIL: Dataset validation failed.")

print("\nPASS: Final dataset validated.")