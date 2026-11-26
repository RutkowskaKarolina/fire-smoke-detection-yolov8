from pathlib import Path
from collections import Counter
import csv

REPORT_DIR = Path("reports/eda")

GROUPS_FILE = REPORT_DIR / "image_groups.csv"
SPLIT_FILE = REPORT_DIR / "group_split.csv"
PAIRS_FILE = REPORT_DIR / "near_duplicates_all.csv"

group_assignments = {}
image_assignments = {}

# Load new group assignments
with SPLIT_FILE.open(
    "r", encoding="utf-8", newline=""
) as file:
    reader = csv.DictReader(file)

    for row in reader:
        group_id = int(row["group_id"])
        new_split = row["new_split"]

        assert group_id not in group_assignments
        assert new_split in ("train", "val", "test")

        group_assignments[group_id] = new_split

# Assign each image to its new split
used_groups = set()

with GROUPS_FILE.open(
    "r", encoding="utf-8", newline=""
) as file:
    reader = csv.DictReader(file)

    for row in reader:
        group_id = int(row["group_id"])
        image_path = row["image_path"]

        assert image_path not in image_assignments

        image_assignments[image_path] = (
            group_assignments[group_id]
        )

        used_groups.add(group_id)

assert used_groups == set(group_assignments)

# Check all previously detected similar pairs
checked_pairs = 0
leakage_pairs = 0

with PAIRS_FILE.open(
    "r", encoding="utf-8", newline=""
) as file:
    reader = csv.DictReader(file)

    for row in reader:
        image_a = row["image_a"]
        image_b = row["image_b"]

        split_a = image_assignments[image_a]
        split_b = image_assignments[image_b]

        checked_pairs += 1

        if split_a != split_b:
            leakage_pairs += 1

# Final statistics
split_counts = Counter(
    image_assignments.values()
)

print("\n=== GROUP SPLIT VALIDATION ===")

print(f"Total groups: {len(group_assignments)}")
print(f"Total images: {len(image_assignments)}")
print(f"Similarity pairs checked: {checked_pairs}")
print(f"Cross-split similarity pairs: {leakage_pairs}")

print("\n=== NEW SPLIT SIZES ===")

for split in ("train", "val", "test"):
    print(f"{split}: {split_counts[split]}")

if leakage_pairs == 0:
    print("\nPASS: No detected similar pairs cross splits.")
else:
    print("\nFAIL: Cross-split similarity detected.")