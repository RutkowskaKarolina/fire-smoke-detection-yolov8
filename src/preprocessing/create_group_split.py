from pathlib import Path
import csv
import random

import numpy as np

SEED = 42

REPORT_DIR = Path("reports/eda")
INPUT_FILE = REPORT_DIR / "group_statistics.csv"
OUTPUT_FILE = REPORT_DIR / "group_split.csv"

SPLITS = ("train", "val", "test")

RATIOS = np.array([0.656, 0.144, 0.200])

FEATURES = [
    "images",
    "smoke_images",
    "fire_images",
    "negative_images",
    "smoke_objects",
    "fire_objects"
]

rng = random.Random(SEED)

groups = []

with INPUT_FILE.open(
    "r", encoding="utf-8", newline=""
) as file:
    reader = csv.DictReader(file)

    for row in reader:
        values = np.array(
            [int(row[field]) for field in FEATURES],
            dtype=float
        )

        groups.append((int(row["group_id"]), values))

totals = np.sum(
    [values for _, values in groups],
    axis=0
)

targets = RATIOS[:, None] * totals[None, :]

# Reproducible ordering of groups with equal size
rng.shuffle(groups)

groups.sort(
    key=lambda item: item[1][0],
    reverse=True
)

current = np.zeros_like(targets)
assignments = {}

weights = np.array([3, 1, 1, 1, 1, 1])

denominator = np.maximum(targets, 1)


def calculate_score(counts):
    relative_error = (counts - targets) / denominator

    return np.sum(
        weights * relative_error ** 2
    )


# Assign entire groups to individual splits
for group_id, values in groups:

    scores = []

    for split_index in range(len(SPLITS)):
        candidate = current.copy()
        candidate[split_index] += values

        scores.append(calculate_score(candidate))

    best_split = int(np.argmin(scores))

    current[best_split] += values
    assignments[group_id] = SPLITS[best_split]


# Save group assignments
with OUTPUT_FILE.open(
    "w", encoding="utf-8", newline=""
) as file:
    writer = csv.writer(file)

    writer.writerow(["group_id", "new_split"])

    for group_id, split in sorted(assignments.items()):
        writer.writerow([group_id, split])


# Validate totals
assert len(assignments) == len(groups)
assert np.array_equal(current.sum(axis=0), totals)

print("\n=== NEW GROUP-AWARE SPLIT ===")
print(f"Seed: {SEED}")
print(f"Total groups: {len(assignments)}")

for index, split in enumerate(SPLITS):

    print(f"\n--- {split.upper()} ---")

    group_count = sum(
        value == split
        for value in assignments.values()
    )

    print(f"Groups: {group_count}")

    for feature_index, feature in enumerate(FEATURES):

        count = int(current[index, feature_index])

        percentage = (
            count / totals[feature_index] * 100
        )

        target = targets[index, feature_index]

        print(
            f"{feature}: {count} "
            f"({percentage:.2f}% of total) "
            f"| target: {target:.1f}"
        )

print(f"\nReport saved to: {OUTPUT_FILE}")