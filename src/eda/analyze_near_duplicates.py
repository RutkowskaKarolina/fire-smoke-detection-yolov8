from pathlib import Path
from collections import Counter, defaultdict
import csv

INPUT_CSV = Path("reports/eda/near_duplicates_cross_split.csv")
OUTPUT_CSV = Path("reports/eda/near_duplicates_summary.csv")

SPLIT_SIZES = {
    "train": 14122,
    "val": 3099,
    "test": 4306,
}

distance_counts = Counter()
split_pair_counts = Counter()
unique_images = defaultdict(set)
distance_images = defaultdict(set)

total_pairs = 0

with INPUT_CSV.open("r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        total_pairs += 1

        distance = int(row["phash_distance"])

        split_a = row["split_a"]
        split_b = row["split_b"]

        image_a = row["image_a"]
        image_b = row["image_b"]

        distance_counts[distance] += 1

        split_pair = tuple(sorted((split_a, split_b)))
        split_pair_counts[split_pair] += 1

        unique_images[split_a].add(image_a)
        unique_images[split_b].add(image_b)

        distance_images[distance].add((split_a, image_a))
        distance_images[distance].add((split_b, image_b))

print("\n=== NEAR-DUPLICATE ANALYSIS ===")
print(f"Total candidate pairs: {total_pairs}")

print("\n=== pHASH DISTANCE DISTRIBUTION ===")

for distance, count in sorted(distance_counts.items()):
    print(
        f"Distance {distance}: {count} pairs | "
        f"{len(distance_images[distance])} unique images"
    )

print("\n=== CROSS-SPLIT PAIRS ===")

for splits, count in sorted(split_pair_counts.items()):
    print(f"{splits[0]} / {splits[1]}: {count}")

print("\n=== UNIQUE AFFECTED IMAGES ===")

summary = []

for split, total in SPLIT_SIZES.items():
    affected = len(unique_images[split])
    percentage = affected / total * 100

    print(
        f"{split}: {affected}/{total} "
        f"({percentage:.2f}%)"
    )

    summary.append({
        "split": split,
        "total_images": total,
        "potentially_affected_images": affected,
        "percentage": round(percentage, 2),
    })

total_affected = sum(
    len(images) for images in unique_images.values()
)

print(f"\nTotal unique affected images: {total_affected}")

with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split",
            "total_images",
            "potentially_affected_images",
            "percentage",
        ],
    )

    writer.writeheader()
    writer.writerows(summary)

print(f"\nReport saved to: {OUTPUT_CSV}")