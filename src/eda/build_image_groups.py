from collections import defaultdict, Counter
from pathlib import Path
import csv

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports/eda")
INPUT_FILE = REPORT_DIR / "near_duplicates_all.csv"
OUTPUT_FILE = REPORT_DIR / "image_groups.csv"

SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

parent = {}
image_splits = {}


def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]


def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a != root_b:
        parent[root_b] = root_a


# Register all images, including isolated images
for split in SPLITS:
    images_dir = DATA_DIR / split / "images"

    for path in sorted(images_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            image_path = str(path)
            parent[image_path] = image_path
            image_splits[image_path] = split

print(f"Registered images: {len(parent)}")

# Connect similar images
pair_count = 0

with INPUT_FILE.open("r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image_a = row["image_a"]
        image_b = row["image_b"]

        union(image_a, image_b)
        pair_count += 1

print(f"Processed similarity pairs: {pair_count}")

# Build connected groups
groups = defaultdict(list)

for image_path in parent:
    groups[find(image_path)].append(image_path)

sorted_groups = sorted(
    groups.values(),
    key=len,
    reverse=True
)

# Save group assignments
with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "group_id",
        "image_path",
        "original_split",
        "group_size"
    ])

    for group_id, members in enumerate(sorted_groups, start=1):
        for image_path in members:
            writer.writerow([
                group_id,
                image_path,
                image_splits[image_path],
                len(members)
            ])

# Summary
singletons = sum(len(g) == 1 for g in sorted_groups)
multi_groups = sum(len(g) > 1 for g in sorted_groups)
grouped_images = sum(
    len(g) for g in sorted_groups if len(g) > 1
)

print("\n=== IMAGE GROUPS ===")
print(f"Total images: {len(parent)}")
print(f"Total groups: {len(sorted_groups)}")
print(f"Single-image groups: {singletons}")
print(f"Multi-image groups: {multi_groups}")
print(f"Images in multi-image groups: {grouped_images}")
print(f"Largest group: {len(sorted_groups[0])}")

print("\n=== GROUP SIZE DISTRIBUTION ===")

ranges = {
    "1": 0,
    "2": 0,
    "3-10": 0,
    "11-50": 0,
    "51-100": 0,
    "101-500": 0,
    "501+": 0
}

for members in sorted_groups:
    size = len(members)

    if size == 1:
        ranges["1"] += 1
    elif size == 2:
        ranges["2"] += 1
    elif size <= 10:
        ranges["3-10"] += 1
    elif size <= 50:
        ranges["11-50"] += 1
    elif size <= 100:
        ranges["51-100"] += 1
    elif size <= 500:
        ranges["101-500"] += 1
    else:
        ranges["501+"] += 1

for name, count in ranges.items():
    print(f"{name}: {count}")

print("\n=== TOP 10 LARGEST GROUPS ===")

for index, members in enumerate(sorted_groups[:10], start=1):
    split_counts = Counter(
        image_splits[path] for path in members
    )

    print(
        f"Group {index}: {len(members)} images | "
        f"{dict(split_counts)}"
    )

print(f"\nReport saved to: {OUTPUT_FILE}")