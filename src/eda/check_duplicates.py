
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports/eda")
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

REPORT_DIR.mkdir(parents=True, exist_ok=True)

hash_groups = defaultdict(list)

for split in SPLITS:
    images_dir = DATA_DIR / split / "images"

    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)

    count = 0

    for image_path in images_dir.rglob("*"):
        if not image_path.is_file():
            continue
        if image_path.suffix.lower() not in EXTENSIONS:
            continue

        file_hash = sha256(image_path.read_bytes()).hexdigest()
        hash_groups[file_hash].append((split, str(image_path)))
        count += 1

    print(f"{split}: checked {count} images")

duplicate_groups = 0
cross_split_groups = 0
cross_split_images = set()
rows = []

for file_hash, entries in hash_groups.items():
    if len(entries) < 2:
        continue

    duplicate_groups += 1
    splits = {split for split, _ in entries}
    crosses_splits = len(splits) > 1

    if crosses_splits:
        cross_split_groups += 1
        cross_split_images.update(path for _, path in entries)

    for split, path in entries:
        rows.append({
            "sha256": file_hash,
            "split": split,
            "image_path": path,
            "cross_split": crosses_splits,
        })

output = REPORT_DIR / "exact_duplicates.csv"

with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["sha256", "split", "image_path", "cross_split"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("\n=== EXACT DUPLICATES ===")
print(f"Duplicate hash groups: {duplicate_groups}")
print(f"Cross-split duplicate groups: {cross_split_groups}")
print(f"Images in cross-split groups: {len(cross_split_images)}")
print(f"Report saved to: {output}")
