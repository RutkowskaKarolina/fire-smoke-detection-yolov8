
from collections import Counter
from pathlib import Path
import csv

from PIL import Image

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports/eda")
SPLITS = ("train", "val", "test")
CLASSES = {0: "smoke", 1: "fire"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

REPORT_DIR.mkdir(parents=True, exist_ok=True)

results = []

for split in SPLITS:
    images_dir = DATA_DIR / split / "images"
    labels_dir = DATA_DIR / split / "labels"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {split}")

    images = sorted(
        path for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    class_counts = Counter()
    images_with_class = Counter()
    negative_images = 0
    image_sizes = Counter()
    objects_per_image = Counter()

    for image_path in images:
        relative_path = image_path.relative_to(images_dir)
        label_path = labels_dir / relative_path.with_suffix(".txt")

        if not label_path.exists():
            raise FileNotFoundError(f"Missing label: {label_path}")

        with Image.open(image_path) as img:
            image_sizes[img.size] += 1

        lines = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        objects_per_image[len(lines)] += 1

        if not lines:
            negative_images += 1

        present_classes = set()

        for line in lines:
            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"Invalid annotation: {label_path}")

            class_id = int(parts[0])

            if class_id not in CLASSES:
                raise ValueError(f"Unknown class {class_id}: {label_path}")

            class_counts[class_id] += 1
            present_classes.add(class_id)

        for class_id in present_classes:
            images_with_class[class_id] += 1

    total_objects = sum(class_counts.values())

    result = {
        "split": split,
        "images": len(images),
        "objects": total_objects,
        "smoke_objects": class_counts[0],
        "fire_objects": class_counts[1],
        "images_with_smoke": images_with_class[0],
        "images_with_fire": images_with_class[1],
        "negative_images": negative_images,
        "unique_resolutions": len(image_sizes),
        "max_objects_per_image": max(objects_per_image, default=0),
    }

    results.append(result)

    print(f"\n=== {split.upper()} ===")
    for key, value in result.items():
        if key != "split":
            print(f"{key}: {value}")

    print("Most common resolutions:")
    for resolution, count in image_sizes.most_common(5):
        print(f"  {resolution[0]}x{resolution[1]}: {count}")

output_path = REPORT_DIR / "dataset_summary.csv"

with output_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nReport saved to: {output_path}")
