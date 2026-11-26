from pathlib import Path
from PIL import Image
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/model_ready"
REPORT = ROOT / "reports/eda"

SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

image_rows = []
bbox_rows = []

for split in SPLITS:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in images:

        with Image.open(image_path) as image:
            width, height = image.size

        image_rows.append([
            split,
            image_path.name,
            width,
            height,
            width / height,
            width * height
        ])

        label_path = label_dir / f"{image_path.stem}.txt"

        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():

            if not line.strip():
                continue

            cls, x, y, w, h = map(float, line.split())

            bbox_rows.append([
                split,
                image_path.name,
                int(cls),
                w,
                h,
                w * h,
                w * width,
                h * height,
                w * width * h * height
            ])

    print(f"{split}: analyzed {len(images)} images")


REPORT.mkdir(parents=True, exist_ok=True)

with (REPORT / "image_sizes.csv").open(
    "w", encoding="utf-8", newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "split",
        "image",
        "width",
        "height",
        "aspect_ratio",
        "image_area"
    ])

    writer.writerows(image_rows)


with (REPORT / "bbox_sizes.csv").open(
    "w", encoding="utf-8", newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "split",
        "image",
        "class_id",
        "normalized_width",
        "normalized_height",
        "normalized_area",
        "width_px",
        "height_px",
        "area_px"
    ])

    writer.writerows(bbox_rows)


def describe(name, values):

    values = np.array(values)

    print(f"\n{name}")
    print(f"Min: {np.min(values):.6f}")
    print(f"Mean: {np.mean(values):.6f}")
    print(f"Median: {np.median(values):.6f}")
    print(f"P05: {np.percentile(values, 5):.6f}")
    print(f"P95: {np.percentile(values, 95):.6f}")
    print(f"Max: {np.max(values):.6f}")


print("\n=== IMAGE SIZE STATISTICS ===")
print(f"Total images: {len(image_rows)}")

describe("Image width", [r[2] for r in image_rows])
describe("Image height", [r[3] for r in image_rows])
describe("Aspect ratio", [r[4] for r in image_rows])


print("\n=== BOUNDING BOX STATISTICS ===")
print(f"Total objects: {len(bbox_rows)}")

for cls, name in [(0, "smoke"), (1, "fire")]:

    rows = [r for r in bbox_rows if r[2] == cls]

    print(f"\n--- {name.upper()} ---")
    print(f"Objects: {len(rows)}")

    describe(
        "Normalized bbox area",
        [r[5] for r in rows]
    )

    describe(
        "Bounding box area (pixels)",
        [r[8] for r in rows]
    )

    small = sum(r[5] < 0.01 for r in rows)
    medium = sum(0.01 <= r[5] < 0.1 for r in rows)
    large = sum(r[5] >= 0.1 for r in rows)

    print(f"\nSmall objects: {small}")
    print(f"Medium objects: {medium}")
    print(f"Large objects: {large}")

print("\nReports saved:")
print(REPORT / "image_sizes.csv")
print(REPORT / "bbox_sizes.csv")