from collections import defaultdict
from pathlib import Path
import csv

REPORT_DIR = Path("reports/eda")
INPUT_FILE = REPORT_DIR / "image_groups.csv"
OUTPUT_FILE = REPORT_DIR / "group_statistics.csv"

groups = defaultdict(lambda: {
    "images": 0,
    "smoke_images": 0,
    "fire_images": 0,
    "negative_images": 0,
    "smoke_objects": 0,
    "fire_objects": 0
})

with INPUT_FILE.open("r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        group_id = int(row["group_id"])
        image_path = Path(row["image_path"])

        label_path = (
            image_path.parent.parent
            / "labels"
            / image_path.with_suffix(".txt").name
        )

        if not label_path.is_file():
            raise FileNotFoundError(label_path)

        stats = groups[group_id]
        stats["images"] += 1

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        lines = [line for line in lines if line.strip()]

        if not lines:
            stats["negative_images"] += 1
            continue

        classes = set()

        for line in lines:
            class_id = int(line.split()[0])
            classes.add(class_id)

            if class_id == 0:
                stats["smoke_objects"] += 1
            elif class_id == 1:
                stats["fire_objects"] += 1
            else:
                raise ValueError(
                    f"Unknown class: {class_id} in {label_path}"
                )

        if 0 in classes:
            stats["smoke_images"] += 1

        if 1 in classes:
            stats["fire_images"] += 1

fields = [
    "group_id",
    "images",
    "smoke_images",
    "fire_images",
    "negative_images",
    "smoke_objects",
    "fire_objects"
]

with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()

    for group_id, stats in sorted(groups.items()):
        writer.writerow({
            "group_id": group_id,
            **stats
        })

print("\n=== GROUP LABEL STATISTICS ===")
print(f"Total groups: {len(groups)}")

for field in fields[1:]:
    total = sum(stats[field] for stats in groups.values())
    print(f"{field}: {total}")

print("\n=== TOP 10 LARGEST GROUPS ===")

for group_id, stats in sorted(
    groups.items(),
    key=lambda item: item[1]["images"],
    reverse=True
)[:10]:
    print(f"Group {group_id}: {stats}")

print(f"\nReport saved to: {OUTPUT_FILE}")